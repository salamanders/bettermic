package com.bettermic.recorder

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.Build
import android.os.Handler
import android.os.IBinder
import android.os.Looper
import android.os.PowerManager
import android.os.SystemClock
import android.util.Log
import java.io.File
import java.time.LocalDateTime
import java.time.format.DateTimeFormatter
import java.util.Locale
import java.util.concurrent.CopyOnWriteArraySet

/**
 * Keeps raw audio (and optional 4 fps front wide camera) recording alive with screen blacked out
 * and a PARTIAL_WAKE_LOCK held, using only stock framework APIs.
 */
class RecorderForegroundService : Service() {

    data class RecordingState(
        val isRecording: Boolean = false,
        val videoEnabled: Boolean = false,
        val sessionId: String = "",
        val elapsedSec: Long = 0L,
        val audioBytes: Long = 0L,
        val videoFrames: Int = 0,
        val statusNote: String = ""
    )

    private var wakeLock: PowerManager.WakeLock? = null
    private var audioRecorder: RawAudioRecorder? = null
    private var videoRecorder: FrontWideVideoRecorder? = null
    private var sensorLogger: SessionSensorLogger? = null
    private var activeSessionDir: File? = null

    private var startWallTimeMs = 0L
    private var startBootTimeNs = 0L
    private var startBatteryPct = -1
    private var videoEnabled = false

    private val uiHandler = Handler(Looper.getMainLooper())
    private val statusTicker = object : Runnable {
        override fun run() {
            if (currentState.isRecording) {
                val elapsed =
                    (SystemClock.elapsedRealtimeNanos() - startBootTimeNs) / 1_000_000_000L
                val err = audioRecorder?.errorMessage ?: videoRecorder?.errorMessage ?: ""
                publishState(
                    currentState.copy(
                        elapsedSec = elapsed.coerceAtLeast(0L),
                        audioBytes = audioRecorder?.bytesWritten ?: 0L,
                        videoFrames = videoRecorder?.framesRecorded ?: 0,
                        statusNote = err
                    )
                )
                uiHandler.postDelayed(this, 1_000L)
            }
        }
    }

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        when (intent?.action) {
            ACTION_START -> {
                val enableVideo = intent.getBooleanExtra(EXTRA_RECORD_VIDEO, false)
                val chunkMs =
                    intent.getLongExtra(EXTRA_CHUNK_DURATION_MS, DEFAULT_CHUNK_DURATION_MS)
                        .let { if (it > 0L) it else DEFAULT_CHUNK_DURATION_MS }
                val requestedSessionId = intent.getStringExtra(EXTRA_SESSION_ID)
                startRecordingSession(enableVideo, chunkMs, requestedSessionId)
            }

            ACTION_STOP -> {
                stopRecordingSession()
                stopSelf()
            }
        }
        return START_NOT_STICKY
    }

    private fun startRecordingSession(
        enableVideo: Boolean,
        chunkDurationMs: Long,
        requestedSessionId: String? = null
    ) {
        if (currentState.isRecording) return
        ensureNotificationChannel()

        videoEnabled = enableVideo
        val notif = buildNotification(enableVideo)
        val fgsType = if (enableVideo) {
            ServiceInfo.FOREGROUND_SERVICE_TYPE_MICROPHONE or ServiceInfo.FOREGROUND_SERVICE_TYPE_CAMERA
        } else {
            ServiceInfo.FOREGROUND_SERVICE_TYPE_MICROPHONE
        }
        startForeground(NOTIF_ID, notif, fgsType)

        val pm = getSystemService(PowerManager::class.java)
        wakeLock =
            pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "BetterMic:RecordingWakeLock").apply {
                setReferenceCounted(false)
                acquire(6 * 60 * 60 * 1000L)
            }

        val phoneId = LanDropboxDiscovery.phoneId(this)
        val stamp = LocalDateTime.now().format(SESSION_STAMP_FMT)
        val sessionId = RemoteControl.resolveSessionId(requestedSessionId, phoneId, stamp)
        val sessionDir = File(UploadJobService.sessionsDir(this), sessionId).apply { mkdirs() }
        File(sessionDir, UploadJobService.UPLOADED_MARKER).delete()
        File(sessionDir, UploadJobService.RECORDING_MARKER).writeText("active\n")
        activeSessionDir = sessionDir

        startWallTimeMs = System.currentTimeMillis()
        startBootTimeNs = SystemClock.elapsedRealtimeNanos()
        startBatteryPct = readBatteryPct()

        sensorLogger = SessionSensorLogger(this, sessionDir).apply { start() }
        audioRecorder = RawAudioRecorder(this, sessionDir, chunkDurationMs).apply { start() }
        if (enableVideo) {
            videoRecorder =
                FrontWideVideoRecorder(this, sessionDir, chunkDurationMs).apply { start() }
        }

        publishState(
            RecordingState(
                isRecording = true,
                videoEnabled = enableVideo,
                sessionId = sessionId,
                elapsedSec = 0L,
                audioBytes = 0L,
                videoFrames = 0
            )
        )
        uiHandler.removeCallbacks(statusTicker)
        uiHandler.postDelayed(statusTicker, 1_000L)
    }

    private fun stopRecordingSession() {
        uiHandler.removeCallbacks(statusTicker)
        if (!currentState.isRecording && activeSessionDir == null) return

        val stopWallTimeMs = System.currentTimeMillis()
        val endBatteryPct = readBatteryPct()
        val sessionDir = activeSessionDir
        val sessionId = currentState.sessionId

        val audioRes = audioRecorder?.stopAndJoin()
        audioRecorder = null
        val videoRes = videoRecorder?.stop()
        videoRecorder = null
        val sensorRes = sensorLogger?.stop()
        sensorLogger = null

        if (sessionDir != null) {
            val meta = SessionMeta.buildMetaJson(
                sessionId = sessionId,
                phoneId = LanDropboxDiscovery.phoneId(this),
                deviceModel = Build.MODEL,
                androidVersion = Build.VERSION.RELEASE.ifBlank { Build.VERSION.SDK_INT.toString() },
                startWallTimeMs = startWallTimeMs,
                stopWallTimeMs = stopWallTimeMs,
                startBootTimeNs = startBootTimeNs,
                startBatteryPct = startBatteryPct,
                endBatteryPct = endBatteryPct,
                airplaneModeOn = isAirplaneModeOn(),
                videoEnabled = videoEnabled,
                audio = audioRes,
                video = videoRes,
                sensors = sensorRes
            )
            runCatching { File(sessionDir, "meta.json").writeText(meta.toString(2)) }
                .onFailure { Log.w(TAG, "Failed to write meta.json", it) }
            File(sessionDir, UploadJobService.RECORDING_MARKER).delete()
        }
        activeSessionDir = null

        runCatching {
            if (wakeLock?.isHeld == true) wakeLock?.release()
        }.onFailure {
            Log.w(TAG, "Failed to release wake lock", it)
        }
        wakeLock = null

        publishState(RecordingState(isRecording = false))
        stopForeground(STOP_FOREGROUND_REMOVE)

        if (hasUnmeteredWifi()) {
            UploadJobService.triggerImmediateUpload(this)
        } else {
            UploadJobService.scheduleWifiUpload(this)
        }
    }

    override fun onDestroy() {
        stopRecordingSession()
        super.onDestroy()
    }

    private fun ensureNotificationChannel() {
        val nm = getSystemService(NotificationManager::class.java)
        val channel = NotificationChannel(
            CHANNEL_ID,
            getString(R.string.notif_channel_name),
            NotificationManager.IMPORTANCE_LOW
        ).apply {
            setSound(null, null)
            enableLights(false)
            enableVibration(false)
        }
        nm.createNotificationChannel(channel)
    }

    private fun buildNotification(withVideo: Boolean): Notification {
        val openIntent = PendingIntent.getActivity(
            this,
            0,
            Intent(this, MainActivity::class.java),
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT
        )
        val text = if (withVideo) {
            getString(R.string.notif_recording_video_text)
        } else {
            getString(R.string.notif_recording_text)
        }
        return Notification.Builder(this, CHANNEL_ID)
            .setSmallIcon(android.R.drawable.ic_btn_speak_now)
            .setContentTitle(getString(R.string.notif_recording_title))
            .setContentText(text)
            .setContentIntent(openIntent)
            .setOngoing(true)
            .build()
    }

    companion object {
        private const val TAG = "RecorderFgService"
        const val ACTION_START = "com.bettermic.recorder.ACTION_START"
        const val ACTION_STOP = "com.bettermic.recorder.ACTION_STOP"
        const val EXTRA_RECORD_VIDEO = "record_video"
        const val EXTRA_CHUNK_DURATION_MS = "chunk_duration_ms"
        const val EXTRA_SESSION_ID = "session_id"
        private const val CHANNEL_ID = "bettermic_recording"
        private const val NOTIF_ID = 4041
        private val SESSION_STAMP_FMT = DateTimeFormatter.ofPattern("yyyyMMdd_HHmmss", Locale.US)

        @Volatile
        var currentState: RecordingState = RecordingState()
            private set

        fun activeSessionId(): String? =
            currentState.takeIf { it.isRecording }?.sessionId?.takeIf { it.isNotBlank() }

        private val listeners = CopyOnWriteArraySet<(RecordingState) -> Unit>()

        fun addListener(listener: (RecordingState) -> Unit) {
            listeners.add(listener)
            listener(currentState)
        }

        fun removeListener(listener: (RecordingState) -> Unit) {
            listeners.remove(listener)
        }

        private fun publishState(state: RecordingState) {
            currentState = state
            for (l in listeners) {
                l(state)
            }
        }
    }
}
