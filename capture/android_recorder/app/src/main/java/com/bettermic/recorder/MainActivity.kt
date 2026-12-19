package com.bettermic.recorder

import android.Manifest
import android.annotation.SuppressLint
import android.app.Activity
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.SurfaceTexture
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CameraDevice
import android.hardware.camera2.CameraManager
import android.hardware.camera2.CaptureRequest
import android.hardware.camera2.params.OutputConfiguration
import android.hardware.camera2.params.SessionConfiguration
import android.media.AudioAttributes
import android.media.MediaPlayer
import android.os.Bundle
import android.os.Handler
import android.os.HandlerThread
import android.os.Looper
import android.util.Log
import android.view.MotionEvent
import android.view.Surface
import android.view.TextureView
import android.view.View
import android.view.WindowInsets
import android.view.WindowInsetsController
import android.view.WindowManager
import android.widget.Button
import android.widget.CheckBox
import android.widget.FrameLayout
import android.widget.LinearLayout
import android.widget.TextView
import android.widget.Toast
import java.io.File
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit

/**
 * Zero-dependency stock Android Activity UI:
 * - One checkbox: "Try to find the stage using the front wide camera (4 fps)" (shows live preview)
 * - One giant button: "START RECORDING" -> blacks out OLED screen (#000000) at minimum brightness
 * - Tap black screen to reveal dim "HOLD 2 SECONDS TO STOP" guard against accidental wall bumps
 */
class MainActivity : Activity() {

    private lateinit var setupPanel: LinearLayout
    private lateinit var statusHeader: TextView
    private lateinit var btnSyncNow: Button
    private lateinit var chkStageVideo: CheckBox
    private lateinit var previewContainer: FrameLayout
    private lateinit var cameraPreview: TextureView
    private lateinit var uploadDetailText: TextView
    private lateinit var btnStartRecording: Button
    private lateinit var blackoutOverlay: FrameLayout
    private lateinit var blackoutControls: LinearLayout
    private lateinit var blackoutStatusText: TextView
    private lateinit var btnHoldToStop: Button

    private val mainHandler = Handler(Looper.getMainLooper())

    private var previewThread: HandlerThread? = null
    private var previewHandler: Handler? = null
    private var previewCamera: CameraDevice? = null
    private var previewSession: CameraCaptureSession? = null
    private var previewSurface: Surface? = null
    private var previewCloseLatch: CountDownLatch? = null
    private var probePlayer: MediaPlayer? = null

    @Volatile
    private var previewActive = false

    private var pendingStartAfterPermissions = false
    private var pendingRemoteStart = false
    private var isActivityResumed = false
    private var pendingSessionId: String? = null
    private var chunkDurationMs = DEFAULT_CHUNK_DURATION_MS

    private val hideBlackoutControlsRunnable = Runnable {
        blackoutControls.visibility = View.GONE
        setWindowBrightness(0.01f)
    }

    private val stopHoldRunnable = Runnable {
        stopRecording()
    }

    private val serviceStateListener: (RecorderForegroundService.RecordingState) -> Unit = { st ->
        mainHandler.post { renderRecordingState(st) }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        applyWakeFlagsForRemoteIntent(intent)
        setContentView(R.layout.activity_main)

        setupPanel = findViewById(R.id.setupPanel)
        statusHeader = findViewById(R.id.statusHeader)
        btnSyncNow = findViewById(R.id.btnSyncNow)
        chkStageVideo = findViewById(R.id.chkStageVideo)
        previewContainer = findViewById(R.id.previewContainer)
        cameraPreview = findViewById(R.id.cameraPreview)
        uploadDetailText = findViewById(R.id.uploadDetailText)
        btnStartRecording = findViewById(R.id.btnStartRecording)
        blackoutOverlay = findViewById(R.id.blackoutOverlay)
        blackoutControls = findViewById(R.id.blackoutControls)
        blackoutStatusText = findViewById(R.id.blackoutStatusText)
        btnHoldToStop = findViewById(R.id.btnHoldToStop)

        chunkDurationMs = readChunkDurationOverride(intent)
        setupControls()
        refreshHeader()
        handleRemoteIntent(intent)
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        setIntent(intent)
        chunkDurationMs = readChunkDurationOverride(intent)
        applyWakeFlagsForRemoteIntent(intent)
        handleRemoteIntent(intent)
    }

    override fun onStart() {
        super.onStart()
        RecorderForegroundService.addListener(serviceStateListener)
    }

    override fun onStop() {
        RecorderForegroundService.removeListener(serviceStateListener)
        super.onStop()
    }

    override fun onResume() {
        super.onResume()
        isActivityResumed = true
        refreshHeader()
        if (pendingRemoteStart) {
            pendingRemoteStart = false
            requestStartRecording()
            return
        }
        if (!RecorderForegroundService.currentState.isRecording && chkStageVideo.isChecked) {
            startPreviewIfReady()
        }
    }

    override fun onPause() {
        isActivityResumed = false
        stopPreview()
        super.onPause()
    }

    override fun onDestroy() {
        stopProbePlayback()
        mainHandler.removeCallbacksAndMessages(null)
        super.onDestroy()
    }

    override fun onRequestPermissionsResult(
        requestCode: Int,
        permissions: Array<out String>,
        grantResults: IntArray
    ) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (requestCode != REQ_PERMISSIONS) return

        val micGranted = hasPermission(Manifest.permission.RECORD_AUDIO)
        val camGranted = hasPermission(Manifest.permission.CAMERA)
        if (pendingStartAfterPermissions && !micGranted) {
            Toast.makeText(this, R.string.toast_mic_required, Toast.LENGTH_LONG).show()
            pendingStartAfterPermissions = false
            return
        }
        if (chkStageVideo.isChecked && !camGranted) {
            chkStageVideo.isChecked = false
            Toast.makeText(this, R.string.toast_cam_denied, Toast.LENGTH_SHORT).show()
        } else if (chkStageVideo.isChecked && !RecorderForegroundService.currentState.isRecording) {
            startPreviewIfReady()
        }
        if (pendingStartAfterPermissions) {
            pendingStartAfterPermissions = false
            beginRecording()
        }
    }

    @SuppressLint("ClickableViewAccessibility")
    private fun setupControls() {
        chkStageVideo.setOnCheckedChangeListener { _, isChecked ->
            previewContainer.visibility = if (isChecked) View.VISIBLE else View.GONE
            if (isChecked) {
                if (hasPermission(Manifest.permission.CAMERA)) {
                    startPreviewIfReady()
                } else {
                    requestPermissions(arrayOf(Manifest.permission.CAMERA), REQ_PERMISSIONS)
                }
            } else {
                stopPreview()
            }
        }

        cameraPreview.surfaceTextureListener = object : TextureView.SurfaceTextureListener {
            override fun onSurfaceTextureAvailable(
                surface: SurfaceTexture,
                width: Int,
                height: Int
            ) {
                if (chkStageVideo.isChecked && !RecorderForegroundService.currentState.isRecording) {
                    startPreviewIfReady()
                }
            }

            override fun onSurfaceTextureSizeChanged(
                surface: SurfaceTexture,
                width: Int,
                height: Int
            ) = Unit

            override fun onSurfaceTextureDestroyed(surface: SurfaceTexture): Boolean {
                stopPreview()
                return true
            }

            override fun onSurfaceTextureUpdated(surface: SurfaceTexture) = Unit
        }

        btnStartRecording.setOnClickListener {
            pendingSessionId = null
            requestStartRecording()
        }

        btnSyncNow.setOnClickListener {
            UploadJobService.triggerImmediateUpload(this)
            Toast.makeText(this, R.string.toast_upload_queued, Toast.LENGTH_SHORT).show()
            refreshHeader()
        }

        blackoutOverlay.setOnClickListener {
            blackoutControls.visibility = View.VISIBLE
            setWindowBrightness(0.08f)
            mainHandler.removeCallbacks(hideBlackoutControlsRunnable)
            mainHandler.postDelayed(hideBlackoutControlsRunnable, 4_000L)
        }

        btnHoldToStop.setOnTouchListener { _, event ->
            when (event.action) {
                MotionEvent.ACTION_DOWN -> {
                    mainHandler.removeCallbacks(hideBlackoutControlsRunnable)
                    btnHoldToStop.text = getString(R.string.holding_to_stop)
                    mainHandler.postDelayed(stopHoldRunnable, 2_000L)
                    true
                }

                MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                    mainHandler.removeCallbacks(stopHoldRunnable)
                    btnHoldToStop.text = getString(R.string.hold_to_stop)
                    mainHandler.postDelayed(hideBlackoutControlsRunnable, 4_000L)
                    true
                }

                else -> false
            }
        }
    }

    private fun renderRecordingState(st: RecorderForegroundService.RecordingState) {
        if (st.isRecording) {
            enterBlackoutUi()
            val mm = st.elapsedSec / 60
            val ss = st.elapsedSec % 60
            val mb = st.audioBytes / (1024 * 1024)
            val errPart = if (st.statusNote.isNotBlank()) "\n${st.statusNote}" else ""
            blackoutStatusText.text = if (st.videoEnabled) {
                val framesText = resources.getQuantityString(
                    R.plurals.video_frames_count,
                    st.videoFrames,
                    st.videoFrames
                )
                getString(R.string.blackout_status_video, mm, ss, mb, framesText, errPart)
            } else {
                getString(R.string.blackout_status_audio, mm, ss, mb, errPart)
            }
        } else {
            exitBlackoutUi()
            refreshHeader()
        }
    }

    private fun requestStartRecording() {
        val needed = buildList {
            if (!hasPermission(Manifest.permission.RECORD_AUDIO)) {
                add(Manifest.permission.RECORD_AUDIO)
            }
            if (chkStageVideo.isChecked && !hasPermission(Manifest.permission.CAMERA)) {
                add(Manifest.permission.CAMERA)
            }
            if (!hasPermission(Manifest.permission.POST_NOTIFICATIONS)) {
                add(Manifest.permission.POST_NOTIFICATIONS)
            }
        }
        if (needed.isNotEmpty()) {
            pendingStartAfterPermissions = true
            requestPermissions(needed.toTypedArray(), REQ_PERMISSIONS)
        } else {
            beginRecording()
        }
    }

    private fun applyWakeFlagsForRemoteIntent(intent: Intent?) {
        if (RemoteControl.parseAction(intent?.getStringExtra(RemoteControl.EXTRA_ACTION)) != null) {
            setShowWhenLocked(true)
            setTurnScreenOn(true)
        }
    }

    private fun handleRemoteIntent(intent: Intent?) {
        if (intent == null) return
        val dropboxOverride = intent.getStringExtra(RemoteControl.EXTRA_DROPBOX_URL)?.trim()
        if (!dropboxOverride.isNullOrEmpty()) {
            LanDropboxDiscovery.saveLastDropboxUrl(this, dropboxOverride)
            intent.removeExtra(RemoteControl.EXTRA_DROPBOX_URL)
        }

        val action = RemoteControl.parseAction(intent.getStringExtra(RemoteControl.EXTRA_ACTION))
            ?: return
        intent.removeExtra(RemoteControl.EXTRA_ACTION)
        Log.i(TAG, "Handling remote control action: $action")

        when (action) {
            RemoteAction.START -> {
                val recordVideo = readOptionalBooleanExtra(intent, RemoteControl.EXTRA_RECORD_VIDEO)
                if (recordVideo != null) {
                    chkStageVideo.isChecked = recordVideo
                }
                pendingSessionId =
                    RemoteControl.sanitizeSessionId(intent.getStringExtra(RemoteControl.EXTRA_SESSION_ID))
                if (isActivityResumed) {
                    requestStartRecording()
                } else {
                    pendingRemoteStart = true
                }
            }

            RemoteAction.STOP -> {
                pendingStartAfterPermissions = false
                pendingRemoteStart = false
                pendingSessionId = null
                stopRecording()
            }

            RemoteAction.SYNC_NOW -> {
                UploadJobService.triggerImmediateUpload(this)
                refreshHeader()
            }

            RemoteAction.PLAY_PROBE -> {
                val rawPath = intent.getStringExtra(RemoteControl.EXTRA_PROBE_PATH)?.trim()
                if (!rawPath.isNullOrEmpty()) {
                    startProbePlayback(rawPath)
                }
            }

            RemoteAction.STOP_PROBE -> {
                stopProbePlayback()
            }
        }
    }

    private fun startProbePlayback(rawPath: String) {
        stopProbePlayback()
        val file = if (rawPath.startsWith("/")) {
            File(rawPath)
        } else {
            File(File(getExternalFilesDir(null), "probes"), rawPath)
        }
        if (!file.isFile) {
            Log.w(TAG, "Probe file not found: ${file.absolutePath}")
            return
        }
        val attrs = AudioAttributes.Builder()
            .setUsage(AudioAttributes.USAGE_MEDIA)
            .setContentType(AudioAttributes.CONTENT_TYPE_SONIFICATION)
            .build()
        runCatching {
            MediaPlayer().apply {
                setAudioAttributes(attrs)
                setDataSource(file.absolutePath)
                setOnCompletionListener { stopProbePlayback() }
                setOnErrorListener { _, what, extra ->
                    Log.w(TAG, "Probe playback error what=$what extra=$extra")
                    stopProbePlayback()
                    true
                }
                prepare()
                start()
            }.also { probePlayer = it }
            Log.i(TAG, "Playing probe: ${file.absolutePath}")
        }.onFailure { err ->
            Log.w(TAG, "Failed to play probe ${file.absolutePath}", err)
            stopProbePlayback()
        }
    }

    private fun stopProbePlayback() {
        val player = probePlayer ?: return
        probePlayer = null
        runCatching { if (player.isPlaying) player.stop() }
        runCatching { player.release() }
    }

    private fun readOptionalBooleanExtra(intent: Intent, key: String): Boolean? {
        if (!intent.hasExtra(key)) return null
        val asString = intent.getStringExtra(key)
        if (asString != null) {
            return RemoteControl.parseBooleanValue(asString)
        }
        return intent.getBooleanExtra(key, false)
    }

    private fun beginRecording() {
        val wantVideo = chkStageVideo.isChecked && hasPermission(Manifest.permission.CAMERA)
        val requestedSessionId = pendingSessionId
        pendingSessionId = null
        stopPreview()
        val intent = Intent(this, RecorderForegroundService::class.java).apply {
            action = RecorderForegroundService.ACTION_START
            putExtra(RecorderForegroundService.EXTRA_RECORD_VIDEO, wantVideo)
            putExtra(RecorderForegroundService.EXTRA_CHUNK_DURATION_MS, chunkDurationMs)
            if (requestedSessionId != null) {
                putExtra(RecorderForegroundService.EXTRA_SESSION_ID, requestedSessionId)
            }
        }
        startForegroundService(intent)
    }

    private fun stopRecording() {
        mainHandler.removeCallbacks(stopHoldRunnable)
        mainHandler.removeCallbacks(hideBlackoutControlsRunnable)
        val intent = Intent(this, RecorderForegroundService::class.java).apply {
            action = RecorderForegroundService.ACTION_STOP
        }
        startService(intent)
    }

    private fun enterBlackoutUi() {
        setupPanel.visibility = View.GONE
        blackoutOverlay.visibility = View.VISIBLE
        // Do NOT hold FLAG_KEEP_SCREEN_ON: letting the display controller and touch digitizer
        // physically sleep saves ~200-350 mW while RecorderForegroundService + PARTIAL_WAKE_LOCK
        // keeps recording raw audio (and front wide 4 fps video) cleanly with the screen off.
        setShowWhenLocked(true)
        setWindowBrightness(0.01f)
        setImmersiveMode(true)
    }

    private fun exitBlackoutUi() {
        mainHandler.removeCallbacks(hideBlackoutControlsRunnable)
        mainHandler.removeCallbacks(stopHoldRunnable)
        blackoutControls.visibility = View.GONE
        blackoutOverlay.visibility = View.GONE
        setupPanel.visibility = View.VISIBLE
        setShowWhenLocked(false)
        setTurnScreenOn(false)
        setWindowBrightness(WindowManager.LayoutParams.BRIGHTNESS_OVERRIDE_NONE)
        setImmersiveMode(false)
    }

    private fun setWindowBrightness(brightness: Float) {
        val params = window.attributes
        params.screenBrightness = brightness
        window.attributes = params
    }

    private fun setImmersiveMode(enabled: Boolean) {
        val controller = window.insetsController ?: return
        if (enabled) {
            controller.systemBarsBehavior =
                WindowInsetsController.BEHAVIOR_SHOW_TRANSIENT_BARS_BY_SWIPE
            controller.hide(WindowInsets.Type.statusBars() or WindowInsets.Type.navigationBars())
        } else {
            controller.show(WindowInsets.Type.statusBars() or WindowInsets.Type.navigationBars())
        }
    }

    @SuppressLint("MissingPermission")
    private fun startPreviewIfReady() {
        if (previewActive || previewCamera != null || !cameraPreview.isAvailable) return
        if (!hasPermission(Manifest.permission.CAMERA)) return

        val cm = getSystemService(CameraManager::class.java)
        val frontId = FrontWideVideoRecorder.findFrontCameraId(cm) ?: return
        val chars = cm.getCameraCharacteristics(frontId)
        val aeComp = FrontWideVideoRecorder.computeSpotlightAeComp(
            chars,
            FrontWideVideoRecorder.TARGET_EV_OFFSET
        )

        previewActive = true
        val thread = HandlerThread("BetterMicPreview").apply { start() }
        val handler = Handler(thread.looper)
        previewThread = thread
        previewHandler = handler

        runCatching {
            cm.openCamera(frontId, object : CameraDevice.StateCallback() {
                override fun onOpened(camera: CameraDevice) {
                    if (!previewActive) {
                        runCatching { camera.close() }
                        previewCloseLatch?.countDown()
                        return
                    }
                    val st = cameraPreview.surfaceTexture
                    if (st == null) {
                        Log.w(TAG, "Preview SurfaceTexture unavailable on camera open")
                        previewActive = false
                        runCatching { camera.close() }
                        previewThread?.quitSafely()
                        previewThread = null
                        previewHandler = null
                        return
                    }
                    previewCamera = camera
                    st.setDefaultBufferSize(1280, 720)
                    val surface = Surface(st)
                    previewSurface = surface
                    val sessionConfig = SessionConfiguration(
                        SessionConfiguration.SESSION_REGULAR,
                        listOf(OutputConfiguration(surface)),
                        { runnable -> handler.post(runnable) },
                        object : CameraCaptureSession.StateCallback() {
                            override fun onConfigured(session: CameraCaptureSession) {
                                if (!previewActive || previewCamera !== camera) return
                                previewSession = session
                                runCatching {
                                    val req =
                                        camera.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW)
                                            .apply {
                                                addTarget(surface)
                                                set(
                                                    CaptureRequest.CONTROL_AE_MODE,
                                                    CaptureRequest.CONTROL_AE_MODE_ON
                                                )
                                                set(
                                                    CaptureRequest.CONTROL_AE_EXPOSURE_COMPENSATION,
                                                    aeComp
                                                )
                                                set(
                                                    CaptureRequest.CONTROL_AF_MODE,
                                                    CaptureRequest.CONTROL_AF_MODE_OFF
                                                )
                                            }.build()
                                    session.setRepeatingRequest(req, null, handler)
                                }.onFailure {
                                    Log.w(TAG, "Preview repeating request failed", it)
                                }
                            }

                            override fun onConfigureFailed(session: CameraCaptureSession) {
                                Log.w(TAG, "Preview capture session configure failed")
                            }
                        }
                    )
                    runCatching { camera.createCaptureSession(sessionConfig) }
                        .onFailure { Log.w(TAG, "Failed to create preview session", it) }
                }

                override fun onDisconnected(camera: CameraDevice) {
                    Log.w(TAG, "Preview camera disconnected")
                    previewActive = false
                    camera.close()
                    previewCamera = null
                }

                override fun onError(camera: CameraDevice, error: Int) {
                    Log.w(TAG, "Preview camera error $error")
                    previewActive = false
                    camera.close()
                    previewCamera = null
                }

                override fun onClosed(camera: CameraDevice) {
                    previewCloseLatch?.countDown()
                }
            }, handler)
        }.onFailure {
            Log.w(TAG, "Failed to open front preview camera", it)
            previewActive = false
            previewThread?.quitSafely()
            previewThread = null
            previewHandler = null
        }
    }

    private fun stopPreview() {
        previewActive = false
        val session = previewSession
        val camera = previewCamera
        val surface = previewSurface
        val thread = previewThread
        previewSession = null
        previewCamera = null
        previewSurface = null
        previewThread = null
        previewHandler = null

        runCatching { session?.stopRepeating() }
        if (camera != null) {
            val latch = CountDownLatch(1)
            previewCloseLatch = latch
            runCatching { camera.close() }
            runCatching { latch.await(1_500L, TimeUnit.MILLISECONDS) }
            previewCloseLatch = null
        }
        runCatching { surface?.release() }
        thread?.quitSafely()
        runCatching { thread?.join(500L) }
    }

    private fun refreshHeader() {
        val phoneId = LanDropboxDiscovery.phoneId(this)
        val lastUrl = LanDropboxDiscovery.lastDropboxUrl(this)
        val pending =
            UploadJobService.listPendingSessionDirs(UploadJobService.sessionsDir(this)).size
        val batt = readBatteryPct()
        val modeTag =
            getString(if (isAirplaneModeOn()) R.string.mode_airplane_on else R.string.mode_radios_on)
        statusHeader.text =
            getString(R.string.status_header_format, phoneId, batt, modeTag, pending)
        uploadDetailText.text = if (lastUrl != null) {
            getString(R.string.dropbox_last_summary, lastUrl)
        } else {
            getString(R.string.dropbox_auto_summary, LanDropboxDiscovery.DEFAULT_PORT)
        }
    }

    private fun readChunkDurationOverride(intent: Intent?): Long {
        val raw = intent?.getLongExtra(RecorderForegroundService.EXTRA_CHUNK_DURATION_MS, 0L) ?: 0L
        return if (raw > 0L) raw else DEFAULT_CHUNK_DURATION_MS
    }

    private fun hasPermission(permission: String): Boolean =
        checkSelfPermission(permission) == PackageManager.PERMISSION_GRANTED

    companion object {
        private const val TAG = "MainActivity"
        private const val REQ_PERMISSIONS = 1001
    }
}
