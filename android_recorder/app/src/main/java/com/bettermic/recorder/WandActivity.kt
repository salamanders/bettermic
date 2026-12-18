package com.bettermic.recorder

import android.app.Activity
import android.content.Intent
import android.graphics.Color
import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioTrack
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.util.Log
import android.view.Gravity
import android.view.WindowInsets
import android.view.WindowInsetsController
import android.view.WindowManager
import android.widget.FrameLayout
import android.widget.TextView
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * Standalone T1 OLED Calibration Wand strobe flasher (zero dependencies, no blackoutOverlay).
 *
 * Defaults to a 12 s dark AE settle phase so recording Pixel 4 cameras lock -2.0 EV
 * cleanly before full-screen white/black optical sync pulses start.
 *
 * Launch via ADB:
 *   am start -n com.bettermic.recorder/.WandActivity \
 *     --es session_id wand_test --ei settle_sec 12 --ei symbol_ms 500 --ei pulses 32 --ez with_audio true
 */
class WandActivity : Activity() {
    private val handler = Handler(Looper.getMainLooper())
    private lateinit var flashSurface: FrameLayout
    private lateinit var statusLabel: TextView

    private var schedule: List<WandProtocol.StrobeEvent> = emptyList()
    private var logFile: File? = null
    private var baseBootNs: Long = 0L
    private var isRunning: Boolean = false
    private var withAudio: Boolean = false
    private var zcPcm: ShortArray? = null

    private val scheduledRunnables = mutableListOf<Runnable>()

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setShowWhenLocked(true)
        setTurnScreenOn(true)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        setMaxBrightness(true)

        flashSurface = FrameLayout(this).apply {
            setBackgroundColor(Color.BLACK)
            setOnClickListener {
                if (isRunning) {
                    stopStrobeAndFinish()
                } else {
                    startStrobeFromIntent(intent)
                }
            }
        }
        statusLabel = TextView(this).apply {
            setTextColor(Color.GRAY)
            textSize = 18f
            gravity = Gravity.CENTER
            text = "T1 Wand Ready — Tap to Strobe"
        }
        flashSurface.addView(
            statusLabel,
            FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.WRAP_CONTENT,
                FrameLayout.LayoutParams.WRAP_CONTENT,
                Gravity.CENTER
            )
        )
        setContentView(flashSurface)
        enterImmersiveMode()

        if (intent?.getBooleanExtra(EXTRA_AUTO_START, true) == true) {
            startStrobeFromIntent(intent)
        }
    }

    override fun onNewIntent(newIntent: Intent) {
        super.onNewIntent(newIntent)
        setIntent(newIntent)
        if (newIntent.getStringExtra("action") == "stop") {
            stopStrobeAndFinish()
            return
        }
        startStrobeFromIntent(newIntent)
    }

    override fun onDestroy() {
        clearScheduledCallbacks()
        setMaxBrightness(false)
        super.onDestroy()
    }

    private fun startStrobeFromIntent(src: Intent?) {
        clearScheduledCallbacks()
        val settleSec = src?.getIntExtra(EXTRA_SETTLE_SEC, WandProtocol.DEFAULT_SETTLE_SEC)
            ?: WandProtocol.DEFAULT_SETTLE_SEC
        val symbolMs = src?.getIntExtra(EXTRA_SYMBOL_MS, WandProtocol.DEFAULT_SYMBOL_MS.toInt())?.toLong()
            ?: WandProtocol.DEFAULT_SYMBOL_MS
        val pulses = src?.getIntExtra(EXTRA_PULSES, WandProtocol.DEFAULT_PULSE_COUNT)
            ?: WandProtocol.DEFAULT_PULSE_COUNT
        withAudio = src?.getBooleanExtra(EXTRA_WITH_AUDIO, false) ?: false
        val sessionId = RemoteControl.sanitizeSessionId(src?.getStringExtra(RemoteControl.EXTRA_SESSION_ID))
            ?: SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())

        if (withAudio && zcPcm == null) {
            zcPcm = WandProtocol.generateZadoffChuPcm16()
        }

        schedule = WandProtocol.buildSchedule(settleSec = settleSec, symbolMs = symbolMs, pulseCount = pulses)
        val outDir = File(File(getExternalFilesDir(null), "wand"), sessionId).apply { mkdirs() }
        logFile = File(outDir, "wand_strobe_log.csv").apply {
            writeText("event_idx,phase,is_white,code_value,scheduled_offset_ms,boottime_ns,wall_time_ms\n")
        }

        baseBootNs = SystemClock.elapsedRealtimeNanos()
        isRunning = true
        setMaxBrightness(true)
        flashSurface.setBackgroundColor(Color.BLACK)
        Log.i(TAG, "Starting T1 Wand session=$sessionId settle=${settleSec}s symbol=${symbolMs}ms pulses=$pulses audio=$withAudio")

        for (ev in schedule) {
            val r = Runnable { applyEvent(ev) }
            scheduledRunnables.add(r)
            handler.postDelayed(r, ev.startOffsetMs)
        }
        val totalEndMs = schedule.lastOrNull()?.endOffsetMs ?: 0L
        val doneRunnable = Runnable { stopStrobeAndFinish() }
        scheduledRunnables.add(doneRunnable)
        handler.postDelayed(doneRunnable, totalEndMs + 250L)
    }

    private fun applyEvent(ev: WandProtocol.StrobeEvent) {
        val bootNs = SystemClock.elapsedRealtimeNanos()
        val wallMs = System.currentTimeMillis()
        flashSurface.setBackgroundColor(if (ev.isWhite) Color.WHITE else Color.BLACK)
        statusLabel.text = when (ev.phase) {
            "ae_settle" -> "AE Settle ${(ev.endOffsetMs - ev.startOffsetMs) / 1000L}s"
            else -> ""
        }
        logFile?.appendText(
            "${ev.index},${ev.phase},${if (ev.isWhite) 1 else 0},${ev.codeValue},${ev.startOffsetMs},$bootNs,$wallMs\n"
        )
        if (withAudio && ev.phase == "strobe" && ev.isWhite) {
            playZadoffChuBurstAsync()
        }
    }

    private fun playZadoffChuBurstAsync() {
        val pcm = zcPcm ?: return
        Thread {
            runCatching {
                val minBuf = AudioTrack.getMinBufferSize(
                    SAMPLE_RATE_HZ,
                    AudioFormat.CHANNEL_OUT_MONO,
                    AudioFormat.ENCODING_PCM_16BIT
                )
                val bufBytes = maxOf(minBuf, pcm.size * 2)
                val track = AudioTrack.Builder()
                    .setAudioAttributes(
                        AudioAttributes.Builder()
                            .setUsage(AudioAttributes.USAGE_MEDIA)
                            .setContentType(AudioAttributes.CONTENT_TYPE_SONIFICATION)
                            .build()
                    )
                    .setAudioFormat(
                        AudioFormat.Builder()
                            .setEncoding(AudioFormat.ENCODING_PCM_16BIT)
                            .setSampleRate(SAMPLE_RATE_HZ)
                            .setChannelMask(AudioFormat.CHANNEL_OUT_MONO)
                            .build()
                    )
                    .setBufferSizeInBytes(bufBytes)
                    .setTransferMode(AudioTrack.MODE_STATIC)
                    .build()
                track.write(pcm, 0, pcm.size)
                track.play()
                Thread.sleep((pcm.size * 1000L) / SAMPLE_RATE_HZ + 40L)
                track.stop()
                track.release()
            }.onFailure { err ->
                Log.w(TAG, "Wand ZC burst playback failed", err)
            }
        }.start()
    }

    private fun stopStrobeAndFinish() {
        clearScheduledCallbacks()
        isRunning = false
        flashSurface.setBackgroundColor(Color.BLACK)
        setMaxBrightness(false)
        finish()
    }

    private fun clearScheduledCallbacks() {
        for (r in scheduledRunnables) {
            handler.removeCallbacks(r)
        }
        scheduledRunnables.clear()
    }

    private fun setMaxBrightness(max: Boolean) {
        val attrs = window.attributes
        attrs.screenBrightness = if (max) 1.0f else WindowManager.LayoutParams.BRIGHTNESS_OVERRIDE_NONE
        window.attributes = attrs
    }

    private fun enterImmersiveMode() {
        window.insetsController?.let { controller ->
            controller.hide(WindowInsets.Type.statusBars() or WindowInsets.Type.navigationBars())
            controller.systemBarsBehavior = WindowInsetsController.BEHAVIOR_SHOW_TRANSIENT_BARS_BY_SWIPE
        }
    }

    companion object {
        private const val TAG = "WandActivity"
        private const val SAMPLE_RATE_HZ = 48_000
        const val EXTRA_AUTO_START = "auto_start"
        const val EXTRA_SETTLE_SEC = "settle_sec"
        const val EXTRA_SYMBOL_MS = "symbol_ms"
        const val EXTRA_PULSES = "pulses"
        const val EXTRA_WITH_AUDIO = "with_audio"
    }
}
