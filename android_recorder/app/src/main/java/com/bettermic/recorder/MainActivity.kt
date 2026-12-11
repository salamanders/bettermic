package com.bettermic.recorder

import android.Manifest
import android.annotation.SuppressLint
import android.app.Activity
import android.app.AlertDialog
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.content.pm.PackageManager
import android.graphics.SurfaceTexture
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CameraDevice
import android.hardware.camera2.CameraManager
import android.hardware.camera2.CaptureRequest
import android.os.BatteryManager
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.HandlerThread
import android.os.Looper
import android.provider.Settings
import android.view.LayoutInflater
import android.view.MotionEvent
import android.view.Surface
import android.view.TextureView
import android.view.View
import android.view.WindowInsets
import android.view.WindowInsetsController
import android.view.WindowManager
import android.widget.Button
import android.widget.CheckBox
import android.widget.EditText
import android.widget.FrameLayout
import android.widget.LinearLayout
import android.widget.RadioButton
import android.widget.RadioGroup
import android.widget.TextView
import android.widget.Toast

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
    private lateinit var btnUploadSettings: Button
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

    private var pendingStartAfterPermissions = false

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

    @SuppressLint("ClickableViewAccessibility")
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        setupPanel = findViewById(R.id.setupPanel)
        statusHeader = findViewById(R.id.statusHeader)
        btnSyncNow = findViewById(R.id.btnSyncNow)
        btnUploadSettings = findViewById(R.id.btnUploadSettings)
        chkStageVideo = findViewById(R.id.chkStageVideo)
        previewContainer = findViewById(R.id.previewContainer)
        cameraPreview = findViewById(R.id.cameraPreview)
        uploadDetailText = findViewById(R.id.uploadDetailText)
        btnStartRecording = findViewById(R.id.btnStartRecording)
        blackoutOverlay = findViewById(R.id.blackoutOverlay)
        blackoutControls = findViewById(R.id.blackoutControls)
        blackoutStatusText = findViewById(R.id.blackoutStatusText)
        btnHoldToStop = findViewById(R.id.btnHoldToStop)

        setupControls()
        refreshHeader()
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
        refreshHeader()
        if (!RecorderForegroundService.currentState.isRecording && chkStageVideo.isChecked) {
            startPreviewIfReady()
        }
    }

    override fun onPause() {
        stopPreview()
        super.onPause()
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
            Toast.makeText(this, "Microphone permission is required.", Toast.LENGTH_LONG).show()
            pendingStartAfterPermissions = false
            return
        }
        if (chkStageVideo.isChecked && !camGranted) {
            chkStageVideo.isChecked = false
            Toast.makeText(this, "Camera permission denied; recording audio only.", Toast.LENGTH_SHORT).show()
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
            override fun onSurfaceTextureAvailable(surface: SurfaceTexture, width: Int, height: Int) {
                if (chkStageVideo.isChecked && !RecorderForegroundService.currentState.isRecording) {
                    startPreviewIfReady()
                }
            }
            override fun onSurfaceTextureSizeChanged(surface: SurfaceTexture, width: Int, height: Int) = Unit
            override fun onSurfaceTextureDestroyed(surface: SurfaceTexture): Boolean {
                stopPreview()
                return true
            }
            override fun onSurfaceTextureUpdated(surface: SurfaceTexture) = Unit
        }

        btnStartRecording.setOnClickListener {
            val needed = mutableListOf<String>()
            if (!hasPermission(Manifest.permission.RECORD_AUDIO)) {
                needed.add(Manifest.permission.RECORD_AUDIO)
            }
            if (chkStageVideo.isChecked && !hasPermission(Manifest.permission.CAMERA)) {
                needed.add(Manifest.permission.CAMERA)
            }
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU &&
                !hasPermission(Manifest.permission.POST_NOTIFICATIONS)
            ) {
                needed.add(Manifest.permission.POST_NOTIFICATIONS)
            }
            if (needed.isNotEmpty()) {
                pendingStartAfterPermissions = true
                requestPermissions(needed.toTypedArray(), REQ_PERMISSIONS)
            } else {
                beginRecording()
            }
        }

        btnUploadSettings.setOnClickListener { showUploadSettingsDialog() }

        btnSyncNow.setOnClickListener {
            UploadJobService.scheduleWifiUpload(this)
            Toast.makeText(this, "Wi-Fi upload queued for pending recordings.", Toast.LENGTH_SHORT).show()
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
                    btnHoldToStop.text = "HOLDING..."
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
            val vidPart = if (st.videoEnabled) " • ${st.videoFrames} frames" else ""
            val errPart = if (st.statusNote.isNotBlank()) "\n${st.statusNote}" else ""
            blackoutStatusText.text =
                "REC %02d:%02d • %d MB%s%s".format(mm, ss, mb, vidPart, errPart)
        } else {
            exitBlackoutUi()
            refreshHeader()
        }
    }

    private fun beginRecording() {
        val wantVideo = chkStageVideo.isChecked && hasPermission(Manifest.permission.CAMERA)
        stopPreview()
        val intent = Intent(this, RecorderForegroundService::class.java).apply {
            action = RecorderForegroundService.ACTION_START
            putExtra(RecorderForegroundService.EXTRA_RECORD_VIDEO, wantVideo)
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
        setWindowBrightness(WindowManager.LayoutParams.BRIGHTNESS_OVERRIDE_NONE)
        setImmersiveMode(false)
    }

    private fun setWindowBrightness(brightness: Float) {
        val params = window.attributes
        params.screenBrightness = brightness
        window.attributes = params
    }

    private fun setImmersiveMode(enabled: Boolean) {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            val controller = window.insetsController ?: return
            if (enabled) {
                controller.systemBarsBehavior =
                    WindowInsetsController.BEHAVIOR_SHOW_TRANSIENT_BARS_BY_SWIPE
                controller.hide(WindowInsets.Type.statusBars() or WindowInsets.Type.navigationBars())
            } else {
                controller.show(WindowInsets.Type.statusBars() or WindowInsets.Type.navigationBars())
            }
        } else {
            @Suppress("DEPRECATION")
            window.decorView.systemUiVisibility = if (enabled) {
                View.SYSTEM_UI_FLAG_IMMERSIVE_STICKY or
                    View.SYSTEM_UI_FLAG_FULLSCREEN or
                    View.SYSTEM_UI_FLAG_HIDE_NAVIGATION
            } else {
                View.SYSTEM_UI_FLAG_VISIBLE
            }
        }
    }

    @SuppressLint("MissingPermission")
    private fun startPreviewIfReady() {
        if (previewCamera != null || !cameraPreview.isAvailable) return
        if (!hasPermission(Manifest.permission.CAMERA)) return

        val cm = getSystemService(Context.CAMERA_SERVICE) as CameraManager
        val frontId = FrontWideVideoRecorder.findFrontCameraId(cm) ?: return
        val chars = cm.getCameraCharacteristics(frontId)
        val aeComp = FrontWideVideoRecorder.computeSpotlightAeComp(chars, FrontWideVideoRecorder.TARGET_EV_OFFSET)

        previewThread = HandlerThread("BetterMicPreview").apply { start() }
        previewHandler = Handler(previewThread!!.looper)

        runCatching {
            cm.openCamera(frontId, object : CameraDevice.StateCallback() {
                override fun onOpened(camera: CameraDevice) {
                    previewCamera = camera
                    val st = cameraPreview.surfaceTexture ?: return
                    st.setDefaultBufferSize(1280, 720)
                    val surface = Surface(st)
                    @Suppress("DEPRECATION")
                    camera.createCaptureSession(
                        listOf(surface),
                        object : CameraCaptureSession.StateCallback() {
                            override fun onConfigured(session: CameraCaptureSession) {
                                previewSession = session
                                val req = camera.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW).apply {
                                    addTarget(surface)
                                    set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_ON)
                                    set(CaptureRequest.CONTROL_AE_EXPOSURE_COMPENSATION, aeComp)
                                    set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_OFF)
                                }.build()
                                runCatching { session.setRepeatingRequest(req, null, previewHandler) }
                            }
                            override fun onConfigureFailed(session: CameraCaptureSession) = Unit
                        },
                        previewHandler
                    )
                }

                override fun onDisconnected(camera: CameraDevice) {
                    camera.close()
                    previewCamera = null
                }

                override fun onError(camera: CameraDevice, error: Int) {
                    camera.close()
                    previewCamera = null
                }
            }, previewHandler)
        }
    }

    private fun stopPreview() {
        runCatching { previewSession?.close() }
        previewSession = null
        runCatching { previewCamera?.close() }
        previewCamera = null
        previewThread?.quitSafely()
        previewThread?.join(500L)
        previewThread = null
        previewHandler = null
    }

    private fun showUploadSettingsDialog() {
        val current = UploadConfig.load(this)
        val view = LayoutInflater.from(this).inflate(R.layout.dialog_upload_settings, null)
        val etPhone = view.findViewById<EditText>(R.id.etPhoneLabel).apply { setText(current.phoneId) }
        val rgMode = view.findViewById<RadioGroup>(R.id.rgUploadMode)
        val rbLocal = view.findViewById<RadioButton>(R.id.rbLocalDropbox)
        val rbFirebase = view.findViewById<RadioButton>(R.id.rbFirebase)
        val etLocal = view.findViewById<EditText>(R.id.etLocalUrl).apply { setText(current.localDropboxUrl) }
        val etBucket = view.findViewById<EditText>(R.id.etFirebaseBucket).apply { setText(current.firebaseBucket) }
        val etProj = view.findViewById<EditText>(R.id.etFirebaseProjectId).apply { setText(current.firebaseProjectId) }
        val etToken = view.findViewById<EditText>(R.id.etAuthToken).apply { setText(current.authToken) }

        if (current.mode == UploadConfig.Mode.FIREBASE) rbFirebase.isChecked = true else rbLocal.isChecked = true

        AlertDialog.Builder(this)
            .setTitle("Wi-Fi Dropbox Target")
            .setView(view)
            .setPositiveButton("Save") { _, _ ->
                val mode = if (rgMode.checkedRadioButtonId == R.id.rbFirebase) {
                    UploadConfig.Mode.FIREBASE
                } else {
                    UploadConfig.Mode.LOCAL_DROPBOX
                }
                val updated = UploadConfig(
                    phoneId = etPhone.text.toString().ifBlank { UploadConfig.defaultPhoneId(this) },
                    mode = mode,
                    localDropboxUrl = etLocal.text.toString().ifBlank { UploadConfig.DEFAULT_LOCAL_URL },
                    firebaseBucket = etBucket.text.toString(),
                    firebaseProjectId = etProj.text.toString(),
                    authToken = etToken.text.toString()
                )
                UploadConfig.save(this, updated)
                UploadJobService.scheduleWifiUpload(this)
                refreshHeader()
            }
            .setNegativeButton("Cancel", null)
            .show()
    }

    private fun refreshHeader() {
        val config = UploadConfig.load(this)
        val pending = UploadJobService.listPendingSessionDirs(UploadJobService.sessionsDir(this)).size
        val batt = readBatteryPct()
        val airplane = Settings.Global.getInt(contentResolver, Settings.Global.AIRPLANE_MODE_ON, 0) != 0
        val modeTag = if (airplane) "Airplane ON" else "Wi-Fi/Radios ON"
        statusHeader.text = "${config.phoneId} • $batt% • $modeTag • Pending: $pending"
        uploadDetailText.text = config.summaryText()
    }

    private fun readBatteryPct(): Int {
        val intent = registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
        val level = intent?.getIntExtra(BatteryManager.EXTRA_LEVEL, -1) ?: -1
        val scale = intent?.getIntExtra(BatteryManager.EXTRA_SCALE, 100) ?: 100
        return if (level >= 0 && scale > 0) (level * 100) / scale else -1
    }

    private fun hasPermission(permission: String): Boolean =
        checkSelfPermission(permission) == PackageManager.PERMISSION_GRANTED

    companion object {
        private const val REQ_PERMISSIONS = 1001
    }
}
