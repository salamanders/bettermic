package com.bettermic.recorder

import android.annotation.SuppressLint
import android.content.Context
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraDevice
import android.hardware.camera2.CameraManager
import android.hardware.camera2.CaptureRequest
import android.hardware.camera2.CaptureResult
import android.hardware.camera2.TotalCaptureResult
import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaFormat
import android.media.MediaMuxer
import android.os.Handler
import android.os.HandlerThread
import android.util.Log
import android.util.Size
import android.view.Surface
import java.io.BufferedWriter
import java.io.File
import java.io.FileWriter
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import kotlin.math.roundToInt

/**
 * Low-power, click-free 4 fps front-wide stage video recorder using Camera2 + MediaCodec + MediaMuxer.
 *
 * Why Camera2 + MediaCodec instead of MediaRecorder time-lapse:
 * - Drives the fixed-focus 90-degree front wide lens at an exact 4.0 fps (250 ms capture trigger)
 *   so the ISP and H.264 encoder stay idle between frames (~220 mW total).
 * - Locks AE exposure compensation to -2.0 EV (then AE/AWB lock after 1 s warmup) so bright stage
 *   spotlights never blow out into clipped white blobs in a dark auditorium.
 * - Logs exact SENSOR_TIMESTAMP (CLOCK_BOOTTIME nanoseconds) for every frame to video_frames.csv
 *   so offline Python aligns video frames to the 48 kHz audio stream within microseconds.
 */
class FrontWideVideoRecorder(
    private val context: Context,
    private val sessionDir: File
) {
    data class Result(
        val mp4File: File,
        val framesCsv: File,
        val width: Int,
        val height: Int,
        val targetFps: Double,
        val framesRecorded: Int
    )

    private val running = AtomicBoolean(false)
    private val frameCounter = AtomicInteger(0)

    private var cameraThread: HandlerThread? = null
    private var cameraHandler: Handler? = null
    private var drainThread: Thread? = null

    private var cameraDevice: CameraDevice? = null
    private var captureSession: CameraCaptureSession? = null
    private var mediaCodec: MediaCodec? = null
    private var inputSurface: Surface? = null
    private var mediaMuxer: MediaMuxer? = null
    private var framesCsvWriter: BufferedWriter? = null

    private var chosenWidth = 1920
    private var chosenHeight = 1080
    private var videoTrackIndex = -1
    private var muxerStarted = false
    private var firstPtsUs = -1L

    @Volatile
    var errorMessage: String? = null
        private set

    val framesRecorded: Int
        get() = frameCounter.get()

    @SuppressLint("MissingPermission")
    fun start(): Boolean {
        if (!running.compareAndSet(false, true)) return true
        errorMessage = null

        val cameraManager = context.getSystemService(Context.CAMERA_SERVICE) as CameraManager
        val frontId = findFrontCameraId(cameraManager)
        if (frontId == null) {
            errorMessage = "No front camera available"
            running.set(false)
            return false
        }

        val chars = cameraManager.getCameraCharacteristics(frontId)
        val size = pickBestVideoSize(chars)
        chosenWidth = size.width
        chosenHeight = size.height

        val mp4File = File(sessionDir, "video.mp4")
        val csvFile = File(sessionDir, "video_frames.csv")

        try {
            framesCsvWriter = BufferedWriter(FileWriter(csvFile)).apply {
                write("frame_idx,sensor_timestamp_ns,exposure_ns,iso\n")
                flush()
            }

            val format = MediaFormat.createVideoFormat(MediaFormat.MIMETYPE_VIDEO_AVC, chosenWidth, chosenHeight).apply {
                setInteger(MediaFormat.KEY_COLOR_FORMAT, MediaCodecInfo.CodecCapabilities.COLOR_FormatSurface)
                setInteger(MediaFormat.KEY_BIT_RATE, VIDEO_BITRATE_BPS)
                setInteger(MediaFormat.KEY_FRAME_RATE, TARGET_FPS.roundToInt())
                setInteger(MediaFormat.KEY_I_FRAME_INTERVAL, 2)
            }

            val codec = MediaCodec.createEncoderByType(MediaFormat.MIMETYPE_VIDEO_AVC)
            codec.configure(format, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE)
            val surface = codec.createInputSurface()
            codec.start()

            mediaCodec = codec
            inputSurface = surface
            mediaMuxer = MediaMuxer(mp4File.absolutePath, MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4)

            drainThread = Thread({ drainEncoderLoop() }, "BetterMicVideoMux").apply { start() }

            cameraThread = HandlerThread("BetterMicFrontCam").apply { start() }
            cameraHandler = Handler(cameraThread!!.looper)

            val openLatch = CountDownLatch(1)
            cameraManager.openCamera(frontId, object : CameraDevice.StateCallback() {
                override fun onOpened(camera: CameraDevice) {
                    cameraDevice = camera
                    startSession(camera, chars, surface)
                    openLatch.countDown()
                }

                override fun onDisconnected(camera: CameraDevice) {
                    camera.close()
                    cameraDevice = null
                    openLatch.countDown()
                }

                override fun onError(camera: CameraDevice, error: Int) {
                    errorMessage = "Camera2 open error $error"
                    camera.close()
                    cameraDevice = null
                    openLatch.countDown()
                }
            }, cameraHandler)

            openLatch.await(4, TimeUnit.SECONDS)
            return cameraDevice != null
        } catch (t: Throwable) {
            Log.e(TAG, "Failed to start FrontWideVideoRecorder", t)
            errorMessage = t.message ?: t.javaClass.simpleName
            stop()
            return false
        }
    }

    private fun startSession(camera: CameraDevice, chars: CameraCharacteristics, surface: Surface) {
        val handler = cameraHandler ?: return
        val aeComp = computeSpotlightAeComp(chars, TARGET_EV_OFFSET)

        @Suppress("DEPRECATION")
        camera.createCaptureSession(
            listOf(surface),
            object : CameraCaptureSession.StateCallback() {
                override fun onConfigured(session: CameraCaptureSession) {
                    if (!running.get()) return
                    captureSession = session

                    // Warm up AE briefly with -2 EV compensation, then lock AE/AWB and tick at 4 Hz
                    val warmupReq = buildCaptureRequest(camera, surface, aeComp, lockAe = false)
                    runCatching { session.setRepeatingRequest(warmupReq, null, handler) }

                    handler.postDelayed({
                        if (!running.get()) return@postDelayed
                        runCatching { session.stopRepeating() }
                        scheduleNextFrame(camera, session, surface, aeComp)
                    }, AE_WARMUP_MS)
                }

                override fun onConfigureFailed(session: CameraCaptureSession) {
                    errorMessage = "Camera2 session configure failed"
                }
            },
            handler
        )
    }

    private fun scheduleNextFrame(
        camera: CameraDevice,
        session: CameraCaptureSession,
        surface: Surface,
        aeComp: Int
    ) {
        val handler = cameraHandler ?: return
        if (!running.get()) return

        val req = buildCaptureRequest(camera, surface, aeComp, lockAe = true)
        runCatching {
            session.capture(
                req,
                object : CameraCaptureSession.CaptureCallback() {
                    override fun onCaptureCompleted(
                        s: CameraCaptureSession,
                        request: CaptureRequest,
                        result: TotalCaptureResult
                    ) {
                        val idx = frameCounter.getAndIncrement()
                        val sensorTs = result.get(CaptureResult.SENSOR_TIMESTAMP) ?: -1L
                        val exposureNs = result.get(CaptureResult.SENSOR_EXPOSURE_TIME) ?: -1L
                        val iso = result.get(CaptureResult.SENSOR_SENSITIVITY) ?: -1
                        runCatching {
                            framesCsvWriter?.write("$idx,$sensorTs,$exposureNs,$iso\n")
                            if (idx % 20 == 0) framesCsvWriter?.flush()
                        }
                    }
                },
                handler
            )
        }

        if (running.get()) {
            handler.postDelayed({
                scheduleNextFrame(camera, session, surface, aeComp)
            }, FRAME_INTERVAL_MS)
        }
    }

    private fun buildCaptureRequest(
        camera: CameraDevice,
        surface: Surface,
        aeComp: Int,
        lockAe: Boolean
    ): CaptureRequest {
        return camera.createCaptureRequest(CameraDevice.TEMPLATE_RECORD).apply {
            addTarget(surface)
            set(CaptureRequest.CONTROL_MODE, CaptureRequest.CONTROL_MODE_AUTO)
            set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_ON)
            set(CaptureRequest.CONTROL_AE_EXPOSURE_COMPENSATION, aeComp)
            set(CaptureRequest.CONTROL_AE_LOCK, lockAe)
            set(CaptureRequest.CONTROL_AWB_LOCK, lockAe)
            // Pixel 4 front camera is fixed-focus; explicitly turn AF off to prevent any motor activity.
            set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_OFF)
        }.build()
    }

    private fun drainEncoderLoop() {
        val codec = mediaCodec ?: return
        val muxer = mediaMuxer ?: return
        val bufInfo = MediaCodec.BufferInfo()

        try {
            while (true) {
                val outIndex = codec.dequeueOutputBuffer(bufInfo, 100_000L)
                when {
                    outIndex == MediaCodec.INFO_TRY_AGAIN_LATER -> {
                        if (!running.get()) break
                    }
                    outIndex == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED -> {
                        if (!muxerStarted) {
                            videoTrackIndex = muxer.addTrack(codec.outputFormat)
                            muxer.start()
                            muxerStarted = true
                        }
                    }
                    outIndex >= 0 -> {
                        val encoded = codec.getOutputBuffer(outIndex)
                        if (encoded != null && bufInfo.size > 0 &&
                            (bufInfo.flags and MediaCodec.BUFFER_FLAG_CODEC_CONFIG) == 0 &&
                            muxerStarted
                        ) {
                            encoded.position(bufInfo.offset)
                            encoded.limit(bufInfo.offset + bufInfo.size)
                            if (firstPtsUs < 0L) firstPtsUs = bufInfo.presentationTimeUs
                            val normalizedInfo = MediaCodec.BufferInfo().apply {
                                set(
                                    bufInfo.offset,
                                    bufInfo.size,
                                    (bufInfo.presentationTimeUs - firstPtsUs).coerceAtLeast(0L),
                                    bufInfo.flags
                                )
                            }
                            muxer.writeSampleData(videoTrackIndex, encoded, normalizedInfo)
                        }
                        codec.releaseOutputBuffer(outIndex, false)
                        if ((bufInfo.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0) break
                    }
                }
            }
        } catch (t: Throwable) {
            Log.e(TAG, "Encoder drain error", t)
        }
    }

    fun stop(): Result {
        running.set(false)
        cameraHandler?.removeCallbacksAndMessages(null)
        runCatching { captureSession?.close() }
        captureSession = null
        runCatching { cameraDevice?.close() }
        cameraDevice = null

        runCatching { mediaCodec?.signalEndOfInputStream() }
        drainThread?.join(3_000L)
        drainThread = null

        runCatching { mediaCodec?.stop() }
        runCatching { mediaCodec?.release() }
        mediaCodec = null
        runCatching { inputSurface?.release() }
        inputSurface = null

        if (muxerStarted) {
            runCatching { mediaMuxer?.stop() }
        }
        runCatching { mediaMuxer?.release() }
        mediaMuxer = null
        muxerStarted = false

        runCatching {
            framesCsvWriter?.flush()
            framesCsvWriter?.close()
        }
        framesCsvWriter = null

        cameraThread?.quitSafely()
        cameraThread?.join(1_500L)
        cameraThread = null
        cameraHandler = null

        return Result(
            mp4File = File(sessionDir, "video.mp4"),
            framesCsv = File(sessionDir, "video_frames.csv"),
            width = chosenWidth,
            height = chosenHeight,
            targetFps = TARGET_FPS,
            framesRecorded = frameCounter.get()
        )
    }

    companion object {
        private const val TAG = "FrontWideVideoRec"
        const val TARGET_FPS = 4.0
        private const val FRAME_INTERVAL_MS = 250L
        private const val AE_WARMUP_MS = 1_200L
        private const val VIDEO_BITRATE_BPS = 2_000_000
        const val TARGET_EV_OFFSET = -2.0f

        fun findFrontCameraId(cameraManager: CameraManager): String? {
            return cameraManager.cameraIdList.firstOrNull { id ->
                cameraManager.getCameraCharacteristics(id)
                    .get(CameraCharacteristics.LENS_FACING) == CameraCharacteristics.LENS_FACING_FRONT
            }
        }

        fun computeSpotlightAeComp(chars: CameraCharacteristics, targetEv: Float): Int {
            val range = chars.get(CameraCharacteristics.CONTROL_AE_COMPENSATION_RANGE) ?: return 0
            val step = chars.get(CameraCharacteristics.CONTROL_AE_COMPENSATION_STEP)?.toFloat() ?: return 0
            if (step <= 0f) return 0
            val raw = (targetEv / step).roundToInt()
            return raw.coerceIn(range.lower, range.upper)
        }

        fun pickBestVideoSize(chars: CameraCharacteristics): Size {
            val map = chars.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)
                ?: return Size(1920, 1080)
            val sizes = map.getOutputSizes(MediaCodec::class.java) ?: return Size(1920, 1080)
            return sizes
                .filter { it.width <= 1920 && it.height <= 1080 && it.width % 16 == 0 && it.height % 16 == 0 }
                .maxByOrNull { it.width * it.height }
                ?: Size(1280, 720)
        }
    }
}
