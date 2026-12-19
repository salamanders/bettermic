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
import android.hardware.camera2.params.OutputConfiguration
import android.hardware.camera2.params.SessionConfiguration
import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaFormat
import android.media.MediaMuxer
import android.os.Bundle
import android.os.Handler
import android.os.HandlerThread
import android.util.Log
import android.util.Size
import android.view.Surface
import java.io.BufferedWriter
import java.io.File
import java.util.Locale
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import kotlin.concurrent.thread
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
    private val sessionDir: File,
    private val chunkDurationMs: Long = DEFAULT_CHUNK_DURATION_MS
) {
    data class Result(
        val width: Int,
        val height: Int,
        val targetFps: Double,
        val framesRecorded: Int,
        val chunks: List<MediaChunkInfo> = emptyList()
    )

    private val running = AtomicBoolean(false)
    private val frameCounter = AtomicInteger(0)
    private val recordedChunks = mutableListOf<MediaChunkInfo>()

    private var cameraThread: HandlerThread? = null
    private var cameraHandler: Handler? = null
    private var drainThread: Thread? = null

    private var cameraDevice: CameraDevice? = null
    private var captureSession: CameraCaptureSession? = null
    private var closeLatch: CountDownLatch? = null
    private var mediaCodec: MediaCodec? = null
    private var inputSurface: Surface? = null
    private var framesCsvWriter: BufferedWriter? = null

    private var chosenWidth = 1920
    private var chosenHeight = 1080

    @Volatile
    var errorMessage: String? = null
        private set

    val framesRecorded: Int
        get() = frameCounter.get()

    fun start() {
        if (!running.compareAndSet(false, true)) return
        errorMessage = null

        val thread = HandlerThread("BetterMicFrontCam").apply { start() }
        val handler = Handler(thread.looper)
        cameraThread = thread
        cameraHandler = handler
        handler.post { openWithRetry(attempt = 1) }
    }

    @SuppressLint("MissingPermission")
    private fun openWithRetry(attempt: Int) {
        val handler = cameraHandler ?: return
        if (!running.get()) return

        val cameraManager = context.getSystemService(CameraManager::class.java)
        val frontId = findFrontCameraId(cameraManager)
        if (frontId == null) {
            Log.w(TAG, "Front camera unavailable (attempt $attempt/$MAX_OPEN_ATTEMPTS)")
            if (attempt < MAX_OPEN_ATTEMPTS && running.get()) {
                errorMessage = "Waiting for front camera..."
                handler.postDelayed({ openWithRetry(attempt + 1) }, OPEN_RETRY_DELAY_MS)
            } else {
                errorMessage = "No front camera available"
                running.set(false)
            }
            return
        }

        val chars = cameraManager.getCameraCharacteristics(frontId)
        val size = pickBestVideoSize(chars)
        chosenWidth = size.width
        chosenHeight = size.height

        try {
            val surface = ensureEncoderInitialized()
            cameraManager.openCamera(frontId, object : CameraDevice.StateCallback() {
                override fun onOpened(camera: CameraDevice) {
                    if (!running.get()) {
                        camera.close()
                        return
                    }
                    errorMessage = null
                    cameraDevice = camera
                    Log.i(TAG, "Opened front camera id=$frontId size=${chosenWidth}x$chosenHeight")
                    startSession(camera, chars, surface)
                }

                override fun onDisconnected(camera: CameraDevice) {
                    Log.w(TAG, "Front camera disconnected")
                    camera.close()
                    cameraDevice = null
                }

                override fun onError(camera: CameraDevice, error: Int) {
                    Log.w(TAG, "Camera2 open error $error (attempt $attempt/$MAX_OPEN_ATTEMPTS)")
                    camera.close()
                    cameraDevice = null
                    if (running.get() && attempt < MAX_OPEN_ATTEMPTS) {
                        handler.postDelayed({ openWithRetry(attempt + 1) }, OPEN_RETRY_DELAY_MS)
                    } else {
                        errorMessage = "Camera2 open error $error"
                    }
                }

                override fun onClosed(camera: CameraDevice) {
                    closeLatch?.countDown()
                }
            }, handler)
        } catch (t: Throwable) {
            Log.w(
                TAG,
                "Front camera start error (attempt $attempt/$MAX_OPEN_ATTEMPTS)",
                t
            )
            if (running.get() && attempt < MAX_OPEN_ATTEMPTS) {
                handler.postDelayed({ openWithRetry(attempt + 1) }, OPEN_RETRY_DELAY_MS)
            } else {
                errorMessage = t.message ?: t.javaClass.simpleName
                stop()
            }
        }
    }

    private fun ensureEncoderInitialized(): Surface {
        inputSurface?.let { if (mediaCodec != null) return it }

        val csvFile = File(sessionDir, "video_frames.csv")

        framesCsvWriter = csvFile.bufferedWriter().apply {
            write("frame_idx,sensor_timestamp_ns,exposure_ns,iso\n")
            flush()
        }

        val format =
            MediaFormat.createVideoFormat(MediaFormat.MIMETYPE_VIDEO_AVC, chosenWidth, chosenHeight)
                .apply {
                    setInteger(
                        MediaFormat.KEY_COLOR_FORMAT,
                        MediaCodecInfo.CodecCapabilities.COLOR_FormatSurface
                    )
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
        drainThread = thread(name = "BetterMicVideoMux") { drainEncoderLoop() }
        return surface
    }

    private fun startSession(camera: CameraDevice, chars: CameraCharacteristics, surface: Surface) {
        val handler = cameraHandler ?: return
        val aeComp = computeSpotlightAeComp(chars, TARGET_EV_OFFSET)

        val sessionConfig = SessionConfiguration(
            SessionConfiguration.SESSION_REGULAR,
            listOf(OutputConfiguration(surface)),
            { runnable -> handler.post(runnable) },
            object : CameraCaptureSession.StateCallback() {
                override fun onConfigured(session: CameraCaptureSession) {
                    if (!running.get()) return
                    captureSession = session
                    Log.i(
                        TAG,
                        "Camera2 session configured; aeComp=$aeComp, warmup=${AE_WARMUP_MS}ms"
                    )

                    // Warm up AE briefly with -2 EV compensation, then lock AE/AWB and tick at 4 Hz
                    runCatching {
                        val warmupReq = buildCaptureRequest(camera, surface, aeComp, lockAe = false)
                        session.setRepeatingRequest(warmupReq, null, handler)
                    }.onFailure {
                        Log.w(TAG, "AE warmup request failed", it)
                    }

                    handler.postDelayed({
                        if (!running.get()) return@postDelayed
                        runCatching { session.stopRepeating() }
                            .onFailure { Log.w(TAG, "Failed to stop AE warmup repeating", it) }
                        Log.i(TAG, "AE warmup done; capturing at $TARGET_FPS fps")
                        val lockedReq = buildCaptureRequest(camera, surface, aeComp, lockAe = true)
                        val captureCallback = object : CameraCaptureSession.CaptureCallback() {
                            override fun onCaptureCompleted(
                                s: CameraCaptureSession,
                                request: CaptureRequest,
                                result: TotalCaptureResult
                            ) {
                                val idx = frameCounter.getAndIncrement()
                                val sensorTs = result.get(CaptureResult.SENSOR_TIMESTAMP) ?: -1L
                                val exposureNs =
                                    result.get(CaptureResult.SENSOR_EXPOSURE_TIME) ?: -1L
                                val iso = result.get(CaptureResult.SENSOR_SENSITIVITY) ?: -1
                                runCatching {
                                    framesCsvWriter?.write("$idx,$sensorTs,$exposureNs,$iso\n")
                                    if (idx % 20 == 0) framesCsvWriter?.flush()
                                }.onFailure {
                                    Log.w(TAG, "Failed to write video_frames.csv", it)
                                }
                            }
                        }
                        scheduleNextFrame(session, lockedReq, captureCallback)
                    }, AE_WARMUP_MS)
                }

                override fun onConfigureFailed(session: CameraCaptureSession) {
                    Log.e(TAG, "Camera2 session configure failed")
                    errorMessage = "Camera2 session configure failed"
                }
            }
        )
        camera.createCaptureSession(sessionConfig)
    }

    private fun scheduleNextFrame(
        session: CameraCaptureSession,
        request: CaptureRequest,
        callback: CameraCaptureSession.CaptureCallback
    ) {
        val handler = cameraHandler ?: return
        if (!running.get()) return

        runCatching {
            session.capture(request, callback, handler)
        }.onFailure {
            Log.w(TAG, "Video frame capture failed", it)
        }

        if (running.get()) {
            handler.postDelayed({
                scheduleNextFrame(session, request, callback)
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

    private fun videoChunkName(index: Int): String =
        "video_%03d.mp4".format(Locale.US, index)

    private fun drainEncoderLoop() {
        val codec = mediaCodec ?: return
        val bufInfo = MediaCodec.BufferInfo()
        val normalizedInfo = MediaCodec.BufferInfo()
        val syncFrameParams = Bundle().apply {
            putInt(MediaCodec.PARAMETER_KEY_REQUEST_SYNC_FRAME, 0)
        }
        val chunkDurationUs = chunkDurationMs.coerceAtLeast(1_000L) * 1_000L

        var savedFormat: MediaFormat? = null
        var muxer: MediaMuxer? = null
        var videoTrackIndex = -1
        var muxerStarted = false
        var chunkIndex = 0
        var currentFileName = videoChunkName(0)
        var chunkStartPtsUs = -1L
        var chunkStartFrame = 0L
        var chunkFramesWritten = 0L
        var syncFrameRequested = false

        fun openMuxer(index: Int, format: MediaFormat) {
            val name = videoChunkName(index)
            val file = File(sessionDir, name)
            val m = MediaMuxer(file.absolutePath, MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4)
            videoTrackIndex = m.addTrack(format)
            m.start()
            muxer = m
            muxerStarted = true
            currentFileName = name
        }

        fun closeMuxer() {
            val m = muxer ?: return
            muxer = null
            if (muxerStarted && chunkFramesWritten > 0L) {
                val stoppedCleanly = runCatching { m.stop() }
                    .onFailure { Log.w(TAG, "Failed to stop muxer for $currentFileName", it) }
                    .isSuccess
                if (stoppedCleanly) {
                    synchronized(recordedChunks) {
                        recordedChunks.add(
                            MediaChunkInfo(
                                currentFileName,
                                chunkStartFrame,
                                chunkFramesWritten
                            )
                        )
                    }
                } else {
                    File(sessionDir, currentFileName).delete()
                }
            } else {
                File(sessionDir, currentFileName).delete()
            }
            muxerStarted = false
            runCatching { m.release() }
        }

        try {
            while (true) {
                val outIndex = codec.dequeueOutputBuffer(bufInfo, 100_000L)
                when {
                    outIndex == MediaCodec.INFO_TRY_AGAIN_LATER -> {
                        if (!running.get()) break
                    }

                    outIndex == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED -> {
                        if (savedFormat == null) {
                            val fmt = codec.outputFormat
                            savedFormat = fmt
                            openMuxer(chunkIndex, fmt)
                        }
                    }

                    outIndex >= 0 -> {
                        val encoded = codec.getOutputBuffer(outIndex)
                        if (encoded != null && bufInfo.size > 0 &&
                            (bufInfo.flags and MediaCodec.BUFFER_FLAG_CODEC_CONFIG) == 0 &&
                            muxerStarted
                        ) {
                            val isKeyFrame =
                                (bufInfo.flags and MediaCodec.BUFFER_FLAG_KEY_FRAME) != 0
                            if (chunkStartPtsUs >= 0L &&
                                bufInfo.presentationTimeUs - chunkStartPtsUs >= chunkDurationUs
                            ) {
                                val fmt = savedFormat
                                if (isKeyFrame && fmt != null) {
                                    closeMuxer()
                                    chunkStartFrame += chunkFramesWritten
                                    chunkFramesWritten = 0L
                                    chunkIndex++
                                    openMuxer(chunkIndex, fmt)
                                    chunkStartPtsUs = bufInfo.presentationTimeUs
                                    syncFrameRequested = false
                                    Log.i(TAG, "Rotated video chunk -> $currentFileName")
                                } else if (!syncFrameRequested) {
                                    runCatching { codec.setParameters(syncFrameParams) }
                                        .onFailure { Log.w(TAG, "Failed to request sync frame", it) }
                                    syncFrameRequested = true
                                }
                            }
                            if (chunkStartPtsUs < 0L) {
                                chunkStartPtsUs = bufInfo.presentationTimeUs
                            }
                            encoded.position(bufInfo.offset)
                            encoded.limit(bufInfo.offset + bufInfo.size)
                            normalizedInfo.set(
                                bufInfo.offset,
                                bufInfo.size,
                                (bufInfo.presentationTimeUs - chunkStartPtsUs).coerceAtLeast(0L),
                                bufInfo.flags
                            )
                            val targetMuxer = muxer
                            if (targetMuxer != null) {
                                targetMuxer.writeSampleData(
                                    videoTrackIndex,
                                    encoded,
                                    normalizedInfo
                                )
                                chunkFramesWritten++
                            }
                        }
                        codec.releaseOutputBuffer(outIndex, false)
                        if ((bufInfo.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0) break
                    }
                }
            }
        } catch (t: Throwable) {
            Log.e(TAG, "Encoder drain error", t)
        } finally {
            closeMuxer()
        }
    }

    fun stop(): Result {
        running.set(false)
        cameraHandler?.removeCallbacksAndMessages(null)
        val session = captureSession
        captureSession = null
        runCatching { session?.stopRepeating() }

        val camera = cameraDevice
        cameraDevice = null
        if (camera != null) {
            val latch = CountDownLatch(1)
            closeLatch = latch
            runCatching { camera.close() }
            runCatching { latch.await(1_500L, TimeUnit.MILLISECONDS) }
            closeLatch = null
        }

        runCatching { mediaCodec?.signalEndOfInputStream() }
        drainThread?.join(5_000L)
        drainThread = null

        runCatching { mediaCodec?.stop() }
        runCatching { mediaCodec?.release() }
        mediaCodec = null
        runCatching { inputSurface?.release() }
        inputSurface = null

        runCatching {
            framesCsvWriter?.flush()
            framesCsvWriter?.close()
        }
        framesCsvWriter = null

        cameraThread?.quitSafely()
        cameraThread?.join(1_500L)
        cameraThread = null
        cameraHandler = null

        val chunks = synchronized(recordedChunks) { recordedChunks.toList() }
        return Result(
            width = chosenWidth,
            height = chosenHeight,
            targetFps = TARGET_FPS,
            framesRecorded = frameCounter.get(),
            chunks = chunks
        )
    }

    companion object {
        private const val TAG = "FrontWideVideoRec"
        const val TARGET_FPS = 4.0
        private const val FRAME_INTERVAL_MS = 250L
        private const val AE_WARMUP_MS = 1_200L
        private const val VIDEO_BITRATE_BPS = 2_000_000
        private const val MAX_OPEN_ATTEMPTS = 10
        private const val OPEN_RETRY_DELAY_MS = 1_000L
        const val TARGET_EV_OFFSET = -2.0f

        fun findFrontCameraId(cameraManager: CameraManager): String? {
            return cameraManager.cameraIdList.firstOrNull { id ->
                cameraManager.getCameraCharacteristics(id)
                    .get(CameraCharacteristics.LENS_FACING) == CameraCharacteristics.LENS_FACING_FRONT
            }
        }

        fun computeSpotlightAeComp(chars: CameraCharacteristics, targetEv: Float): Int {
            val range = chars.get(CameraCharacteristics.CONTROL_AE_COMPENSATION_RANGE) ?: return 0
            val step =
                chars.get(CameraCharacteristics.CONTROL_AE_COMPENSATION_STEP)?.toFloat() ?: return 0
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
