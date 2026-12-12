package com.bettermic.recorder

import android.annotation.SuppressLint
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.media.AudioDeviceInfo
import android.media.AudioFormat
import android.media.AudioManager
import android.media.AudioRecord
import android.media.AudioTimestamp
import android.media.MediaRecorder
import android.os.BatteryManager
import android.os.Process
import android.os.SystemClock
import android.util.Log
import java.io.BufferedWriter
import java.io.File
import java.io.FileWriter
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong

/**
 * Battery-friendly 48 kHz raw unprocessed stereo audio recorder tuned for Pixel 4.
 *
 * Key design choices:
 * - AudioSource.UNPROCESSED bypasses Android AGC, noise suppression, and voice HPF.
 * - CHANNEL_IN_STEREO exposes both Top + Bottom edge mics (14.7 cm pair) when landscape-mounted.
 * - Captures ENCODING_PCM_FLOAT and writes 24-bit PCM WAV (compatible with Android 10-13 API 29+).
 * - Uses a large ~500 ms ring buffer (no low-latency flag) so the DSP wakes CPU only ~2-4x/sec.
 * - Patches WAV header + fsync every 10 seconds for battery-death crash safety.
 */
class RawAudioRecorder(
    private val context: Context,
    private val sessionDir: File,
    private val chunkDurationMs: Long = DEFAULT_CHUNK_DURATION_MS
) {
    class Result(
        val audioSourceName: String,
        val sampleRate: Int,
        val channels: Int,
        val bitsPerSample: Int,
        val totalFrames: Long,
        val micDescriptions: List<String>,
        val gravityXyz: FloatArray?,
        val chunks: List<MediaChunkInfo> = emptyList()
    )

    private val running = AtomicBoolean(false)
    private val bytesWrittenAtomic = AtomicLong(0L)
    private var workerThread: Thread? = null

    @Volatile
    private var lastError: String? = null

    @Volatile
    private var result: Result? = null

    val bytesWritten: Long
        get() = bytesWrittenAtomic.get()

    val errorMessage: String?
        get() = lastError

    fun start() {
        if (!running.compareAndSet(false, true)) return
        lastError = null
        workerThread = Thread({ recordLoop() }, "BetterMicAudio").apply { start() }
    }

    fun stopAndJoin(): Result? {
        running.set(false)
        workerThread?.join(5_000L)
        workerThread = null
        return result
    }

    private fun recordLoop() {
        Process.setThreadPriority(Process.THREAD_PRIORITY_AUDIO)
        val tsFile = File(sessionDir, "timestamps.csv")

        val gravitySampler = GravitySampler(context).apply { start() }
        val audioManager = context.getSystemService(AudioManager::class.java)
        val micDescriptions = describeBuiltInMics(audioManager)

        val setup = openBestAudioRecord(audioManager)
        if (setup == null) {
            gravitySampler.stop()
            lastError = "Unable to open 48 kHz AudioRecord"
            running.set(false)
            return
        }

        val (audioRecord, sourceName, channels, useFloat) = setup
        val bitsPerSample = if (useFloat) 24 else 16
        val readChunkSamples = (SAMPLE_RATE / 4) * channels // 250 ms chunks -> 4 CPU wakes/sec
        val maxFramesPerChunk = (SAMPLE_RATE.toLong() * chunkDurationMs / 1_000L)
            .coerceAtLeast(SAMPLE_RATE.toLong() / 4L)

        var writer: ChunkedWavWriter? = null
        var tsWriter: BufferedWriter? = null
        try {
            writer = ChunkedWavWriter(
                sessionDir = sessionDir,
                sampleRate = SAMPLE_RATE,
                channels = channels,
                bitsPerSample = bitsPerSample,
                maxFramesPerChunk = maxFramesPerChunk
            )
            tsWriter = BufferedWriter(FileWriter(tsFile))
            tsWriter.write("frame_position,boottime_ns,wall_time_ms,battery_pct,battery_temp_c\n")
            tsWriter.flush()

            val floatBuf = if (useFloat) FloatArray(readChunkSamples) else null
            val shortBuf = if (!useFloat) ShortArray(readChunkSamples) else null
            val audioTs = AudioTimestamp()

            audioRecord.startRecording()
            runCatching {
                val active = audioRecord.activeMicrophones.joinToString("; ") { m ->
                    val map = m.channelMapping.joinToString(",") { "${it.first}:${it.second}" }
                    "id=${m.id} desc=${m.description} addr=${m.address} map=[$map]"
                }
                if (active.isNotEmpty()) Log.i(TAG, "Active microphones: $active")
            }
            var lastHeaderSyncMs = SystemClock.elapsedRealtime()
            var lastTsLogMs = 0L

            while (running.get()) {
                val readCount = if (floatBuf != null) {
                    audioRecord.read(floatBuf, 0, floatBuf.size, AudioRecord.READ_BLOCKING)
                } else if (shortBuf != null) {
                    audioRecord.read(shortBuf, 0, shortBuf.size, AudioRecord.READ_BLOCKING)
                } else {
                    0
                }

                if (readCount > 0) {
                    if (floatBuf != null) {
                        writer.writeFloats(floatBuf, readCount)
                    } else if (shortBuf != null) {
                        writer.writeShorts(shortBuf, readCount)
                    }
                    bytesWrittenAtomic.set(writer.totalBytesWritten)
                } else if (readCount < 0) {
                    Log.w(TAG, "AudioRecord.read returned $readCount")
                    if (readCount == AudioRecord.ERROR_DEAD_OBJECT) break
                }

                val nowMs = SystemClock.elapsedRealtime()
                if (nowMs - lastTsLogMs >= TIMESTAMP_LOG_INTERVAL_MS) {
                    lastTsLogMs = nowMs
                    val ok = audioRecord.getTimestamp(audioTs, AudioTimestamp.TIMEBASE_BOOTTIME)
                    val (battPct, tempC) = readBatteryStats()
                    val framePos = if (ok == AudioRecord.SUCCESS) audioTs.framePosition else writer.totalFramesWritten
                    val bootNs = if (ok == AudioRecord.SUCCESS) audioTs.nanoTime else SystemClock.elapsedRealtimeNanos()
                    tsWriter.write("$framePos,$bootNs,${System.currentTimeMillis()},$battPct,$tempC\n")
                    tsWriter.flush()
                }

                if (nowMs - lastHeaderSyncMs >= HEADER_SYNC_INTERVAL_MS) {
                    lastHeaderSyncMs = nowMs
                    writer.flushHeaderAndSync()
                }
            }

            runCatching { audioRecord.stop() }
            val totalFrames = writer.totalFramesWritten
            val chunks = writer.chunks()
            writer.close()
            writer = null
            tsWriter.flush()
            tsWriter.close()
            tsWriter = null

            val gravity = gravitySampler.stop()
            result = Result(
                audioSourceName = sourceName,
                sampleRate = SAMPLE_RATE,
                channels = channels,
                bitsPerSample = bitsPerSample,
                totalFrames = totalFrames,
                micDescriptions = micDescriptions,
                gravityXyz = gravity,
                chunks = chunks
            )
        } catch (t: Throwable) {
            Log.e(TAG, "Audio recording error", t)
            lastError = t.message ?: t.javaClass.simpleName
            runCatching { writer?.close() }
            runCatching { tsWriter?.close() }
            gravitySampler.stop()
        } finally {
            runCatching { audioRecord.release() }
        }
    }

    private data class RecordSetup(
        val record: AudioRecord,
        val sourceName: String,
        val channels: Int,
        val useFloat: Boolean
    )

    private data class CaptureCandidate(
        val source: Int,
        val sourceName: String,
        val channels: Int,
        val mask: Int,
        val isIndexMask: Boolean,
        val useFloat: Boolean
    )

    @SuppressLint("MissingPermission")
    private fun openBestAudioRecord(audioManager: AudioManager): RecordSetup? {
        val candidates = listOf(
            CaptureCandidate(MediaRecorder.AudioSource.UNPROCESSED, "UNPROCESSED", 3, 0x7, true, true),
            CaptureCandidate(MediaRecorder.AudioSource.UNPROCESSED, "UNPROCESSED", 3, 0x7, true, false),
            CaptureCandidate(MediaRecorder.AudioSource.UNPROCESSED, "UNPROCESSED", 2, AudioFormat.CHANNEL_IN_STEREO, false, true),
            CaptureCandidate(MediaRecorder.AudioSource.UNPROCESSED, "UNPROCESSED", 2, AudioFormat.CHANNEL_IN_STEREO, false, false),
            CaptureCandidate(MediaRecorder.AudioSource.UNPROCESSED, "UNPROCESSED", 1, AudioFormat.CHANNEL_IN_MONO, false, true),
            CaptureCandidate(MediaRecorder.AudioSource.VOICE_RECOGNITION, "VOICE_RECOGNITION", 2, AudioFormat.CHANNEL_IN_STEREO, false, true),
            CaptureCandidate(MediaRecorder.AudioSource.MIC, "MIC", 1, AudioFormat.CHANNEL_IN_MONO, false, false)
        )
        val builtInMic = audioManager
            .getDevices(AudioManager.GET_DEVICES_INPUTS)
            .firstOrNull { it.type == AudioDeviceInfo.TYPE_BUILTIN_MIC }

        for (cand in candidates) {
            val encoding = if (cand.useFloat) AudioFormat.ENCODING_PCM_FLOAT else AudioFormat.ENCODING_PCM_16BIT
            val bytesPerSample = if (cand.useFloat) 4 else 2
            val minBuf = if (cand.isIndexMask) {
                val stereoMinBuf = AudioRecord.getMinBufferSize(SAMPLE_RATE, AudioFormat.CHANNEL_IN_STEREO, encoding)
                if (stereoMinBuf <= 0) continue
                (stereoMinBuf * cand.channels + 1) / 2
            } else {
                AudioRecord.getMinBufferSize(SAMPLE_RATE, cand.mask, encoding)
            }
            if (minBuf <= 0) continue

            // Large ~500 ms buffer reduces CPU wake-ups and improves battery life
            val targetBuf = maxOf(minBuf * 8, (SAMPLE_RATE / 2) * cand.channels * bytesPerSample)
            val fmtBuilder = AudioFormat.Builder()
                .setSampleRate(SAMPLE_RATE)
                .setEncoding(encoding)
            if (cand.isIndexMask) {
                fmtBuilder.setChannelIndexMask(cand.mask)
            } else {
                fmtBuilder.setChannelMask(cand.mask)
            }

            val rec = runCatching {
                AudioRecord.Builder()
                    .setAudioSource(cand.source)
                    .setAudioFormat(fmtBuilder.build())
                    .setBufferSizeInBytes(targetBuf)
                    .build()
            }.getOrNull()

            if (rec != null && rec.state == AudioRecord.STATE_INITIALIZED) {
                if (!cand.isIndexMask && builtInMic != null) {
                    rec.preferredDevice = builtInMic
                }
                Log.i(TAG, "Opened AudioRecord: source=${cand.sourceName} ch=${cand.channels} float=${cand.useFloat} buf=$targetBuf")
                return RecordSetup(rec, cand.sourceName, cand.channels, cand.useFloat)
            }
            rec?.release()
        }
        return null
    }

    private fun describeBuiltInMics(audioManager: AudioManager): List<String> {
        val out = mutableListOf<String>()
        runCatching {
            for (mic in audioManager.microphones) {
                out.add("id=${mic.id} desc=${mic.description} addr=${mic.address} loc=${mic.location} dir=${mic.directionality}")
            }
        }
        return out
    }

    private fun readBatteryStats(): Pair<Int, Float> {
        val intent = context.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
        val level = intent?.getIntExtra(BatteryManager.EXTRA_LEVEL, -1) ?: -1
        val scale = intent?.getIntExtra(BatteryManager.EXTRA_SCALE, 100) ?: 100
        val tempTenths = intent?.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, 0) ?: 0
        val pct = if (level >= 0 && scale > 0) (level * 100) / scale else -1
        return Pair(pct, tempTenths / 10.0f)
    }

    /** Captures average gravity vector over the first 3 seconds so offline code knows true vertical. */
    private class GravitySampler(context: Context) : SensorEventListener {
        private val sensorManager = context.getSystemService(SensorManager::class.java)
        private val sensor = sensorManager.getDefaultSensor(Sensor.TYPE_GRAVITY)
            ?: sensorManager.getDefaultSensor(Sensor.TYPE_ACCELEROMETER)
        private val sum = FloatArray(3)
        private var count = 0
        private var registered = false

        fun start() {
            if (sensor != null) {
                registered = sensorManager.registerListener(this, sensor, SensorManager.SENSOR_DELAY_NORMAL)
            }
        }

        @Synchronized
        override fun onSensorChanged(event: SensorEvent) {
            if (count < 45) {
                sum[0] += event.values[0]
                sum[1] += event.values[1]
                sum[2] += event.values[2]
                count++
            } else if (registered) {
                sensorManager.unregisterListener(this)
                registered = false
            }
        }

        override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) = Unit

        @Synchronized
        fun stop(): FloatArray? {
            if (registered) {
                sensorManager.unregisterListener(this)
                registered = false
            }
            if (count == 0) return null
            return floatArrayOf(sum[0] / count, sum[1] / count, sum[2] / count)
        }
    }

    companion object {
        private const val TAG = "RawAudioRecorder"
        const val SAMPLE_RATE = 48_000
        const val DEFAULT_CHUNK_DURATION_MS = 30L * 60L * 1_000L
        private const val HEADER_SYNC_INTERVAL_MS = 10_000L
        private const val TIMESTAMP_LOG_INTERVAL_MS = 5_000L
    }
}
