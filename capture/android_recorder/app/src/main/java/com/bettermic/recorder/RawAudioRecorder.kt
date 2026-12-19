package com.bettermic.recorder

import android.annotation.SuppressLint
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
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
import java.io.File
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong
import kotlin.concurrent.thread

/**
 * Battery-friendly 48 kHz raw unprocessed multi-channel audio recorder tuned for Pixel 4.
 *
 * Key design choices:
 * - AudioSource.UNPROCESSED bypasses Android AGC, noise suppression, and voice HPF.
 * - Prefers 3-channel (top, back, bottom) index mask, falling back to stereo or mono.
 * - Captures ENCODING_PCM_FLOAT and writes 24-bit PCM WAV.
 * - Uses a large ~500 ms ring buffer (no low-latency flag) so the DSP wakes CPU only ~2-4x/sec.
 * - Patches WAV header + fsync every 10 seconds for battery-death crash safety.
 */
class RawAudioRecorder(
    private val context: Context,
    private val sessionDir: File,
    private val chunkDurationMs: Long = DEFAULT_CHUNK_DURATION_MS
) {
    data class Result(
        val audioSourceName: String,
        val sampleRate: Int,
        val channels: Int,
        val bitsPerSample: Int,
        val totalFrames: Long,
        val micDescriptions: List<String>,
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
        workerThread = thread(name = "BetterMicAudio") { recordLoop() }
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

        val audioManager = context.getSystemService(AudioManager::class.java)
        val micDescriptions = describeBuiltInMics(audioManager)

        val setup = openBestAudioRecord(audioManager)
        if (setup == null) {
            lastError = "Unable to open 48 kHz AudioRecord"
            running.set(false)
            return
        }

        val (audioRecord, sourceName, channels, useFloat) = setup
        val bitsPerSample = if (useFloat) 24 else 16
        val readChunkSamples = (SAMPLE_RATE / 4) * channels // 250 ms chunks -> 4 CPU wakes/sec
        val maxFramesPerChunk = (SAMPLE_RATE.toLong() * chunkDurationMs / 1_000L)
            .coerceAtLeast(SAMPLE_RATE.toLong() / 4L)

        try {
            ChunkedWavWriter(
                sessionDir = sessionDir,
                sampleRate = SAMPLE_RATE,
                channels = channels,
                bitsPerSample = bitsPerSample,
                maxFramesPerChunk = maxFramesPerChunk
            ).use { writer ->
                tsFile.bufferedWriter().use { tsWriter ->
                    tsWriter.write("frame_position,boottime_ns,wall_time_ms,battery_pct,battery_temp_c\n")
                    tsWriter.flush()

                    val readAndWrite: () -> Int = if (useFloat) {
                        val floatBuf = FloatArray(readChunkSamples)
                        ({
                            val n = audioRecord.read(
                                floatBuf,
                                0,
                                floatBuf.size,
                                AudioRecord.READ_BLOCKING
                            )
                            if (n > 0) writer.writeFloats(floatBuf, n)
                            n
                        })
                    } else {
                        val shortBuf = ShortArray(readChunkSamples)
                        ({
                            val n = audioRecord.read(
                                shortBuf,
                                0,
                                shortBuf.size,
                                AudioRecord.READ_BLOCKING
                            )
                            if (n > 0) writer.writeShorts(shortBuf, n)
                            n
                        })
                    }
                    val audioTs = AudioTimestamp()

                    audioRecord.startRecording()
                    runCatching {
                        val active = audioRecord.activeMicrophones.joinToString("; ") { m ->
                            val map = m.channelMapping.joinToString(",") { "${it.first}:${it.second}" }
                            "id=${m.id} desc=${m.description} addr=${m.address} map=[$map]"
                        }
                        if (active.isNotEmpty()) Log.i(TAG, "Active microphones: $active")
                    }.onFailure { Log.w(TAG, "Failed to query active microphones", it) }

                    var lastHeaderSyncMs = SystemClock.elapsedRealtime()
                    var lastTsLogMs = 0L

                    while (running.get()) {
                        val readCount = readAndWrite()
                        if (readCount > 0) {
                            bytesWrittenAtomic.set(writer.totalBytesWritten)
                        } else if (readCount < 0) {
                            Log.w(TAG, "AudioRecord.read returned $readCount")
                            if (readCount == AudioRecord.ERROR_DEAD_OBJECT) break
                        }

                        val nowMs = SystemClock.elapsedRealtime()
                        if (nowMs - lastTsLogMs >= TIMESTAMP_LOG_INTERVAL_MS) {
                            lastTsLogMs = nowMs
                            val ok =
                                audioRecord.getTimestamp(audioTs, AudioTimestamp.TIMEBASE_BOOTTIME)
                            val (battPct, tempC) = readBatteryStats()
                            val framePos =
                                if (ok == AudioRecord.SUCCESS) audioTs.framePosition else writer.totalFramesWritten
                            val bootNs =
                                if (ok == AudioRecord.SUCCESS) audioTs.nanoTime else SystemClock.elapsedRealtimeNanos()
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
                    tsWriter.flush()

                    result = Result(
                        audioSourceName = sourceName,
                        sampleRate = SAMPLE_RATE,
                        channels = channels,
                        bitsPerSample = bitsPerSample,
                        totalFrames = totalFrames,
                        micDescriptions = micDescriptions,
                        chunks = chunks
                    )
                }
            }
        } catch (t: Throwable) {
            Log.e(TAG, "Audio recording error", t)
            lastError = t.message ?: t.javaClass.simpleName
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
            CaptureCandidate(
                source = MediaRecorder.AudioSource.UNPROCESSED,
                sourceName = "UNPROCESSED",
                channels = 3,
                mask = 0x7,
                isIndexMask = true,
                useFloat = true
            ),
            CaptureCandidate(
                source = MediaRecorder.AudioSource.UNPROCESSED,
                sourceName = "UNPROCESSED",
                channels = 3,
                mask = 0x7,
                isIndexMask = true,
                useFloat = false
            ),
            CaptureCandidate(
                source = MediaRecorder.AudioSource.UNPROCESSED,
                sourceName = "UNPROCESSED",
                channels = 2,
                mask = AudioFormat.CHANNEL_IN_STEREO,
                isIndexMask = false,
                useFloat = true
            ),
            CaptureCandidate(
                source = MediaRecorder.AudioSource.UNPROCESSED,
                sourceName = "UNPROCESSED",
                channels = 2,
                mask = AudioFormat.CHANNEL_IN_STEREO,
                isIndexMask = false,
                useFloat = false
            ),
            CaptureCandidate(
                source = MediaRecorder.AudioSource.UNPROCESSED,
                sourceName = "UNPROCESSED",
                channels = 1,
                mask = AudioFormat.CHANNEL_IN_MONO,
                isIndexMask = false,
                useFloat = true
            ),
            CaptureCandidate(
                source = MediaRecorder.AudioSource.VOICE_RECOGNITION,
                sourceName = "VOICE_RECOGNITION",
                channels = 2,
                mask = AudioFormat.CHANNEL_IN_STEREO,
                isIndexMask = false,
                useFloat = true
            ),
            CaptureCandidate(
                source = MediaRecorder.AudioSource.MIC,
                sourceName = "MIC",
                channels = 1,
                mask = AudioFormat.CHANNEL_IN_MONO,
                isIndexMask = false,
                useFloat = false
            )
        )
        val builtInMic = audioManager
            .getDevices(AudioManager.GET_DEVICES_INPUTS)
            .firstOrNull { it.type == AudioDeviceInfo.TYPE_BUILTIN_MIC }

        for (cand in candidates) {
            val encoding =
                if (cand.useFloat) AudioFormat.ENCODING_PCM_FLOAT else AudioFormat.ENCODING_PCM_16BIT
            val bytesPerSample = if (cand.useFloat) 4 else 2
            val minBuf = if (cand.isIndexMask) {
                val stereoMinBuf = AudioRecord.getMinBufferSize(
                    SAMPLE_RATE,
                    AudioFormat.CHANNEL_IN_STEREO,
                    encoding
                )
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
                Log.i(
                    TAG,
                    "Opened AudioRecord: source=${cand.sourceName} ch=${cand.channels} float=${cand.useFloat} buf=$targetBuf"
                )
                return RecordSetup(rec, cand.sourceName, cand.channels, cand.useFloat)
            }
            rec?.release()
        }
        return null
    }

    private fun describeBuiltInMics(audioManager: AudioManager): List<String> =
        runCatching {
            audioManager.microphones.map { mic ->
                "id=${mic.id} desc=${mic.description} addr=${mic.address} loc=${mic.location} dir=${mic.directionality}"
            }
        }.onFailure {
            Log.w(TAG, "Failed to enumerate built-in microphones", it)
        }.getOrDefault(emptyList())

    private fun readBatteryStats(): Pair<Int, Float> {
        val intent = context.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
        val level = intent?.getIntExtra(BatteryManager.EXTRA_LEVEL, -1) ?: -1
        val scale = intent?.getIntExtra(BatteryManager.EXTRA_SCALE, 100) ?: 100
        val tempTenths = intent?.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, 0) ?: 0
        val pct = if (level >= 0 && scale > 0) (level * 100) / scale else -1
        return Pair(pct, tempTenths / 10.0f)
    }

    companion object {
        private const val TAG = "RawAudioRecorder"
        const val SAMPLE_RATE = 48_000
        private const val HEADER_SYNC_INTERVAL_MS = 10_000L
        private const val TIMESTAMP_LOG_INTERVAL_MS = 5_000L
    }
}
