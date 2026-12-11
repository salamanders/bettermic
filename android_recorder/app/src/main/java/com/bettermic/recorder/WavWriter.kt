package com.bettermic.recorder

import java.io.Closeable
import java.io.File
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.roundToInt

/**
 * Crash-safe 24-bit (or 16-bit) little-endian PCM RIFF/WAVE writer.
 *
 * Patches the RIFF and data chunk sizes and calls fd.sync() periodically (every 10 seconds
 * by default) so an aging battery dying mid-performance still leaves a valid, readable WAV file.
 */
class WavWriter(
    file: File,
    private val sampleRate: Int = 48_000,
    private val channels: Int = 2,
    private val bitsPerSample: Int = 24
) : Closeable {

    private val raf = RandomAccessFile(file, "rw")
    private val bytesPerSample: Int = bitsPerSample / 8
    private var dataBytesWritten: Long = 0L
    private var byteScratch = ByteArray(16_384)
    private var closed = false

    val totalFramesWritten: Long
        get() = dataBytesWritten / (channels * bytesPerSample)

    val totalBytesWritten: Long
        get() = HEADER_SIZE + dataBytesWritten

    init {
        require(bitsPerSample == 24 || bitsPerSample == 16) {
            "Only 16-bit and 24-bit PCM are supported"
        }
        require(channels in 1..8) { "Channels must be 1..8" }
        raf.setLength(0L)
        writeHeader(0L)
    }

    /**
     * Converts normalized float samples in [-1.0, 1.0] to signed 24-bit (or 16-bit) little-endian
     * PCM and appends them to the WAV data chunk.
     */
    fun writeFloats(samples: FloatArray, count: Int = samples.size) {
        if (closed || count <= 0) return
        val needed = count * bytesPerSample
        if (byteScratch.size < needed) {
            byteScratch = ByteArray(needed)
        }
        var outIdx = 0
        if (bitsPerSample == 24) {
            for (i in 0..<count) {
                val clamped = samples[i].coerceIn(-1.0f, 1.0f)
                val v = (clamped * 8_388_607.0f).roundToInt().coerceIn(-8_388_608, 8_388_607)
                byteScratch[outIdx++] = (v and 0xFF).toByte()
                byteScratch[outIdx++] = ((v ushr 8) and 0xFF).toByte()
                byteScratch[outIdx++] = ((v ushr 16) and 0xFF).toByte()
            }
        } else {
            for (i in 0..<count) {
                val clamped = samples[i].coerceIn(-1.0f, 1.0f)
                val v = (clamped * 32_767.0f).roundToInt().coerceIn(-32_768, 32_767)
                byteScratch[outIdx++] = (v and 0xFF).toByte()
                byteScratch[outIdx++] = ((v ushr 8) and 0xFF).toByte()
            }
        }
        raf.write(byteScratch, 0, needed)
        dataBytesWritten += needed
    }

    /** Writes raw 16-bit PCM samples directly (used when falling back to PCM_16BIT). */
    fun writeShorts(samples: ShortArray, count: Int = samples.size) {
        if (closed || count <= 0) return
        require(bitsPerSample == 16) { "writeShorts requires bitsPerSample == 16" }
        val needed = count * 2
        if (byteScratch.size < needed) {
            byteScratch = ByteArray(needed)
        }
        var outIdx = 0
        for (i in 0..<count) {
            val v = samples[i].toInt()
            byteScratch[outIdx++] = (v and 0xFF).toByte()
            byteScratch[outIdx++] = ((v ushr 8) and 0xFF).toByte()
        }
        raf.write(byteScratch, 0, needed)
        dataBytesWritten += needed
    }

    /**
     * Patches the RIFF/WAVE header on disk with current byte count and flushes OS buffers.
     * Safe to call every ~10 seconds during long unattended recordings.
     */
    fun flushHeaderAndSync() {
        if (closed) return
        val currentPos = raf.filePointer
        writeHeader(dataBytesWritten)
        raf.seek(currentPos)
        raf.fd.sync()
    }

    override fun close() {
        if (closed) return
        try {
            writeHeader(dataBytesWritten)
            raf.fd.sync()
        } finally {
            closed = true
            raf.close()
        }
    }

    private fun writeHeader(dataSize: Long) {
        val clampedData = dataSize.coerceAtMost(0xFFFF_FFD0L)
        val riffChunkSize = (36L + clampedData).toInt()
        val byteRate = sampleRate * channels * bytesPerSample
        val blockAlign = (channels * bytesPerSample).toShort()

        val header = ByteBuffer.allocate(HEADER_SIZE).order(ByteOrder.LITTLE_ENDIAN)
        header.put('R'.code.toByte())
        header.put('I'.code.toByte())
        header.put('F'.code.toByte())
        header.put('F'.code.toByte())
        header.putInt(riffChunkSize)
        header.put('W'.code.toByte())
        header.put('A'.code.toByte())
        header.put('V'.code.toByte())
        header.put('E'.code.toByte())

        // fmt subchunk
        header.put('f'.code.toByte())
        header.put('m'.code.toByte())
        header.put('t'.code.toByte())
        header.put(' '.code.toByte())
        header.putInt(16) // PCM fmt chunk size
        header.putShort(1) // AudioFormat = 1 (Linear PCM)
        header.putShort(channels.toShort())
        header.putInt(sampleRate)
        header.putInt(byteRate)
        header.putShort(blockAlign)
        header.putShort(bitsPerSample.toShort())

        // data subchunk
        header.put('d'.code.toByte())
        header.put('a'.code.toByte())
        header.put('t'.code.toByte())
        header.put('a'.code.toByte())
        header.putInt(clampedData.toInt())

        raf.seek(0L)
        raf.write(header.array())
    }

    companion object {
        const val HEADER_SIZE = 44
    }
}
