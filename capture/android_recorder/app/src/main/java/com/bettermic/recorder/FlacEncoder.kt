package com.bettermic.recorder

import java.io.BufferedInputStream
import java.io.File
import java.io.FileInputStream
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.security.MessageDigest
import kotlin.math.abs

/**
 * Pure-Kotlin RFC 9639 lossless FLAC encoder for 16-bit and 24-bit 1..8 channel PCM WAV files.
 *
 * Uses fixed linear prediction (orders 0..4) + RICE2 (5-bit Rice parameter) with automatic
 * VERBATIM fallback for extreme impulse blocks, plus compliant MD5, CRC-8, and CRC-16 checksums.
 * Avoiding Android MediaCodec's FLAC encoder keeps compression deterministic across builds
 * without native NDK bloat.
 */
object FlacEncoder {

    private const val BLOCK_SIZE = 4096
    private val FLAC_MAGIC = "fLaC".toByteArray(Charsets.US_ASCII)

    private val CRC8_TABLE = IntArray(256) { i ->
        var crc = i
        repeat(8) {
            crc = if ((crc and 0x80) != 0) ((crc shl 1) xor 0x07) and 0xFF else (crc shl 1) and 0xFF
        }
        crc
    }

    private val CRC16_TABLE = IntArray(256) { i ->
        var crc = i shl 8
        repeat(8) {
            crc =
                if ((crc and 0x8000) != 0) ((crc shl 1) xor 0x8005) and 0xFFFF else (crc shl 1) and 0xFFFF
        }
        crc
    }

    data class WavInfo(
        val sampleRate: Int,
        val channels: Int,
        val bitsPerSample: Int,
        val dataOffset: Long,
        val dataBytes: Long
    )

    fun readWavInfo(wavFile: File): WavInfo {
        RandomAccessFile(wavFile, "r").use { raf ->
            val riff = ByteArray(12)
            raf.readFully(riff)
            require(
                String(riff, 0, 4, Charsets.US_ASCII) == "RIFF" &&
                        String(riff, 8, 4, Charsets.US_ASCII) == "WAVE"
            ) {
                "Not a RIFF/WAVE file: ${wavFile.name}"
            }
            var sampleRate = 0
            var channels = 0
            var bitsPerSample = 0
            var dataOffset = -1L
            var dataBytes = 0L

            val chunkHdr = ByteArray(8)
            while (raf.filePointer + 8 <= raf.length()) {
                raf.readFully(chunkHdr)
                val id = String(chunkHdr, 0, 4, Charsets.US_ASCII)
                val size = ByteBuffer.wrap(chunkHdr, 4, 4)
                    .order(ByteOrder.LITTLE_ENDIAN).int.toLong() and 0xFFFF_FFFFL
                val payloadPos = raf.filePointer
                when (id) {
                    "fmt " -> {
                        val fmt = ByteArray(16)
                        raf.readFully(fmt, 0, 16)
                        val bb = ByteBuffer.wrap(fmt).order(ByteOrder.LITTLE_ENDIAN)
                        val audioFormat = bb.short.toInt() and 0xFFFF
                        require(audioFormat == 1 || audioFormat == 0xFFFE) {
                            "Only Linear PCM WAV (format 1 or 0xFFFE) supported, got $audioFormat"
                        }
                        channels = bb.short.toInt() and 0xFFFF
                        sampleRate = bb.int
                        bb.position(bb.position() + 6) // skip byteRate (4) + blockAlign (2)
                        bitsPerSample = bb.short.toInt() and 0xFFFF
                    }

                    "data" -> {
                        dataOffset = payloadPos
                        dataBytes = minOf(size, raf.length() - payloadPos)
                        break
                    }
                }
                raf.seek(payloadPos + size + (size and 1L))
            }
            require(sampleRate > 0 && channels in 1..8 && (bitsPerSample == 16 || bitsPerSample == 24)) {
                "Unsupported WAV parameters: rate=$sampleRate ch=$channels bps=$bitsPerSample"
            }
            require(dataOffset >= 0L) { "Missing data chunk in ${wavFile.name}" }
            return WavInfo(sampleRate, channels, bitsPerSample, dataOffset, dataBytes)
        }
    }

    /**
     * Losslessly encodes a 16-bit or 24-bit 1..8 channel PCM WAV file into a standard .flac file.
     * Optional progressCallback receives values in [0f, 1f].
     */
    fun encodeWavToFlac(
        wavFile: File,
        flacFile: File,
        progressCallback: ((Float) -> Unit)? = null
    ) {
        val info = readWavInfo(wavFile)
        val bytesPerSample = info.bitsPerSample / 8
        val frameStride = info.channels * bytesPerSample
        val totalSamples = info.dataBytes / frameStride
        require(totalSamples > 0L) { "WAV file contains zero audio frames" }

        val md5 = MessageDigest.getInstance("MD5")
        var minFrameSize = Int.MAX_VALUE
        var maxFrameSize = 0
        var minBlockSize = Int.MAX_VALUE
        var maxBlockSize = 0

        RandomAccessFile(flacFile, "rw").use { out ->
            out.setLength(0L)
            // Write fLaC magic + placeholder 34-byte STREAMINFO metadata block (last=1, type=0)
            out.write(FLAC_MAGIC)
            out.write(ByteArray(4 + 34))

            BufferedInputStream(FileInputStream(wavFile), 65_536).use { input ->
                input.skipNBytes(info.dataOffset)

                val rawBuf = ByteArray(BLOCK_SIZE * frameStride)
                val chSamples = Array(info.channels) { IntArray(BLOCK_SIZE) }
                val scratch = FrameScratch(BLOCK_SIZE, info.channels)
                var framesRemaining = totalSamples
                var frameIndex = 0L

                while (framesRemaining > 0L) {
                    if (Thread.currentThread().isInterrupted) {
                        throw InterruptedException("FLAC encoding interrupted")
                    }
                    val n = minOf(BLOCK_SIZE.toLong(), framesRemaining).toInt()
                    val bytesToRead = n * frameStride
                    val readTotal = input.readNBytes(rawBuf, 0, bytesToRead)
                    val actualFrames = readTotal / frameStride
                    if (actualFrames <= 0) break

                    md5.update(rawBuf, 0, actualFrames * frameStride)
                    unpackPcm(rawBuf, actualFrames, info.channels, info.bitsPerSample, chSamples)

                    encodeFrame(
                        scratch = scratch,
                        samples = chSamples,
                        blockSize = actualFrames,
                        sampleRate = info.sampleRate,
                        channels = info.channels,
                        bitsPerSample = info.bitsPerSample,
                        frameNumber = frameIndex
                    )
                    scratch.bw.writeTo(out)

                    val frameSize = scratch.bw.size
                    if (frameSize < minFrameSize) minFrameSize = frameSize
                    if (frameSize > maxFrameSize) maxFrameSize = frameSize
                    if (actualFrames < minBlockSize) minBlockSize = actualFrames
                    if (actualFrames > maxBlockSize) maxBlockSize = actualFrames

                    framesRemaining -= actualFrames
                    frameIndex++
                    progressCallback?.invoke(
                        ((totalSamples - framesRemaining).toFloat() / totalSamples.toFloat()).coerceIn(
                            0f,
                            1f
                        )
                    )
                }
            }

            // Patch final STREAMINFO block at offset 4
            val streamInfo = buildStreamInfo(
                minBlockSize = minBlockSize.coerceAtMost(0xFFFF),
                maxBlockSize = maxBlockSize.coerceAtMost(0xFFFF),
                minFrameSize = if (minFrameSize == Int.MAX_VALUE) 0 else minFrameSize,
                maxFrameSize = maxFrameSize,
                sampleRate = info.sampleRate,
                channels = info.channels,
                bitsPerSample = info.bitsPerSample,
                totalSamples = totalSamples,
                md5Digest = md5.digest()
            )
            out.seek(4L)
            out.write(streamInfo)
            out.fd.sync()
        }
        progressCallback?.invoke(1f)
    }

    private fun unpackPcm(
        raw: ByteArray,
        frames: Int,
        channels: Int,
        bitsPerSample: Int,
        outChannels: Array<IntArray>
    ) {
        var idx = 0
        if (bitsPerSample == 24) {
            for (i in 0..<frames) {
                for (c in 0..<channels) {
                    val b0 = raw[idx++].toInt() and 0xFF
                    val b1 = raw[idx++].toInt() and 0xFF
                    val b2 = raw[idx++].toInt() // signed high byte
                    outChannels[c][i] = (b2 shl 16) or (b1 shl 8) or b0
                }
            }
        } else {
            for (i in 0..<frames) {
                for (c in 0..<channels) {
                    val b0 = raw[idx++].toInt() and 0xFF
                    val b1 = raw[idx++].toInt() // signed high byte
                    outChannels[c][i] = (b1 shl 8) or b0
                }
            }
        }
    }

    private fun buildStreamInfo(
        minBlockSize: Int,
        maxBlockSize: Int,
        minFrameSize: Int,
        maxFrameSize: Int,
        sampleRate: Int,
        channels: Int,
        bitsPerSample: Int,
        totalSamples: Long,
        md5Digest: ByteArray
    ): ByteArray {
        val bw = BitWriter(40)
        // Metadata block header: isLast=1 (1 bit), type=0 STREAMINFO (7 bits), length=34 (24 bits)
        bw.writeBits(1, 1)
        bw.writeBits(0, 7)
        bw.writeBits(34, 24)

        // STREAMINFO payload (34 bytes)
        bw.writeBits(minBlockSize, 16)
        bw.writeBits(maxBlockSize, 16)
        bw.writeBits(minFrameSize and 0xFFFFFF, 24)
        bw.writeBits(maxFrameSize and 0xFFFFFF, 24)
        bw.writeBits(sampleRate and 0xFFFFF, 20)
        bw.writeBits((channels - 1) and 0x7, 3)
        bw.writeBits((bitsPerSample - 1) and 0x1F, 5)
        bw.writeBits(((totalSamples ushr 32) and 0xF).toInt(), 4)
        bw.writeBits((totalSamples and 0xFFFF_FFFFL).toInt(), 32)
        for (b in md5Digest) {
            bw.writeByte(b.toInt() and 0xFF)
        }
        return bw.toByteArray()
    }

    private fun encodeFrame(
        scratch: FrameScratch,
        samples: Array<IntArray>,
        blockSize: Int,
        sampleRate: Int,
        channels: Int,
        bitsPerSample: Int,
        frameNumber: Long
    ) {
        val bw = scratch.bw
        bw.reset()

        // Sync code (14 bits: 0x3FFE) + reserved (1 bit: 0) + blocking strategy (1 bit: 0 = fixed)
        bw.writeBits(0x3FFE, 14)
        bw.writeBits(0, 1)
        bw.writeBits(0, 1)

        // Block size code (4 bits)
        val blockSizeCode = when (blockSize) {
            4096 -> 0x0C
            2048 -> 0x0B
            1024 -> 0x0A
            512 -> 0x09
            256 -> 0x08
            192 -> 0x01
            else -> if (blockSize <= 256) 0x06 else 0x07
        }
        bw.writeBits(blockSizeCode, 4)

        // Sample rate code (4 bits)
        val sampleRateCode = when (sampleRate) {
            48_000 -> 0x0A
            44_100 -> 0x09
            32_000 -> 0x07
            24_000 -> 0x06
            22_050 -> 0x05
            16_000 -> 0x04
            8_000 -> 0x03
            else -> 0x00 // get from STREAMINFO
        }
        bw.writeBits(sampleRateCode, 4)

        // Channel assignment (4 bits): 0..7 = 1..8 independent channels (RFC 9639 Table 16)
        bw.writeBits(channels - 1, 4)

        // Sample size code (3 bits): 4 = 16-bit, 6 = 24-bit
        val bpsCode = when (bitsPerSample) {
            16 -> 0x04
            24 -> 0x06
            else -> 0x00
        }
        bw.writeBits(bpsCode, 3)
        bw.writeBits(0, 1) // reserved

        // UTF-8 coded frame number
        writeUtf8Long(bw, frameNumber)

        // Uncommon block size payload if code 6 or 7
        if (blockSizeCode == 0x06) {
            bw.writeBits(blockSize - 1, 8)
        } else if (blockSizeCode == 0x07) {
            bw.writeBits(blockSize - 1, 16)
        }

        // Frame header CRC-8
        bw.writeByte(bw.crc8())

        // Encode each channel subframe
        for (c in 0..<channels) {
            encodeSubframe(scratch, samples[c], blockSize, bitsPerSample)
        }

        // Pad to byte boundary and append CRC-16
        bw.alignToByte()
        val crc = bw.crc16()
        bw.writeByte((crc ushr 8) and 0xFF)
        bw.writeByte(crc and 0xFF)
    }

    private fun encodeSubframe(
        scratch: FrameScratch,
        data: IntArray,
        n: Int,
        bps: Int
    ) {
        val bw = scratch.bw
        // Check CONSTANT subframe (silence or flat DC)
        var isConstant = true
        val first = data[0]
        for (i in 1..<n) {
            if (data[i] != first) {
                isConstant = false
                break
            }
        }
        if (isConstant) {
            bw.writeBits(0, 1) // zero pad
            bw.writeBits(0x00, 6) // SUBFRAME_CONSTANT
            bw.writeBits(0, 1) // no wasted bits
            bw.writeSignedBits(first, bps)
            return
        }

        // Pick best fixed predictor order (0..4) minimizing sum of absolute residuals
        val maxOrder = minOf(4, n - 1)
        var bestOrder = 0
        var bestCost = Long.MAX_VALUE

        for (order in 0..maxOrder) {
            val residuals = scratch.residuals
            var cost = 0L
            when (order) {
                0 -> for (i in 0..<n) {
                    val r = data[i]
                    residuals[i] = r
                    cost += abs(r.toLong())
                }

                1 -> for (i in 1..<n) {
                    val r = data[i] - data[i - 1]
                    residuals[i] = r
                    cost += abs(r.toLong())
                }

                2 -> for (i in 2..<n) {
                    val r = data[i] - 2 * data[i - 1] + data[i - 2]
                    residuals[i] = r
                    cost += abs(r.toLong())
                }

                3 -> for (i in 3..<n) {
                    val r = data[i] - 3 * data[i - 1] + 3 * data[i - 2] - data[i - 3]
                    residuals[i] = r
                    cost += abs(r.toLong())
                }

                4 -> for (i in 4..<n) {
                    val r = data[i] - 4 * data[i - 1] + 6 * data[i - 2] - 4 * data[i - 3] + data[i - 4]
                    residuals[i] = r
                    cost += abs(r.toLong())
                }
            }
            if (cost < bestCost) {
                bestCost = cost
                bestOrder = order
                scratch.residuals = scratch.bestResiduals
                scratch.bestResiduals = residuals
            }
        }

        val bestResiduals = scratch.bestResiduals
        val folded = scratch.folded

        // Compute optimal RICE2 parameter k (0..30) for partition order 0
        val residualCount = n - bestOrder
        var sumFolded = 0L
        var maxFolded = 0
        for (i in bestOrder..<n) {
            val f = foldSigned(bestResiduals[i])
            folded[i] = f
            sumFolded += f.toLong()
            if (f > maxFolded) maxFolded = f
        }

        var k = 0
        val avg = if (residualCount > 0) sumFolded / residualCount else 0L
        while (k < 29 && (1L shl k) < avg) {
            k++
        }
        // Prevent gigantic unary codes on sudden loud impulses
        while (k < 29 && (maxFolded ushr k) > 512) {
            k++
        }

        // Estimate the bit cost of FIXED vs VERBATIM subframe
        var fixedBits = 8L + bestOrder.toLong() * bps + 2 + 4 + 5
        var overflow = false
        for (i in bestOrder..<n) {
            val q = folded[i] ushr k
            if (q > 4096) {
                overflow = true
                break
            }
            fixedBits += q.toLong() + 1L + k
        }
        val verbatimBits = 8L + n.toLong() * bps

        if (overflow || fixedBits >= verbatimBits) {
            // SUBFRAME_VERBATIM (type = 1)
            bw.writeBits(0, 1)
            bw.writeBits(0x01, 6)
            bw.writeBits(0, 1) // no wasted bits
            for (i in 0..<n) {
                bw.writeSignedBits(data[i], bps)
            }
            return
        }

        // SUBFRAME_FIXED (type = 0b001000 | order)
        bw.writeBits(0, 1)
        bw.writeBits(0x08 or bestOrder, 6)
        bw.writeBits(0, 1) // no wasted bits

        // Warm-up samples
        for (i in 0..<bestOrder) {
            bw.writeSignedBits(data[i], bps)
        }

        // Residual coding method = 0b01 (RICE2, 5-bit parameter), partition order = 0 (4 bits)
        bw.writeBits(0x01, 2)
        bw.writeBits(0, 4)
        bw.writeBits(k, 5)

        val mask = (1 shl k) - 1
        for (i in bestOrder..<n) {
            val f = folded[i]
            val q = f ushr k
            val r = f and mask
            bw.writeUnary(q)
            if (k > 0) {
                bw.writeBits(r, k)
            }
        }
    }

    // For 24-bit PCM, max order-4 residual is 16 * 2^23 = 2^27; folded max is 2^28 < Int.MAX_VALUE.
    private fun foldSigned(v: Int): Int = if (v >= 0) v shl 1 else (-v shl 1) - 1

    private fun writeUtf8Long(bw: BitWriter, value: Long) {
        when {
            value < 0x80L -> bw.writeByte(value.toInt())
            value < 0x800L -> {
                bw.writeByte(0xC0 or ((value ushr 6).toInt() and 0x1F))
                bw.writeByte(0x80 or (value.toInt() and 0x3F))
            }

            value < 0x10000L -> {
                bw.writeByte(0xE0 or ((value ushr 12).toInt() and 0x0F))
                bw.writeByte(0x80 or ((value ushr 6).toInt() and 0x3F))
                bw.writeByte(0x80 or (value.toInt() and 0x3F))
            }

            value < 0x200000L -> {
                bw.writeByte(0xF0 or ((value ushr 18).toInt() and 0x07))
                bw.writeByte(0x80 or ((value ushr 12).toInt() and 0x3F))
                bw.writeByte(0x80 or ((value ushr 6).toInt() and 0x3F))
                bw.writeByte(0x80 or (value.toInt() and 0x3F))
            }

            else -> {
                bw.writeByte(0xF8 or ((value ushr 24).toInt() and 0x03))
                bw.writeByte(0x80 or ((value ushr 18).toInt() and 0x3F))
                bw.writeByte(0x80 or ((value ushr 12).toInt() and 0x3F))
                bw.writeByte(0x80 or ((value ushr 6).toInt() and 0x3F))
                bw.writeByte(0x80 or (value.toInt() and 0x3F))
            }
        }
    }

    private fun crc8(bytes: ByteArray, length: Int): Int {
        var crc = 0
        for (i in 0..<length) {
            crc = CRC8_TABLE[(crc xor (bytes[i].toInt() and 0xFF)) and 0xFF]
        }
        return crc
    }

    private fun crc16(bytes: ByteArray, length: Int): Int {
        var crc = 0
        for (i in 0..<length) {
            val idx = ((crc ushr 8) xor (bytes[i].toInt() and 0xFF)) and 0xFF
            crc = ((crc shl 8) xor CRC16_TABLE[idx]) and 0xFFFF
        }
        return crc
    }

    private class FrameScratch(blockSize: Int, channels: Int) {
        val bw = BitWriter(blockSize * channels * 4 + 64)
        var residuals = IntArray(blockSize)
        var bestResiduals = IntArray(blockSize)
        val folded = IntArray(blockSize)
    }

    private class BitWriter(initialCapacity: Int) {
        private var buf = ByteArray(initialCapacity)
        var size = 0
            private set
        private var bitBuf = 0L
        private var bitCount = 0

        fun reset() {
            size = 0
            bitBuf = 0L
            bitCount = 0
        }

        fun writeBits(value: Int, count: Int) {
            if (count <= 0) return
            val mask = if (count == 32) 0xFFFF_FFFFL else (1L shl count) - 1L
            bitBuf = (bitBuf shl count) or (value.toLong() and mask)
            bitCount += count
            flushFullBytes()
        }

        fun writeSignedBits(value: Int, count: Int) {
            writeBits(value, count)
        }

        fun writeByte(b: Int) {
            if (bitCount == 0) {
                appendByte(b and 0xFF)
            } else {
                writeBits(b and 0xFF, 8)
            }
        }

        fun writeUnary(zeros: Int) {
            var rem = zeros
            while (rem >= 24) {
                writeBits(0, 24)
                rem -= 24
            }
            if (rem > 0) {
                writeBits(0, rem)
            }
            writeBits(1, 1)
        }

        fun alignToByte() {
            val rem = bitCount and 7
            if (rem != 0) {
                writeBits(0, 8 - rem)
            }
        }

        fun crc8(): Int = crc8(buf, size)

        fun crc16(): Int = crc16(buf, size)

        fun writeTo(out: RandomAccessFile) {
            out.write(buf, 0, size)
        }

        fun toByteArray(): ByteArray = buf.copyOf(size)

        private fun appendByte(b: Int) {
            if (size == buf.size) {
                buf = buf.copyOf(buf.size * 2)
            }
            buf[size++] = b.toByte()
        }

        private fun flushFullBytes() {
            while (bitCount >= 8) {
                bitCount -= 8
                appendByte(((bitBuf ushr bitCount) and 0xFFL).toInt())
            }
            bitBuf = if (bitCount == 0) 0L else bitBuf and ((1L shl bitCount) - 1L)
        }
    }
}
