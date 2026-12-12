package com.bettermic.recorder

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

class WavWriterTest {

    @get:Rule
    val tempFolder = TemporaryFolder()

    @Test
    fun writesValid24BitStereoWavAndFlushesMidStream() {
        val wavFile = File(tempFolder.root, "test24.wav")
        val writer = WavWriter(wavFile, sampleRate = 48_000, channels = 2, bitsPerSample = 24)

        val block = FloatArray(200) { idx ->
            if (idx % 2 == 0) 0.5f else -0.25f
        }
        writer.writeFloats(block)
        writer.flushHeaderAndSync()

        // Verify header is valid even BEFORE close() (crash-safety guarantee)
        val midInfo = FlacEncoder.readWavInfo(wavFile)
        assertEquals(48_000, midInfo.sampleRate)
        assertEquals(2, midInfo.channels)
        assertEquals(24, midInfo.bitsPerSample)
        assertEquals(200L * 3L, midInfo.dataBytes)

        // Append second block and close
        writer.writeFloats(FloatArray(200) { 0.0f })
        writer.close()

        val finalInfo = FlacEncoder.readWavInfo(wavFile)
        assertEquals(400L * 3L, finalInfo.dataBytes)
        assertEquals(44L + 400L * 3L, wavFile.length())

        // Verify signed 24-bit encoding of first stereo frame (L=+0.5, R=-0.25)
        val raw = wavFile.readBytes()
        val l =
            (raw[46].toInt() shl 16) or ((raw[45].toInt() and 0xFF) shl 8) or (raw[44].toInt() and 0xFF)
        val r =
            (raw[49].toInt() shl 16) or ((raw[48].toInt() and 0xFF) shl 8) or (raw[47].toInt() and 0xFF)
        assertTrue("Left channel near +0.5 full scale: $l", l in 4_194_300..4_194_310)
        assertTrue("Right channel near -0.25 full scale: $r", r in -2_097_156..-2_097_148)
    }

    @Test
    fun writesValid16BitFallbackWav() {
        val wavFile = File(tempFolder.root, "test16.wav")
        WavWriter(wavFile, sampleRate = 48_000, channels = 1, bitsPerSample = 16).use { w ->
            w.writeShorts(shortArrayOf(0, 12345, -23456, Short.MAX_VALUE, Short.MIN_VALUE))
        }
        val info = FlacEncoder.readWavInfo(wavFile)
        assertEquals(16, info.bitsPerSample)
        assertEquals(1, info.channels)
        assertEquals(10L, info.dataBytes)

        val raw = wavFile.readBytes()
        val bb = ByteBuffer.wrap(raw, 44, 10).order(ByteOrder.LITTLE_ENDIAN)
        assertEquals(0.toShort(), bb.short)
        assertEquals(12345.toShort(), bb.short)
        assertEquals((-23456).toShort(), bb.short)
        assertEquals(Short.MAX_VALUE, bb.short)
        assertEquals(Short.MIN_VALUE, bb.short)
    }

    @Test
    fun chunkedWavWriterRotatesWithZeroSampleGapAndValidFlac() {
        val dir = tempFolder.newFolder("chunked")
        val totalFrames = 275
        val channels = 2
        val input = FloatArray(totalFrames * channels) { idx ->
            val frame = idx / channels
            val ch = idx % channels
            val sign = if (ch == 0) 1.0f else -1.0f
            sign * ((frame + 1) / 300.0f).coerceIn(-0.95f, 0.95f)
        }

        val chunked = ChunkedWavWriter(
            sessionDir = dir,
            sampleRate = 48_000,
            channels = channels,
            bitsPerSample = 24,
            maxFramesPerChunk = 100L
        )
        // Write irregular slice sizes including writes that span chunk boundaries (70 + 70 + 70 + 65 = 275)
        val sliceFrames = intArrayOf(70, 70, 70, 65)
        var framePos = 0
        for (frames in sliceFrames) {
            val slice = input.copyOfRange(framePos * channels, (framePos + frames) * channels)
            chunked.writeFloats(slice)
            framePos += frames
        }
        chunked.flushHeaderAndSync()
        val chunks = chunked.chunks()
        chunked.close()

        assertEquals(275L, chunked.totalFramesWritten)
        assertEquals(
            listOf("audio_000.wav", "audio_001.wav", "audio_002.wav"),
            chunks.map { it.fileName })
        assertEquals(listOf(0L, 100L, 200L), chunks.map { it.startFrame })
        assertEquals(listOf(100L, 100L, 75L), chunks.map { it.frames })

        // Compare concatenated chunk PCM bytes against a continuous single-file WavWriter
        val singleWav = File(dir, "single.wav")
        WavWriter(
            singleWav,
            sampleRate = 48_000,
            channels = channels,
            bitsPerSample = 24
        ).use { single ->
            single.writeFloats(input)
        }
        val expectedPcm =
            singleWav.readBytes().copyOfRange(WavWriter.HEADER_SIZE, singleWav.length().toInt())
        val actualPcm = chunks.flatMap { info ->
            val wav = File(dir, info.fileName)
            val parsed = FlacEncoder.readWavInfo(wav)
            assertEquals(info.frames * channels * 3L, parsed.dataBytes)
            val flac = File(dir, info.fileName.removeSuffix(".wav") + ".flac")
            FlacEncoder.encodeWavToFlac(wav, flac)
            assertTrue(flac.length() > 42L)
            wav.readBytes().copyOfRange(WavWriter.HEADER_SIZE, wav.length().toInt()).toList()
        }.toByteArray()

        assertEquals(expectedPcm.size, actualPcm.size)
        assertTrue(expectedPcm.contentEquals(actualPcm))
    }
}
