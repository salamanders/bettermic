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
            when {
                idx % 2 == 0 -> 0.5f
                else -> -0.25f
            }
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
        val l = ((raw[46].toInt()) shl 16) or ((raw[45].toInt() and 0xFF) shl 8) or (raw[44].toInt() and 0xFF)
        val r = ((raw[49].toInt()) shl 16) or ((raw[48].toInt() and 0xFF) shl 8) or (raw[47].toInt() and 0xFF)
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
}
