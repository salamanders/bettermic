package com.bettermic.recorder

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File
import java.util.Random
import kotlin.math.PI
import kotlin.math.sin

class FlacEncoderTest {

    @get:Rule
    val tempFolder = TemporaryFolder()

    @Test
    fun encodes24BitStereoSignalsLosslesslyAndPassesFlacCliVerification() {
        val wavFile = File(tempFolder.root, "mixed_24bit_stereo.wav")
        val flacFile = File(tempFolder.root, "mixed_24bit_stereo.flac")

        val frames = 4096 * 3 + 777 // tests full blocks + uncommon trailing block size
        val rng = Random(42L)
        val samples = FloatArray(frames * 2)
        for (i in 0..<frames) {
            val l = when {
                i < 4096 -> 0.0f // pure silence -> CONSTANT subframe
                i < 8192 -> (0.4 * sin(2.0 * PI * 440.0 * i / 48_000.0)).toFloat() // smooth tone -> FIXED subframe
                i == 9000 -> 1.0f // sudden full-scale clap impulse
                else -> (rng.nextFloat() * 2.0f - 1.0f) * 0.8f // broadband noise -> VERBATIM / high-k
            }
            val r = if (i < 4096) {
                0.125f // constant non-zero DC
            } else {
                (0.25 * sin(2.0 * PI * 1000.0 * i / 48_000.0) + (rng.nextFloat() - 0.5f) * 0.02f).toFloat()
            }
            samples[i * 2] = l
            samples[i * 2 + 1] = r
        }

        WavWriter(wavFile, sampleRate = 48_000, channels = 2, bitsPerSample = 24).use { w ->
            w.writeFloats(samples)
        }

        FlacEncoder.encodeWavToFlac(wavFile, flacFile)
        assertTrue(
            "FLAC output should be smaller than raw WAV",
            flacFile.length() < wavFile.length()
        )

        // If system `flac` binary is present, verify strict RFC compliance + bit-exact round-trip
        val flacBin = findFlacBinary()
        if (flacBin != null) {
            val testProc = ProcessBuilder(flacBin.absolutePath, "-t", flacFile.absolutePath)
                .redirectErrorStream(true)
                .start()
            val testOut = testProc.inputStream.bufferedReader().readText()
            assertEquals("flac -t failed:\n$testOut", 0, testProc.waitFor())

            val decodedWav = File(tempFolder.root, "decoded.wav")
            val decProc = ProcessBuilder(
                flacBin.absolutePath,
                "-d",
                "-f",
                "-o",
                decodedWav.absolutePath,
                flacFile.absolutePath
            ).redirectErrorStream(true).start()
            val decOut = decProc.inputStream.bufferedReader().readText()
            assertEquals("flac -d failed:\n$decOut", 0, decProc.waitFor())

            val origInfo = FlacEncoder.readWavInfo(wavFile)
            val decInfo = FlacEncoder.readWavInfo(decodedWav)
            assertEquals(origInfo.dataBytes, decInfo.dataBytes)

            val origPcm = wavFile.readBytes().copyOfRange(
                origInfo.dataOffset.toInt(),
                (origInfo.dataOffset + origInfo.dataBytes).toInt()
            )
            val decPcm = decodedWav.readBytes().copyOfRange(
                decInfo.dataOffset.toInt(),
                (decInfo.dataOffset + decInfo.dataBytes).toInt()
            )
            assertArrayEquals(
                "Decoded 24-bit PCM must match original byte-for-byte",
                origPcm,
                decPcm
            )
        }
    }

    @Test
    fun encodes24BitThreeChannelSignalsLosslessly() {
        val wavFile = File(tempFolder.root, "mixed_24bit_3ch.wav")
        val flacFile = File(tempFolder.root, "mixed_24bit_3ch.flac")

        val frames = 4096 * 2 + 321
        val rng = Random(99L)
        val samples = FloatArray(frames * 3)
        for (i in 0..<frames) {
            samples[i * 3] = if (i < 4096) 0.0f else 0.125f
            samples[i * 3 + 1] = (0.4 * sin(2.0 * PI * 440.0 * i / 48_000.0)).toFloat()
            samples[i * 3 + 2] =
                (0.25 * sin(2.0 * PI * 1000.0 * i / 48_000.0) + (rng.nextFloat() - 0.5f) * 0.02f).toFloat()
        }

        WavWriter(wavFile, sampleRate = 48_000, channels = 3, bitsPerSample = 24).use { w ->
            w.writeFloats(samples)
        }

        FlacEncoder.encodeWavToFlac(wavFile, flacFile)
        assertTrue("3-ch FLAC should be smaller than WAV", flacFile.length() < wavFile.length())

        val flacBytes = flacFile.readBytes()
        assertEquals("fLaC", String(flacBytes, 0, 4, Charsets.US_ASCII))
        // STREAMINFO bytes 8..41
        val b10 = flacBytes[18].toInt() and 0xFF
        val b11 = flacBytes[19].toInt() and 0xFF
        val b12 = flacBytes[20].toInt() and 0xFF
        val b13 = flacBytes[21].toInt() and 0xFF
        val sampleRate = (b10 shl 12) or (b11 shl 4) or (b12 ushr 4)
        val channels = ((b12 ushr 1) and 0x7) + 1
        val bps = (((b12 and 1) shl 4) or (b13 ushr 4)) + 1
        val totalSamples = ((b13.toLong() and 0xFL) shl 32) or
                ((flacBytes[22].toLong() and 0xFFL) shl 24) or
                ((flacBytes[23].toLong() and 0xFFL) shl 16) or
                ((flacBytes[24].toLong() and 0xFFL) shl 8) or
                (flacBytes[25].toLong() and 0xFFL)
        assertEquals(48_000, sampleRate)
        assertEquals(3, channels)
        assertEquals(24, bps)
        assertEquals(frames.toLong(), totalSamples)

        val md5NonZero = (26..<42).any { flacBytes[it] != 0.toByte() }
        assertTrue("STREAMINFO MD5 should be populated", md5NonZero)

        // First frame header starts at offset 42: 2 bytes sync/flags, 1 byte block/rate, then channel assignment at byte 45
        val channelAssign = (flacBytes[45].toInt() ushr 4) and 0xF
        assertEquals(2, channelAssign)

        val flacBin = findFlacBinary()
        if (flacBin != null) {
            val testProc = ProcessBuilder(flacBin.absolutePath, "-t", flacFile.absolutePath)
                .redirectErrorStream(true)
                .start()
            val testOut = testProc.inputStream.bufferedReader().readText()
            assertEquals("flac -t failed:\n$testOut", 0, testProc.waitFor())
        }
    }

    private fun findFlacBinary(): File? {
        val pathDirs = System.getenv("PATH")
            ?.split(File.pathSeparatorChar)
            ?.filter { it.isNotBlank() }
            ?.map { File(it, "flac") }
            .orEmpty()
        val fallbacks = listOf(
            File("/opt/homebrew/bin/flac"),
            File("/usr/local/bin/flac"),
            File("/usr/bin/flac")
        )
        return (pathDirs + fallbacks).firstOrNull { it.isFile && it.canExecute() }
    }
}
