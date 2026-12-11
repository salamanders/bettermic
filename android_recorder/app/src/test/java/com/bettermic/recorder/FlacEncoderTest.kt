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
        assertTrue("FLAC output should be smaller than raw WAV", flacFile.length() < wavFile.length())

        // If system `flac` binary is present, verify strict RFC compliance + bit-exact round-trip
        val flacBin = File("/usr/bin/flac")
        if (flacBin.exists()) {
            val testProc = ProcessBuilder(flacBin.absolutePath, "-t", flacFile.absolutePath)
                .redirectErrorStream(true)
                .start()
            val testOut = testProc.inputStream.bufferedReader().readText()
            assertEquals("flac -t failed:\n$testOut", 0, testProc.waitFor())

            val decodedWav = File(tempFolder.root, "decoded.wav")
            val decProc = ProcessBuilder(
                flacBin.absolutePath, "-d", "-f", "-o", decodedWav.absolutePath, flacFile.absolutePath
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
            assertArrayEquals("Decoded 24-bit PCM must match original byte-for-byte", origPcm, decPcm)
        }
    }
}
