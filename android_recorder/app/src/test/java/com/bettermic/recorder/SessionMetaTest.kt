package com.bettermic.recorder

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File

class SessionMetaTest {

    @get:Rule
    val tempFolder = TemporaryFolder()

    @Test
    fun computesKnownSha256AndBuildsCompleteMetaJson() {
        val f = File(tempFolder.root, "sample.bin")
        f.writeBytes("abc".toByteArray(Charsets.UTF_8))
        assertEquals(
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
            SessionMeta.sha256Hex(f)
        )

        val meta = SessionMeta.buildMetaJson(
            sessionId = "20261210_190000_p4-01",
            phoneId = "p4-01",
            deviceModel = "Pixel 4",
            androidVersion = "13",
            startWallTimeMs = 1_000_000L,
            stopWallTimeMs = 1_060_000L,
            startBootTimeNs = 5_000_000_000L,
            audioSourceName = "UNPROCESSED",
            sampleRate = 48_000,
            channels = 2,
            bitsPerSample = 24,
            totalAudioFrames = 2_880_000L,
            micDescriptions = listOf("bottom", "top"),
            gravityXyz = floatArrayOf(0.0f, 9.81f, 0.0f),
            videoEnabled = true,
            videoWidth = 1920,
            videoHeight = 1080,
            videoTargetFps = 4.0,
            videoFrameCount = 240,
            startBatteryPct = 95,
            endBatteryPct = 92,
            airplaneModeOn = true
        )
        assertEquals("Pixel 4", meta.getString("deviceModel"))
        assertEquals(60.0, meta.getDouble("durationSec"), 1e-6)
        assertTrue(meta.getJSONObject("video").getBoolean("enabled"))
        assertEquals(24, meta.getJSONObject("audio").getInt("bitsPerSample"))
    }
}
