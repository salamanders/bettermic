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
            startBatteryPct = 95,
            endBatteryPct = 92,
            airplaneModeOn = true,
            videoEnabled = true,
            audio = RawAudioRecorder.Result(
                audioSourceName = "UNPROCESSED",
                sampleRate = 48_000,
                channels = 2,
                bitsPerSample = 24,
                totalFrames = 2_880_000L,
                micDescriptions = listOf("bottom", "top"),
                chunks = listOf(
                    MediaChunkInfo("audio_000.wav", startFrame = 0L, frames = 1_440_000L),
                    MediaChunkInfo("audio_001.wav", startFrame = 1_440_000L, frames = 1_440_000L)
                )
            ),
            video = FrontWideVideoRecorder.Result(
                width = 1920,
                height = 1080,
                targetFps = 4.0,
                framesRecorded = 240,
                chunks = listOf(
                    MediaChunkInfo("video_000.mp4", startFrame = 0L, frames = 120L),
                    MediaChunkInfo("video_001.mp4", startFrame = 120L, frames = 120L)
                )
            ),
            sensors = SessionSensorLogger.Result(
                gravityMps2 = floatArrayOf(0.0f, 9.81f, 0.0f),
                magneticFieldUt = floatArrayOf(12.5f, -38.0f, -15.0f),
                screenHeadingDeg = 142.5,
                startLux = 18.0f,
                bumpCount = 2,
                maxTiltDeltaDeg = 6.4
            )
        )
        assertEquals("Pixel 4", meta.getString("deviceModel"))
        assertEquals(60.0, meta.getDouble("durationSec"), 1e-6)
        assertTrue(meta.getJSONObject("video").getBoolean("enabled"))
        assertEquals(24, meta.getJSONObject("audio").getInt("bitsPerSample"))
        assertEquals(2, meta.getJSONObject("audio").getJSONArray("chunks").length())
        assertEquals(
            "audio_001.wav",
            meta.getJSONObject("audio").getJSONArray("chunks").getJSONObject(1).getString("file")
        )
        assertEquals(
            120L,
            meta.getJSONObject("video").getJSONArray("chunks").getJSONObject(1)
                .getLong("startFrame")
        )
        assertEquals(3, meta.getJSONArray("magneticFieldUt").length())
        val sensors = meta.getJSONObject("sensors")
        assertEquals(2, sensors.getInt("bumpCount"))
        assertEquals(6.4, sensors.getDouble("maxTiltDeltaDeg"), 1e-4)
        assertEquals(18.0, sensors.getDouble("startLux"), 1e-4)
        assertEquals(142.5, sensors.getDouble("screenHeadingDeg"), 1e-4)
    }
}
