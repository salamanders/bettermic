package com.bettermic.recorder

import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.io.FileInputStream
import java.security.MessageDigest

/**
 * Describes a single sequential audio or video chunk file within a session.
 */
data class MediaChunkInfo(
    val fileName: String,
    val startFrame: Long,
    val frames: Long
)

/**
 * Session metadata builder and SHA-256 helper for offline alignment and verified Wi-Fi uploads.
 */
object SessionMeta {

    private fun chunksToJsonArray(chunks: List<MediaChunkInfo>): JSONArray = JSONArray().apply {
        for (c in chunks) {
            put(JSONObject().apply {
                put("file", c.fileName)
                put("startFrame", c.startFrame)
                put("frames", c.frames)
            })
        }
    }

    fun sha256Hex(file: File): String {
        val digest = MessageDigest.getInstance("SHA-256")
        val buf = ByteArray(65_536)
        FileInputStream(file).use { input ->
            while (true) {
                val n = input.read(buf)
                if (n <= 0) break
                digest.update(buf, 0, n)
            }
        }
        return digest.digest().joinToString("") { "%02x".format(it) }
    }

    fun buildMetaJson(
        sessionId: String,
        phoneId: String,
        deviceModel: String,
        androidVersion: String,
        startWallTimeMs: Long,
        stopWallTimeMs: Long,
        startBootTimeNs: Long,
        audioSourceName: String,
        sampleRate: Int,
        channels: Int,
        bitsPerSample: Int,
        totalAudioFrames: Long,
        micDescriptions: List<String>,
        gravityXyz: FloatArray?,
        videoEnabled: Boolean,
        videoWidth: Int,
        videoHeight: Int,
        videoTargetFps: Double,
        videoFrameCount: Int,
        startBatteryPct: Int,
        endBatteryPct: Int,
        airplaneModeOn: Boolean,
        audioChunks: List<MediaChunkInfo> = emptyList(),
        videoChunks: List<MediaChunkInfo> = emptyList(),
        magneticFieldUt: FloatArray? = null,
        topHeadingDeg: Double? = null,
        screenHeadingDeg: Double? = null,
        startLux: Float? = null,
        bumpCount: Int = 0,
        maxTiltDeltaDeg: Double = 0.0
    ): JSONObject = JSONObject().apply {
        put("schemaVersion", 1)
        put("sessionId", sessionId)
        put("phoneId", phoneId)
        put("deviceModel", deviceModel)
        put("androidVersion", androidVersion)
        put("startWallTimeMs", startWallTimeMs)
        put("stopWallTimeMs", stopWallTimeMs)
        put("durationSec", (stopWallTimeMs - startWallTimeMs).coerceAtLeast(0L) / 1000.0)
        put("startBootTimeNs", startBootTimeNs)
        put("airplaneModeOn", airplaneModeOn)
        put("startBatteryPct", startBatteryPct)
        put("endBatteryPct", endBatteryPct)

        put("audio", JSONObject().apply {
            put("source", audioSourceName)
            put("sampleRate", sampleRate)
            put("channels", channels)
            put("bitsPerSample", bitsPerSample)
            put("totalFrames", totalAudioFrames)
            put("microphones", JSONArray(micDescriptions))
            if (audioChunks.isNotEmpty()) {
                put("chunks", chunksToJsonArray(audioChunks))
            }
        })

        put("video", JSONObject().apply {
            put("enabled", videoEnabled)
            put("lens", if (videoEnabled) "front_wide_fixed_focus" else "none")
            put("width", videoWidth)
            put("height", videoHeight)
            put("targetFps", videoTargetFps)
            put("framesRecorded", videoFrameCount)
            if (videoChunks.isNotEmpty()) {
                put("chunks", chunksToJsonArray(videoChunks))
            }
        })

        if (gravityXyz != null && gravityXyz.size == 3) {
            put("gravityMps2", JSONArray().apply {
                put(gravityXyz[0].toDouble())
                put(gravityXyz[1].toDouble())
                put(gravityXyz[2].toDouble())
            })
        }

        if (magneticFieldUt != null && magneticFieldUt.size == 3) {
            put("magneticFieldUt", JSONArray().apply {
                put(magneticFieldUt[0].toDouble())
                put(magneticFieldUt[1].toDouble())
                put(magneticFieldUt[2].toDouble())
            })
        }

        put("sensors", JSONObject().apply {
            put("bumpCount", bumpCount)
            put("maxTiltDeltaDeg", maxTiltDeltaDeg)
            if (startLux != null) put("startLux", startLux.toDouble())
            if (topHeadingDeg != null) put("topHeadingDeg", topHeadingDeg)
            if (screenHeadingDeg != null) put("screenHeadingDeg", screenHeadingDeg)
        })
    }
}
