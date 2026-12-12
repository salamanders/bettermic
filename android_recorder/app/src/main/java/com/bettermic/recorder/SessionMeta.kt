package com.bettermic.recorder

import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.io.FileInputStream
import java.security.MessageDigest
import java.util.HexFormat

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

    private fun floatArray3ToJson(values: FloatArray): JSONArray = JSONArray().apply {
        put(values[0].toDouble())
        put(values[1].toDouble())
        put(values[2].toDouble())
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
        return HexFormat.of().formatHex(digest.digest())
    }

    fun buildMetaJson(
        sessionId: String,
        phoneId: String,
        deviceModel: String,
        androidVersion: String,
        startWallTimeMs: Long,
        stopWallTimeMs: Long,
        startBootTimeNs: Long,
        startBatteryPct: Int,
        endBatteryPct: Int,
        airplaneModeOn: Boolean,
        videoEnabled: Boolean,
        audio: RawAudioRecorder.Result? = null,
        video: FrontWideVideoRecorder.Result? = null,
        sensors: SessionSensorLogger.Result? = null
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

        val audioChunks = audio?.chunks.orEmpty()
        put("audio", JSONObject().apply {
            put("source", audio?.audioSourceName ?: "UNKNOWN")
            put("sampleRate", audio?.sampleRate ?: RawAudioRecorder.SAMPLE_RATE)
            put("channels", audio?.channels ?: 2)
            put("bitsPerSample", audio?.bitsPerSample ?: 24)
            put("totalFrames", audio?.totalFrames ?: 0L)
            put("microphones", JSONArray(audio?.micDescriptions.orEmpty()))
            if (audioChunks.isNotEmpty()) {
                put("chunks", chunksToJsonArray(audioChunks))
            }
        })

        val videoChunks = video?.chunks.orEmpty()
        put("video", JSONObject().apply {
            put("enabled", videoEnabled)
            put("lens", if (videoEnabled) "front_wide_fixed_focus" else "none")
            put("width", video?.width ?: 0)
            put("height", video?.height ?: 0)
            put("targetFps", video?.targetFps ?: 0.0)
            put("framesRecorded", video?.framesRecorded ?: 0)
            if (videoChunks.isNotEmpty()) {
                put("chunks", chunksToJsonArray(videoChunks))
            }
        })

        sensors?.gravityMps2?.takeIf { it.size == 3 }?.let {
            put("gravityMps2", floatArray3ToJson(it))
        }
        sensors?.magneticFieldUt?.takeIf { it.size == 3 }?.let {
            put("magneticFieldUt", floatArray3ToJson(it))
        }

        put("sensors", JSONObject().apply {
            put("bumpCount", sensors?.bumpCount ?: 0)
            put("maxTiltDeltaDeg", sensors?.maxTiltDeltaDeg ?: 0.0)
            sensors?.startLux?.let { put("startLux", it.toDouble()) }
            sensors?.topHeadingDeg?.let { put("topHeadingDeg", it) }
            sensors?.screenHeadingDeg?.let { put("screenHeadingDeg", it) }
        })
    }
}
