package com.bettermic.recorder

import org.json.JSONObject
import java.io.File
import java.net.HttpURLConnection
import java.net.URI
import java.net.URL
import java.net.URLEncoder

data class UploadedFileRecord(
    val bytes: Long,
    val lastModifiedMs: Long,
    val sha256: String
)

enum class RemoteCheckResult {
    EXISTS,
    MISSING,
    UNSUPPORTED
}

/**
 * Tracks per-file upload progress and resolves chunked session files so interrupted uploads
 * resume cleanly without re-sending already uploaded chunks.
 */
object UploadProgressStore {

    const val PROGRESS_FILE = ".uploaded_files.json"

    private val AUDIO_WAV_REGEX = Regex("""^audio(?:_\d{3})?\.wav$""")
    private val AUDIO_FLAC_REGEX = Regex("""^audio(?:_\d{3})?\.flac$""")
    private val VIDEO_REGEX = Regex("""^video(?:_\d{3})?\.mp4$""")
    private val METADATA_FILES =
        listOf("timestamps.csv", "video_frames.csv", "sensors.csv", "meta.json")

    fun isAudioWavName(name: String): Boolean = AUDIO_WAV_REGEX.matches(name)

    fun isAudioFlacName(name: String): Boolean = AUDIO_FLAC_REGEX.matches(name)

    fun isVideoName(name: String): Boolean = VIDEO_REGEX.matches(name)

    fun hasAnyAudioFile(dir: File): Boolean =
        dir.listFiles()?.any { f ->
            f.isFile && (
                    (isAudioWavName(f.name) && f.length() > WavWriter.HEADER_SIZE) ||
                            (isAudioFlacName(f.name) && f.length() > 0L)
                    )
        } ?: false

    fun listAudioWavFiles(dir: File): List<File> =
        dir.listFiles()
            ?.filter { it.isFile && isAudioWavName(it.name) && it.length() > WavWriter.HEADER_SIZE }
            ?.sortedBy { it.name }
            ?: emptyList()

    fun listStandaloneFlacFiles(dir: File): List<File> =
        dir.listFiles()
            ?.filter { flac ->
                if (!flac.isFile || !isAudioFlacName(flac.name) || flac.length() <= 0L) {
                    false
                } else {
                    val wav = File(dir, "${flac.nameWithoutExtension}.wav")
                    !wav.exists() || wav.length() <= WavWriter.HEADER_SIZE
                }
            }
            ?.sortedBy { it.name }
            ?: emptyList()

    fun collectSessionFiles(dir: File, preparedAudioFiles: List<File>): List<File> =
        buildList {
            addAll(preparedAudioFiles.sortedBy { it.name })
            dir.listFiles()
                ?.filter { it.isFile && isVideoName(it.name) }
                ?.sortedBy { it.name }
                ?.let(::addAll)
            for (metaName in METADATA_FILES) {
                add(File(dir, metaName))
            }
        }
            .filter { it.isFile && it.length() > 0L }
            .distinctBy { it.name }

    fun load(sessionDir: File): MutableMap<String, UploadedFileRecord> {
        val file = File(sessionDir, PROGRESS_FILE)
        if (!file.isFile) return mutableMapOf()
        return runCatching {
            val root = JSONObject(file.readText(Charsets.UTF_8))
            val filesObj = root.optJSONObject("files") ?: return@runCatching mutableMapOf()
            val out = mutableMapOf<String, UploadedFileRecord>()
            filesObj.keys().forEach { name ->
                val item = filesObj.optJSONObject(name) ?: return@forEach
                val bytes = item.optLong("bytes", -1L)
                val lastModified = item.optLong("lastModifiedMs", -1L)
                val sha = item.optString("sha256", "")
                if (bytes >= 0L && lastModified >= 0L && sha.isNotEmpty()) {
                    out[name] = UploadedFileRecord(bytes, lastModified, sha)
                }
            }
            out
        }.getOrDefault(mutableMapOf())
    }

    fun save(sessionDir: File, records: Map<String, UploadedFileRecord>) {
        val filesObj = JSONObject()
        for ((name, rec) in records.toSortedMap()) {
            filesObj.put(
                name,
                JSONObject().apply {
                    put("bytes", rec.bytes)
                    put("lastModifiedMs", rec.lastModifiedMs)
                    put("sha256", rec.sha256)
                }
            )
        }
        val root = JSONObject().put("files", filesObj).toString(2)
        val tmp = File(sessionDir, "$PROGRESS_FILE.tmp")
        val target = File(sessionDir, PROGRESS_FILE)
        tmp.writeText(root, Charsets.UTF_8)
        moveFileAtomically(tmp, target)
    }

    fun uploadUrl(
        dropboxUrl: String,
        sessionId: String,
        phoneId: String,
        fileName: String
    ): URL {
        val base = dropboxUrl.trim().trimEnd('/')
        return URI("$base/upload/${enc(sessionId)}/${enc(phoneId)}/${enc(fileName)}").toURL()
    }

    fun checkRemoteFile(
        dropboxUrl: String,
        phoneId: String,
        sessionId: String,
        fileName: String,
        expectedBytes: Long,
        expectedSha256: String,
        timeoutMs: Int = 10_000
    ): RemoteCheckResult {
        val url = uploadUrl(dropboxUrl, sessionId, phoneId, fileName)
        val conn = runCatching { url.openConnection() as HttpURLConnection }.getOrNull()
            ?: return RemoteCheckResult.MISSING

        return try {
            conn.requestMethod = "HEAD"
            conn.connectTimeout = timeoutMs
            conn.readTimeout = timeoutMs
            conn.setRequestProperty("X-Expected-Bytes", expectedBytes.toString())
            conn.setRequestProperty("X-SHA256", expectedSha256)
            when (conn.responseCode) {
                200 -> RemoteCheckResult.EXISTS
                405, 501 -> RemoteCheckResult.UNSUPPORTED
                else -> RemoteCheckResult.MISSING
            }
        } catch (_: Throwable) {
            RemoteCheckResult.MISSING
        } finally {
            conn.disconnect()
        }
    }

    private fun enc(s: String): String = URLEncoder.encode(s, Charsets.UTF_8)
}
