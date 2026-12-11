package com.bettermic.recorder

import android.app.job.JobInfo
import android.app.job.JobParameters
import android.app.job.JobScheduler
import android.app.job.JobService
import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.os.BatteryManager
import android.os.Build
import android.util.Log
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.io.FileInputStream
import java.net.HttpURLConnection
import java.net.URL
import java.net.URLEncoder
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Zero-dependency Wi-Fi uploader powered by Android's built-in JobScheduler.
 *
 * Automatically wakes up when the phone reconnects to unmetered Wi-Fi (and survives reboots),
 * compresses audio.wav -> lossless audio.flac, uploads all files to either the Home Wi-Fi Dropbox
 * or Firebase Cloud Storage + Firestore, and retries with exponential backoff on transient failures.
 */
class UploadJobService : JobService() {

    private val cancelled = AtomicBoolean(false)
    private var workerThread: Thread? = null

    override fun onStartJob(params: JobParameters): Boolean {
        cancelled.set(false)
        workerThread = Thread({
            val needsRetry = runUploadPass()
            jobFinished(params, needsRetry)
        }, "BetterMicUploadJob").apply { start() }
        return true // work continues asynchronously on workerThread
    }

    override fun onStopJob(params: JobParameters): Boolean {
        cancelled.set(true)
        workerThread?.interrupt()
        return true // reschedule when Wi-Fi returns
    }

    private fun runUploadPass(): Boolean {
        val config = UploadConfig.load(applicationContext)
        if (!config.isConfigured()) {
            Log.i(TAG, "Upload target not configured yet; skipping.")
            return false
        }

        val pendingDirs = listPendingSessionDirs(sessionsDir(applicationContext))
        if (pendingDirs.isEmpty()) return false

        var anyFailed = false
        for (sessionDir in pendingDirs) {
            if (cancelled.get()) return true
            try {
                uploadSession(sessionDir, config)
                File(sessionDir, UPLOADED_MARKER).writeText("${System.currentTimeMillis()}\n")
                Log.i(TAG, "Uploaded session ${sessionDir.name} successfully")
            } catch (t: Throwable) {
                Log.w(TAG, "Upload failed for ${sessionDir.name}: ${t.message}")
                anyFailed = true
            }
        }
        return anyFailed
    }

    private fun uploadSession(sessionDir: File, config: UploadConfig) {
        val sessionId = sessionDir.name
        val wavFile = File(sessionDir, "audio.wav")
        val flacFile = File(sessionDir, "audio.flac")

        val audioFileToUpload = if (wavFile.exists() && wavFile.length() > WavWriter.HEADER_SIZE) {
            if (!flacFile.exists() || flacFile.length() == 0L) {
                runCatching {
                    FlacEncoder.encodeWavToFlac(wavFile, flacFile)
                    flacFile
                }.getOrElse { err ->
                    Log.w(TAG, "FLAC encode failed, falling back to WAV: ${err.message}")
                    flacFile.delete()
                    wavFile
                }
            } else {
                flacFile
            }
        } else if (flacFile.exists()) {
            flacFile
        } else {
            null
        }

        val files = buildList {
            if (audioFileToUpload != null && audioFileToUpload.exists()) add(audioFileToUpload)
            listOf("video.mp4", "timestamps.csv", "video_frames.csv", "meta.json").forEach { name ->
                val f = File(sessionDir, name)
                if (f.exists() && f.length() > 0L) add(f)
            }
        }
        require(files.isNotEmpty()) { "Session directory ${sessionDir.name} has no files to upload" }

        val uploadedMeta = mutableListOf<Triple<String, Long, String>>()
        for (file in files) {
            if (cancelled.get()) throw InterruptedException("Upload job stopped")
            val sha = SessionMeta.sha256Hex(file)
            when (config.mode) {
                UploadConfig.Mode.LOCAL_DROPBOX -> uploadToLocalDropbox(config, sessionId, file, sha)
                UploadConfig.Mode.FIREBASE -> uploadToFirebaseStorage(config, sessionId, file, sha)
            }
            uploadedMeta.add(Triple(file.name, file.length(), sha))
        }

        when (config.mode) {
            UploadConfig.Mode.LOCAL_DROPBOX -> postLocalStatus(config, sessionId, uploadedMeta)
            UploadConfig.Mode.FIREBASE -> {
                if (config.firebaseProjectId.isNotBlank()) {
                    patchFirestoreStatus(config, sessionId, uploadedMeta)
                }
            }
        }
    }

    private fun uploadToLocalDropbox(
        config: UploadConfig,
        sessionId: String,
        file: File,
        sha256: String
    ) {
        val base = config.localDropboxUrl.trim().trimEnd('/')
        val url = URL("$base/upload/${enc(sessionId)}/${enc(config.phoneId)}/${enc(file.name)}")
        val conn = (url.openConnection() as HttpURLConnection).apply {
            requestMethod = "PUT"
            doOutput = true
            connectTimeout = 15_000
            readTimeout = 120_000
            setFixedLengthStreamingMode(file.length())
            setRequestProperty("Content-Type", "application/octet-stream")
            setRequestProperty("X-SHA256", sha256)
            setRequestProperty("X-Phone-Id", config.phoneId)
            if (config.authToken.isNotBlank()) {
                setRequestProperty("Authorization", "Bearer ${config.authToken}")
            }
        }
        streamFileToConnection(file, conn)
    }

    private fun postLocalStatus(
        config: UploadConfig,
        sessionId: String,
        files: List<Triple<String, Long, String>>
    ) {
        val base = config.localDropboxUrl.trim().trimEnd('/')
        val url = URL("$base/status")
        val payload = JSONObject().apply {
            put("sessionId", sessionId)
            put("phoneId", config.phoneId)
            put("deviceModel", Build.MODEL)
            put("batteryPct", readBatteryPct())
            put("uploadedAtMs", System.currentTimeMillis())
            put("hasVideo", files.any { it.first == "video.mp4" })
            put("files", JSONArray().apply {
                for ((name, bytes, sha) in files) {
                    put(JSONObject().apply {
                        put("name", name)
                        put("bytes", bytes)
                        put("sha256", sha)
                    })
                }
            })
        }.toString().toByteArray(Charsets.UTF_8)

        val conn = (url.openConnection() as HttpURLConnection).apply {
            requestMethod = "POST"
            doOutput = true
            connectTimeout = 15_000
            readTimeout = 30_000
            setFixedLengthStreamingMode(payload.size)
            setRequestProperty("Content-Type", "application/json")
            if (config.authToken.isNotBlank()) {
                setRequestProperty("Authorization", "Bearer ${config.authToken}")
            }
        }
        try {
            conn.outputStream.use { it.write(payload) }
            val code = conn.responseCode
            if (code !in 200..299) {
                throw IllegalStateException("Local status POST HTTP $code")
            }
        } finally {
            conn.disconnect()
        }
    }

    private fun uploadToFirebaseStorage(
        config: UploadConfig,
        sessionId: String,
        file: File,
        sha256: String
    ) {
        val objectPath = "sessions/$sessionId/${config.phoneId}/${file.name}"
        val encodedName = URLEncoder.encode(objectPath, "UTF-8")
        val url = URL("https://firebasestorage.googleapis.com/v0/b/${config.firebaseBucket}/o?uploadType=media&name=$encodedName")
        val conn = (url.openConnection() as HttpURLConnection).apply {
            requestMethod = "POST"
            doOutput = true
            connectTimeout = 20_000
            readTimeout = 180_000
            setFixedLengthStreamingMode(file.length())
            setRequestProperty("Content-Type", "application/octet-stream")
            setRequestProperty("X-Goog-Meta-Sha256", sha256)
            if (config.authToken.isNotBlank()) {
                setRequestProperty("Authorization", "Bearer ${config.authToken}")
            }
        }
        streamFileToConnection(file, conn)
    }

    private fun patchFirestoreStatus(
        config: UploadConfig,
        sessionId: String,
        files: List<Triple<String, Long, String>>
    ) {
        val audioEntry = files.firstOrNull { it.first.startsWith("audio.") }
        val videoEntry = files.firstOrNull { it.first == "video.mp4" }
        val docUrl = URL(
            "https://firestore.googleapis.com/v1/projects/${enc(config.firebaseProjectId)}" +
                "/databases/(default)/documents/sessions/${enc(sessionId)}/nodes/${enc(config.phoneId)}"
        )
        val body = JSONObject().apply {
            put("fields", JSONObject().apply {
                put("phoneId", fsString(config.phoneId))
                put("sessionId", fsString(sessionId))
                put("deviceModel", fsString(Build.MODEL))
                put("batteryPct", fsInt(readBatteryPct().toLong()))
                put("uploadedAtMs", fsInt(System.currentTimeMillis()))
                put("hasVideo", fsBool(videoEntry != null))
                put("storagePrefix", fsString("gs://${config.firebaseBucket}/sessions/$sessionId/${config.phoneId}/"))
                put("audioFile", fsString(audioEntry?.first ?: ""))
                put("audioBytes", fsInt(audioEntry?.second ?: 0L))
                put("audioSha256", fsString(audioEntry?.third ?: ""))
                put("videoBytes", fsInt(videoEntry?.second ?: 0L))
            })
        }.toString().toByteArray(Charsets.UTF_8)

        val conn = (docUrl.openConnection() as HttpURLConnection).apply {
            requestMethod = "PATCH"
            doOutput = true
            connectTimeout = 15_000
            readTimeout = 30_000
            setFixedLengthStreamingMode(body.size)
            setRequestProperty("Content-Type", "application/json")
            if (config.authToken.isNotBlank()) {
                setRequestProperty("Authorization", "Bearer ${config.authToken}")
            }
        }
        try {
            conn.outputStream.use { it.write(body) }
            val code = conn.responseCode
            if (code !in 200..299) {
                throw IllegalStateException("Firestore status PATCH HTTP $code")
            }
        } finally {
            conn.disconnect()
        }
    }

    private fun streamFileToConnection(file: File, conn: HttpURLConnection) {
        try {
            val buf = ByteArray(65_536)
            conn.outputStream.use { out ->
                FileInputStream(file).use { input ->
                    while (true) {
                        if (cancelled.get()) throw InterruptedException("Upload job stopped")
                        val n = input.read(buf)
                        if (n <= 0) break
                        out.write(buf, 0, n)
                    }
                }
            }
            val code = conn.responseCode
            if (code !in 200..299) {
                val errBody = runCatching { conn.errorStream?.bufferedReader()?.readText() }.getOrNull().orEmpty()
                throw IllegalStateException("Upload HTTP $code for ${file.name}: ${errBody.take(200)}")
            }
        } finally {
            conn.disconnect()
        }
    }

    private fun readBatteryPct(): Int {
        val intent = applicationContext.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
        val level = intent?.getIntExtra(BatteryManager.EXTRA_LEVEL, -1) ?: -1
        val scale = intent?.getIntExtra(BatteryManager.EXTRA_SCALE, 100) ?: 100
        return if (level >= 0 && scale > 0) (level * 100) / scale else -1
    }

    private fun fsString(v: String) = JSONObject().put("stringValue", v)
    private fun fsInt(v: Long) = JSONObject().put("integerValue", v.toString())
    private fun fsBool(v: Boolean) = JSONObject().put("booleanValue", v)
    private fun enc(s: String) = URLEncoder.encode(s, "UTF-8")

    companion object {
        private const val TAG = "UploadJobService"
        private const val JOB_ID = 4042
        const val UPLOADED_MARKER = ".uploaded"
        const val RECORDING_MARKER = ".recording"

        fun sessionsDir(context: Context): File =
            File(context.getExternalFilesDir(null), "sessions").apply { mkdirs() }

        fun listPendingSessionDirs(root: File): List<File> {
            return root.listFiles()
                ?.filter { dir ->
                    dir.isDirectory &&
                        !File(dir, UPLOADED_MARKER).exists() &&
                        !File(dir, RECORDING_MARKER).exists() &&
                        (File(dir, "audio.wav").exists() || File(dir, "audio.flac").exists())
                }
                ?.sortedBy { it.name }
                ?: emptyList()
        }

        fun scheduleWifiUpload(context: Context) {
            val scheduler = context.getSystemService(Context.JOB_SCHEDULER_SERVICE) as JobScheduler
            val job = JobInfo.Builder(JOB_ID, ComponentName(context, UploadJobService::class.java))
                .setRequiredNetworkType(JobInfo.NETWORK_TYPE_UNMETERED)
                .setBackoffCriteria(30_000L, JobInfo.BACKOFF_POLICY_EXPONENTIAL)
                .setPersisted(true)
                .build()
            scheduler.schedule(job)
        }
    }
}
