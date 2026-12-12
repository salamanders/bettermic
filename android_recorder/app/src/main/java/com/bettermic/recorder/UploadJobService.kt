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
import java.net.URI
import java.net.URLEncoder
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Zero-dependency Wi-Fi uploader powered by Android's built-in JobScheduler.
 *
 * Automatically wakes up when the phone reconnects to unmetered Wi-Fi (and survives reboots),
 * discovers the laptop LAN dropbox via [LanDropboxDiscovery], compresses audio.wav -> lossless
 * audio.flac, uploads all session files, and retries with exponential backoff if the laptop is off.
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
        val pendingDirs = listPendingSessionDirs(sessionsDir(applicationContext))
        if (pendingDirs.isEmpty()) return false

        val dropboxUrl = LanDropboxDiscovery.findDropboxUrl(applicationContext, cancelled)
        if (dropboxUrl == null) {
            Log.i(
                TAG,
                "No BetterMic LAN dropbox found on port ${LanDropboxDiscovery.DEFAULT_PORT}; will retry."
            )
            return true
        }
        val phoneId = LanDropboxDiscovery.phoneId(applicationContext)

        var anyFailed = false
        for (sessionDir in pendingDirs) {
            if (cancelled.get()) return true
            try {
                uploadSession(sessionDir, dropboxUrl, phoneId)
                File(sessionDir, RECORDING_MARKER).delete()
                File(sessionDir, UPLOADED_MARKER).writeText("${System.currentTimeMillis()}\n")
                Log.i(TAG, "Uploaded session ${sessionDir.name} successfully")
            } catch (t: Throwable) {
                Log.w(TAG, "Upload failed for ${sessionDir.name}: ${t.message}")
                anyFailed = true
            }
        }
        return anyFailed
    }

    private fun uploadSession(sessionDir: File, dropboxUrl: String, phoneId: String) {
        val sessionId = sessionDir.name
        val preparedAudio = mutableListOf<File>()
        for (wavFile in UploadProgressStore.listAudioWavFiles(sessionDir)) {
            if (cancelled.get()) throw InterruptedException("Upload job stopped")
            preparedAudio.add(prepareAudioFile(sessionDir, wavFile))
        }
        preparedAudio.addAll(UploadProgressStore.listStandaloneFlacFiles(sessionDir))

        val files = UploadProgressStore.collectSessionFiles(sessionDir, preparedAudio)
        require(files.isNotEmpty()) { "Session directory ${sessionDir.name} has no files to upload" }

        val progress = UploadProgressStore.load(sessionDir)
        val uploadedMeta = mutableListOf<Triple<String, Long, String>>()
        for (file in files) {
            if (cancelled.get()) throw InterruptedException("Upload job stopped")
            val prev = progress[file.name]
            val matchesLedger = prev != null &&
                    prev.bytes == file.length() &&
                    prev.lastModifiedMs == file.lastModified()
            val sha = if (matchesLedger) prev.sha256 else SessionMeta.sha256Hex(file)
            val remote = UploadProgressStore.checkRemoteFile(
                dropboxUrl = dropboxUrl,
                phoneId = phoneId,
                sessionId = sessionId,
                fileName = file.name,
                expectedBytes = file.length(),
                expectedSha256 = sha
            )
            val alreadyUploaded = remote == RemoteCheckResult.EXISTS ||
                    (remote == RemoteCheckResult.UNSUPPORTED && matchesLedger)

            if (alreadyUploaded) {
                Log.i(TAG, "Skipping already uploaded ${file.name}")
                if (!matchesLedger) {
                    progress[file.name] =
                        UploadedFileRecord(file.length(), file.lastModified(), sha)
                    UploadProgressStore.save(sessionDir, progress)
                }
            } else {
                uploadToLocalDropbox(dropboxUrl, phoneId, sessionId, file, sha)
                progress[file.name] = UploadedFileRecord(file.length(), file.lastModified(), sha)
                UploadProgressStore.save(sessionDir, progress)
            }
            uploadedMeta.add(Triple(file.name, file.length(), sha))
        }

        postLocalStatus(dropboxUrl, phoneId, sessionId, uploadedMeta)
    }

    private fun prepareAudioFile(sessionDir: File, wavFile: File): File {
        val flacFile = File(sessionDir, wavFile.name.removeSuffix(".wav") + ".flac")
        if (flacFile.exists() && flacFile.length() > 0L) {
            return flacFile
        }
        val tmpFlac = File(sessionDir, ".${flacFile.name}.tmp")
        return try {
            FlacEncoder.encodeWavToFlac(wavFile, tmpFlac)
            if (flacFile.exists()) flacFile.delete()
            check(tmpFlac.renameTo(flacFile)) { "Failed to rename ${tmpFlac.name}" }
            flacFile
        } catch (ie: InterruptedException) {
            tmpFlac.delete()
            throw ie
        } catch (err: Throwable) {
            Log.w(
                TAG,
                "FLAC encode failed for ${wavFile.name}, falling back to WAV: ${err.message}"
            )
            tmpFlac.delete()
            flacFile.delete()
            wavFile
        }
    }

    private fun uploadToLocalDropbox(
        dropboxUrl: String,
        phoneId: String,
        sessionId: String,
        file: File,
        sha256: String
    ) {
        val base = dropboxUrl.trim().trimEnd('/')
        val url = URI("$base/upload/${enc(sessionId)}/${enc(phoneId)}/${enc(file.name)}").toURL()
        val conn = (url.openConnection() as HttpURLConnection).apply {
            requestMethod = "PUT"
            doOutput = true
            connectTimeout = 15_000
            readTimeout = 120_000
            setFixedLengthStreamingMode(file.length())
            setRequestProperty("Content-Type", "application/octet-stream")
            setRequestProperty("X-SHA256", sha256)
            setRequestProperty("X-Phone-Id", phoneId)
        }
        streamFileToConnection(file, conn)
    }

    private fun postLocalStatus(
        dropboxUrl: String,
        phoneId: String,
        sessionId: String,
        files: List<Triple<String, Long, String>>
    ) {
        val base = dropboxUrl.trim().trimEnd('/')
        val url = URI("$base/status").toURL()
        val payload = JSONObject().apply {
            put("sessionId", sessionId)
            put("phoneId", phoneId)
            put("deviceModel", Build.MODEL)
            put("batteryPct", readBatteryPct())
            put("uploadedAtMs", System.currentTimeMillis())
            put("hasVideo", files.any { UploadProgressStore.isVideoName(it.first) })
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
                val errBody =
                    runCatching { conn.errorStream?.bufferedReader()?.readText() }.getOrNull()
                        .orEmpty()
                throw IllegalStateException("Upload HTTP $code for ${file.name}: ${errBody.take(200)}")
            }
        } finally {
            conn.disconnect()
        }
    }

    private fun readBatteryPct(): Int {
        val intent =
            applicationContext.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
        val level = intent?.getIntExtra(BatteryManager.EXTRA_LEVEL, -1) ?: -1
        val scale = intent?.getIntExtra(BatteryManager.EXTRA_SCALE, 100) ?: 100
        return if (level >= 0 && scale > 0) (level * 100) / scale else -1
    }

    private fun enc(s: String) = URLEncoder.encode(s, Charsets.UTF_8)

    companion object {
        private const val TAG = "UploadJobService"
        private const val JOB_ID = 4042
        const val UPLOADED_MARKER = ".uploaded"
        const val RECORDING_MARKER = ".recording"

        fun sessionsDir(context: Context): File =
            File(context.getExternalFilesDir(null), "sessions").apply { mkdirs() }

        fun listPendingSessionDirs(
            root: File,
            activeSessionId: String? = RecorderForegroundService.activeSessionId()
        ): List<File> {
            return root.listFiles()
                ?.filter { dir ->
                    dir.isDirectory &&
                            !File(dir, UPLOADED_MARKER).exists() &&
                            dir.name != activeSessionId &&
                            UploadProgressStore.hasAnyAudioFile(dir)
                }
                ?.sortedBy { it.name }
                ?: emptyList()
        }

        fun scheduleWifiUpload(context: Context) {
            val scheduler = context.getSystemService(JobScheduler::class.java)
            val job = JobInfo.Builder(JOB_ID, ComponentName(context, UploadJobService::class.java))
                .setRequiredNetworkType(JobInfo.NETWORK_TYPE_UNMETERED)
                .setBackoffCriteria(30_000L, JobInfo.BACKOFF_POLICY_EXPONENTIAL)
                .setPersisted(true)
                .build()
            scheduler.schedule(job)
        }
    }
}
