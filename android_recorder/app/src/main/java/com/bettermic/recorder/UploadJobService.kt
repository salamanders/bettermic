package com.bettermic.recorder

import android.app.job.JobInfo
import android.app.job.JobParameters
import android.app.job.JobScheduler
import android.app.job.JobService
import android.content.ComponentName
import android.content.Context
import android.os.Build
import android.os.PowerManager
import android.util.Log
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.io.FileInputStream
import java.net.HttpURLConnection
import java.net.URI
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.concurrent.thread

/**
 * Zero-dependency Wi-Fi uploader powered by Android's built-in JobScheduler.
 *
 * Automatically wakes up when the phone reconnects to unmetered Wi-Fi (and survives reboots),
 * discovers the laptop LAN dropbox via [LanDropboxDiscovery], compresses audio.wav -> lossless
 * audio.flac, uploads all session files, and retries with exponential backoff if the laptop is off.
 */
class UploadJobService : JobService() {

    private data class UploadedFile(
        val name: String,
        val bytes: Long,
        val sha256: String
    )

    private val cancelled = AtomicBoolean(false)
    private var workerThread: Thread? = null

    override fun onStartJob(params: JobParameters): Boolean {
        cancelled.set(false)
        workerThread = thread(name = "BetterMicUploadJob") {
            val needsReschedule = if (uploadRunning.compareAndSet(false, true)) {
                try {
                    runUploadPass(applicationContext, cancelled)
                } finally {
                    uploadRunning.set(false)
                }
            } else {
                rerunRequested.set(true)
                false
            }
            jobFinished(params, needsReschedule)
        }
        return true // work continues asynchronously on workerThread
    }

    override fun onStopJob(params: JobParameters): Boolean {
        cancelled.set(true)
        workerThread?.interrupt()
        return true // reschedule when Wi-Fi returns
    }

    companion object {
        private const val TAG = "UploadJobService"
        const val JOB_ID = 4042
        const val UPLOADED_MARKER = ".uploaded"
        const val RECORDING_MARKER = ".recording"

        private val uploadRunning = AtomicBoolean(false)
        private val rerunRequested = AtomicBoolean(false)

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
                // Upload newest sessions first so fresh test captures are never stuck behind old queues.
                ?.sortedByDescending { it.name }
                ?: emptyList()
        }

        fun scheduleWifiUpload(context: Context) {
            if (uploadRunning.get()) return
            val scheduler = context.getSystemService(JobScheduler::class.java)
            if (scheduler.getPendingJob(JOB_ID) != null) return
            val job = JobInfo.Builder(JOB_ID, ComponentName(context, UploadJobService::class.java))
                .setRequiredNetworkType(JobInfo.NETWORK_TYPE_UNMETERED)
                .setBackoffCriteria(30_000L, JobInfo.BACKOFF_POLICY_EXPONENTIAL)
                .setPersisted(true)
                .build()
            scheduler.schedule(job)
        }

        /**
         * Immediately kicks off a background upload pass in-process (bypassing JobScheduler Doze
         * latency) without cancelling any in-flight JobScheduler upload. Schedules the persisted
         * JobScheduler job only if the immediate pass fails and needs retry.
         */
        fun triggerImmediateUpload(context: Context) {
            val appCtx = context.applicationContext
            if (!uploadRunning.compareAndSet(false, true)) {
                rerunRequested.set(true)
                return
            }
            thread(name = "BetterMicImmediateUpload", isDaemon = true) {
                var needsRetry: Boolean
                try {
                    do {
                        rerunRequested.set(false)
                        needsRetry = runUploadPass(appCtx, AtomicBoolean(false))
                    } while (rerunRequested.get())
                } finally {
                    uploadRunning.set(false)
                }
                if (needsRetry) {
                    scheduleWifiUpload(appCtx)
                }
            }
        }

        private fun runUploadPass(context: Context, cancelled: AtomicBoolean): Boolean {
            val pendingDirs = listPendingSessionDirs(sessionsDir(context))
            if (pendingDirs.isEmpty()) return false

            val pm = context.getSystemService(PowerManager::class.java)
            val wakeLock = runCatching {
                pm?.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "BetterMic:UploadWakeLock")?.apply {
                    setReferenceCounted(false)
                    acquire(30 * 60 * 1000L)
                }
            }.getOrNull()

            try {
                val dropboxUrl = LanDropboxDiscovery.findDropboxUrl(context, cancelled)
                if (dropboxUrl == null) {
                    Log.i(
                        TAG,
                        "No BetterMic LAN dropbox found on port ${LanDropboxDiscovery.DEFAULT_PORT}; will retry."
                    )
                    return true
                }
                val phoneId = LanDropboxDiscovery.phoneId(context)

                var anyFailed = false
                for (sessionDir in pendingDirs) {
                    if (cancelled.get()) return true
                    try {
                        uploadSession(context, sessionDir, dropboxUrl, phoneId, cancelled)
                        File(sessionDir, RECORDING_MARKER).delete()
                        File(sessionDir, UPLOADED_MARKER).writeText("${System.currentTimeMillis()}\n")
                        Log.i(TAG, "Uploaded session ${sessionDir.name} successfully")
                    } catch (_: InterruptedException) {
                        return true
                    } catch (err: Exception) {
                        Log.w(TAG, "Upload failed for ${sessionDir.name}", err)
                        anyFailed = true
                    }
                }
                return anyFailed
            } finally {
                runCatching {
                    if (wakeLock?.isHeld == true) wakeLock.release()
                }
            }
        }

        private fun uploadSession(
            context: Context,
            sessionDir: File,
            dropboxUrl: String,
            phoneId: String,
            cancelled: AtomicBoolean
        ) {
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
            val uploadedMeta = mutableListOf<UploadedFile>()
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
                    uploadToLocalDropbox(dropboxUrl, phoneId, sessionId, file, sha, cancelled)
                    progress[file.name] =
                        UploadedFileRecord(file.length(), file.lastModified(), sha)
                    UploadProgressStore.save(sessionDir, progress)
                }
                uploadedMeta.add(UploadedFile(file.name, file.length(), sha))
            }

            postLocalStatus(context, dropboxUrl, phoneId, sessionId, uploadedMeta)
        }

        private fun prepareAudioFile(sessionDir: File, wavFile: File): File {
            val flacFile = File(sessionDir, "${wavFile.nameWithoutExtension}.flac")
            if (flacFile.exists() && flacFile.length() > 0L) {
                return flacFile
            }
            val tmpFlac = File(sessionDir, ".${flacFile.name}.tmp")
            return try {
                FlacEncoder.encodeWavToFlac(wavFile, tmpFlac)
                moveFileAtomically(tmpFlac, flacFile)
                flacFile
            } catch (ie: InterruptedException) {
                tmpFlac.delete()
                throw ie
            } catch (err: Exception) {
                Log.w(TAG, "FLAC encode failed for ${wavFile.name}, falling back to WAV", err)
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
            sha256: String,
            cancelled: AtomicBoolean
        ) {
            val url = UploadProgressStore.uploadUrl(dropboxUrl, sessionId, phoneId, file.name)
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
            streamFileToConnection(file, conn, cancelled)
        }

        private fun postLocalStatus(
            context: Context,
            dropboxUrl: String,
            phoneId: String,
            sessionId: String,
            files: List<UploadedFile>
        ) {
            val base = dropboxUrl.trim().trimEnd('/')
            val url = URI("$base/status").toURL()
            val payload = JSONObject().apply {
                put("sessionId", sessionId)
                put("phoneId", phoneId)
                put("deviceModel", Build.MODEL)
                put("batteryPct", context.readBatteryPct())
                put("uploadedAtMs", System.currentTimeMillis())
                put("hasVideo", files.any { UploadProgressStore.isVideoName(it.name) })
                put("files", JSONArray().apply {
                    for (f in files) {
                        put(JSONObject().apply {
                            put("name", f.name)
                            put("bytes", f.bytes)
                            put("sha256", f.sha256)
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

        private fun streamFileToConnection(
            file: File,
            conn: HttpURLConnection,
            cancelled: AtomicBoolean
        ) {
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
                        runCatching { conn.errorStream?.bufferedReader()?.use { it.readText() } }
                            .getOrNull()
                            .orEmpty()
                    throw IllegalStateException(
                        "Upload HTTP $code for ${file.name}: ${errBody.take(200)}"
                    )
                }
            } finally {
                conn.disconnect()
            }
        }
    }
}
