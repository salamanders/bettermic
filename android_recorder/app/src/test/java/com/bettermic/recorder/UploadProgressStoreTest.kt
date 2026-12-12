package com.bettermic.recorder

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File
import java.net.InetAddress
import java.net.ServerSocket

class UploadProgressStoreTest {

    @get:Rule
    val tempFolder = TemporaryFolder()

    @Test
    fun listsPendingAndRecoversInterruptedRecordingDirs() {
        val root = tempFolder.newFolder("sessions")

        val doneDir = File(root, "20261211_100000_p4").apply { mkdirs() }
        File(doneDir, "audio_000.wav").writeBytes(ByteArray(WavWriter.HEADER_SIZE + 12))
        File(doneDir, UploadJobService.UPLOADED_MARKER).writeText("1\n")

        val activeDir = File(root, "20261211_110000_p4").apply { mkdirs() }
        File(activeDir, "audio_000.wav").writeBytes(ByteArray(WavWriter.HEADER_SIZE + 12))
        File(activeDir, UploadJobService.RECORDING_MARKER).writeText("active\n")

        // Crashed session still has .recording marker on disk, but is NOT the active session
        val crashedChunkDir = File(root, "20261211_103000_p4").apply { mkdirs() }
        File(crashedChunkDir, "audio_000.wav").writeBytes(ByteArray(WavWriter.HEADER_SIZE + 12))
        File(crashedChunkDir, UploadJobService.RECORDING_MARKER).writeText("active\n")

        val legacyDir = File(root, "20261211_104500_p4").apply { mkdirs() }
        File(legacyDir, "audio.wav").writeBytes(ByteArray(WavWriter.HEADER_SIZE + 12))

        val pending = UploadJobService.listPendingSessionDirs(
            root = root,
            activeSessionId = activeDir.name
        )
        assertEquals(listOf("20261211_103000_p4", "20261211_104500_p4"), pending.map { it.name })
    }

    @Test
    fun roundTripsLedgerAndCollectsChunkedSessionFilesInOrder() {
        val dir = tempFolder.newFolder("session")
        val f0 = File(dir, "audio_000.flac").apply { writeBytes(byteArrayOf(1, 2, 3)) }
        val f1 = File(dir, "audio_001.flac").apply { writeBytes(byteArrayOf(4, 5, 6)) }
        File(dir, "video_001.mp4").writeBytes(byteArrayOf(8))
        File(dir, "video_000.mp4").writeBytes(byteArrayOf(7))
        File(dir, "timestamps.csv").writeText("a,b\n")
        File(dir, "video_frames.csv").writeText("c,d\n")
        File(dir, "sensors.csv").writeText("e,f\n")
        File(dir, "meta.json").writeText("{}\n")

        val collected = UploadProgressStore.collectSessionFiles(dir, listOf(f1, f0))
        assertEquals(
            listOf(
                "audio_000.flac",
                "audio_001.flac",
                "video_000.mp4",
                "video_001.mp4",
                "timestamps.csv",
                "video_frames.csv",
                "sensors.csv",
                "meta.json"
            ),
            collected.map { it.name }
        )

        val records = mapOf(
            "audio_000.flac" to UploadedFileRecord(3L, 1234L, "deadbeef")
        )
        UploadProgressStore.save(dir, records)
        val loaded = UploadProgressStore.load(dir)
        assertEquals(records["audio_000.flac"], loaded["audio_000.flac"])
        assertFalse(File(dir, "${UploadProgressStore.PROGRESS_FILE}.tmp").exists())
        assertTrue(File(dir, UploadProgressStore.PROGRESS_FILE).isFile)
    }

    @Test
    fun checksRemoteFileViaHeadStatuses() {
        val loopback = InetAddress.getLoopbackAddress()
        for ((code, expected) in listOf(
            200 to RemoteCheckResult.EXISTS,
            404 to RemoteCheckResult.MISSING,
            501 to RemoteCheckResult.UNSUPPORTED
        )) {
            ServerSocket(0, 1, loopback).use { server ->
                val thread = Thread {
                    server.accept().use { sock ->
                        val reader = sock.getInputStream().bufferedReader()
                        val requestLine = reader.readLine()
                        assertTrue(requestLine.startsWith("HEAD /upload/"))
                        while (true) {
                            val line = reader.readLine()
                            if (line.isNullOrEmpty()) break
                        }
                        val resp = "HTTP/1.1 $code Status\r\nContent-Length: 0\r\n\r\n"
                        sock.getOutputStream().write(resp.toByteArray(Charsets.US_ASCII))
                    }
                }.apply {
                    isDaemon = true
                    start()
                }
                val result = UploadProgressStore.checkRemoteFile(
                    dropboxUrl = "http://127.0.0.1:${server.localPort}",
                    phoneId = "p4",
                    sessionId = "s1",
                    fileName = "audio_000.flac",
                    expectedBytes = 10L,
                    expectedSha256 = "abc"
                )
                assertEquals(expected, result)
                thread.join(1_000L)
            }
        }
    }
}
