package com.bettermic.recorder

import android.annotation.SuppressLint
import android.content.Context
import android.net.ConnectivityManager
import android.os.Build
import android.provider.Settings
import android.util.Log
import java.net.DatagramPacket
import java.net.DatagramSocket
import java.net.HttpURLConnection
import java.net.Inet4Address
import java.net.InetAddress
import java.net.InetSocketAddress
import java.net.NetworkInterface
import java.net.Socket
import java.net.URI
import java.util.Locale
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicReference

/**
 * Zero-config LAN discovery for the local BetterMic Wi-Fi dropbox server.
 *
 * Checks the last verified URL first, then sends a fast UDP broadcast probe, and falls back
 * to a parallel /24 TCP scan on [DEFAULT_PORT] verified via GET /health.
 */
object LanDropboxDiscovery {

    const val DEFAULT_PORT = 47821
    const val HEALTH_MARKER = "bettermic-dropbox"
    const val UDP_PROBE_MSG = "BETTERMIC_DISCOVER_V1"
    const val UDP_REPLY_PREFIX = "BETTERMIC_DROPBOX_V1 "

    private const val TAG = "LanDropboxDiscovery"
    private const val PREFS_NAME = "bettermic_dropbox_prefs"
    private const val KEY_LAST_URL = "lastDropboxUrl"

    fun sanitizeId(raw: String): String {
        val cleaned = raw.lowercase(Locale.US).replace(Regex("[^a-z0-9_-]"), "-")
        return cleaned.trim('-').ifEmpty { "pixel4" }.take(32)
    }

    // Used only as a local device label on dedicated offline recorder phones.
    @SuppressLint("HardwareIds")
    fun phoneId(context: Context): String {
        val androidId = runCatching {
            Settings.Secure.getString(context.contentResolver, Settings.Secure.ANDROID_ID)
        }.getOrNull().orEmpty()
        val suffix = if (androidId.length >= 6) androidId.takeLast(6) else "000000"
        val model = Build.MODEL.lowercase(Locale.US).replace(Regex("[^a-z0-9]"), "").take(8)
            .ifEmpty { "p4" }
        return sanitizeId("$model-$suffix")
    }

    fun lastDropboxUrl(context: Context): String? {
        val stored = context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
            .getString(KEY_LAST_URL, null)
            ?.trim()
        return if (stored.isNullOrEmpty()) null else stored
    }

    fun saveLastDropboxUrl(context: Context, url: String) {
        context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE).edit()
            .putString(KEY_LAST_URL, url.trim())
            .apply()
    }

    fun findDropboxUrl(
        context: Context,
        cancelled: AtomicBoolean = AtomicBoolean(false),
        port: Int = DEFAULT_PORT
    ): String? {
        val cached = lastDropboxUrl(context)
        if (cached != null && probeHealth(cached, timeoutMs = 600)) {
            return cached
        }

        val localIpv4 = localIpv4Bytes(context)
        val targets = buildList {
            add(InetAddress.getByName("255.255.255.255"))
            if (localIpv4 != null && localIpv4.size == 4) {
                val a = localIpv4[0].toInt() and 0xFF
                val b = localIpv4[1].toInt() and 0xFF
                val c = localIpv4[2].toInt() and 0xFF
                add(InetAddress.getByName("$a.$b.$c.255"))
            }
        }

        val udpUrl = discoverViaUdp(targets, port, timeoutMs = 800, cancelled = cancelled)
        if (udpUrl != null) {
            saveLastDropboxUrl(context, udpUrl)
            return udpUrl
        }

        if (localIpv4 != null && !cancelled.get()) {
            val scanUrl = scanSubnet(localIpv4, port, cancelled = cancelled, skipSelfHost = true)
            if (scanUrl != null) {
                saveLastDropboxUrl(context, scanUrl)
                return scanUrl
            }
        }

        if (!cancelled.get()) {
            val upstreamIpv4 = upstreamPrivateIpv4Bytes(localIpv4)
            if (upstreamIpv4 != null) {
                Log.i(TAG, "Checking upstream private LAN subnet for dropbox on port $port")
                val upstreamUrl =
                    scanSubnet(upstreamIpv4, port, cancelled = cancelled, skipSelfHost = false)
                if (upstreamUrl != null) {
                    saveLastDropboxUrl(context, upstreamUrl)
                    return upstreamUrl
                }
            }
        }

        return null
    }

    fun probeHealth(baseUrl: String, timeoutMs: Int = 600): Boolean {
        val conn = runCatching {
            URI("${baseUrl.trimEnd('/')}/health").toURL().openConnection() as HttpURLConnection
        }.getOrNull() ?: return false

        return try {
            conn.requestMethod = "GET"
            conn.connectTimeout = timeoutMs
            conn.readTimeout = timeoutMs
            if (conn.responseCode != 200) return false
            val body = conn.inputStream.bufferedReader(Charsets.UTF_8).use { it.readText() }
            body.contains(HEALTH_MARKER)
        } catch (_: Throwable) {
            false
        } finally {
            conn.disconnect()
        }
    }

    fun parseUdpReply(replyText: String, senderHost: String): String? {
        val trimmed = replyText.trim()
        if (!trimmed.startsWith(UDP_REPLY_PREFIX)) return null
        val port = trimmed.removePrefix(UDP_REPLY_PREFIX).trim().toIntOrNull() ?: return null
        if (port !in 1..65535) return null
        return "http://$senderHost:$port"
    }

    fun discoverViaUdp(
        targets: List<InetAddress>,
        port: Int,
        timeoutMs: Int = 800,
        cancelled: AtomicBoolean = AtomicBoolean(false)
    ): String? {
        val probeBytes = UDP_PROBE_MSG.toByteArray(Charsets.US_ASCII)
        return runCatching {
            DatagramSocket().use { socket ->
                socket.broadcast = true
                socket.soTimeout = 200
                for (target in targets) {
                    runCatching {
                        socket.send(DatagramPacket(probeBytes, probeBytes.size, target, port))
                    }
                }

                val deadline = System.currentTimeMillis() + timeoutMs
                val buf = ByteArray(256)
                while (System.currentTimeMillis() < deadline && !cancelled.get()) {
                    val pkt = DatagramPacket(buf, buf.size)
                    val gotPacket = runCatching {
                        socket.receive(pkt)
                        true
                    }.getOrDefault(false)
                    if (!gotPacket) continue

                    val replyText = String(pkt.data, pkt.offset, pkt.length, Charsets.US_ASCII)
                    val host = pkt.address?.hostAddress ?: continue
                    val candidate = parseUdpReply(replyText, host) ?: continue
                    if (probeHealth(candidate, timeoutMs = 500)) {
                        return@runCatching candidate
                    }
                }
                null
            }
        }.onFailure { err ->
            Log.d(TAG, "UDP discovery error: ${err.message}")
        }.getOrNull()
    }

    fun parseHopIpv4(pingOutput: String): String? {
        val match = Regex(
            """^From\s+(\d{1,3}(?:\.\d{1,3}){3})""",
            setOf(RegexOption.IGNORE_CASE, RegexOption.MULTILINE)
        )
            .find(pingOutput) ?: return null
        val ip = match.groupValues[1]
        val parts = ip.split('.')
        if (parts.size != 4) return null
        return if (parts.all { it.toIntOrNull() in 0..255 }) ip else null
    }

    fun scanSubnet(
        localIpv4: ByteArray,
        port: Int = DEFAULT_PORT,
        connectTimeoutMs: Int = 250,
        cancelled: AtomicBoolean = AtomicBoolean(false),
        skipSelfHost: Boolean = true
    ): String? {
        require(localIpv4.size == 4) { "Expected IPv4 address bytes" }
        val a = localIpv4[0].toInt() and 0xFF
        val b = localIpv4[1].toInt() and 0xFF
        val c = localIpv4[2].toInt() and 0xFF
        val selfHost = if (skipSelfHost) localIpv4[3].toInt() and 0xFF else -1

        val hosts = (1..254).filter { it != selfHost }
        val pool = Executors.newFixedThreadPool(32)
        val found = AtomicReference<String?>(null)
        val remaining = AtomicInteger(hosts.size)
        val finishLatch = CountDownLatch(1)

        try {
            for (host in hosts) {
                val ip = "$a.$b.$c.$host"
                pool.execute {
                    try {
                        if (found.get() != null || cancelled.get()) return@execute
                        val connected = runCatching {
                            Socket().use { sock ->
                                sock.connect(InetSocketAddress(ip, port), connectTimeoutMs)
                            }
                            true
                        }.getOrDefault(false)
                        if (connected && found.get() == null && !cancelled.get()) {
                            val url = "http://$ip:$port"
                            if (probeHealth(url, timeoutMs = 500) && found.compareAndSet(
                                    null,
                                    url
                                )
                            ) {
                                finishLatch.countDown()
                            }
                        }
                    } finally {
                        if (remaining.decrementAndGet() == 0) {
                            finishLatch.countDown()
                        }
                    }
                }
            }
            finishLatch.await(8, TimeUnit.SECONDS)
        } finally {
            pool.shutdownNow()
        }
        return found.get()
    }

    private fun localIpv4Bytes(context: Context): ByteArray? {
        val cm = context.getSystemService(ConnectivityManager::class.java)
        val active = cm?.activeNetwork
        val linkProps = if (active != null) cm.getLinkProperties(active) else null
        val fromLink = linkProps?.linkAddresses
            ?.map { it.address }
            ?.firstOrNull { it is Inet4Address && !it.isLoopbackAddress && it.isSiteLocalAddress }
        if (fromLink != null) return fromLink.address

        return runCatching {
            val ifaces = NetworkInterface.getNetworkInterfaces()
            while (ifaces.hasMoreElements()) {
                val iface = ifaces.nextElement()
                if (!iface.isUp || iface.isLoopback) continue
                val addrs = iface.inetAddresses
                while (addrs.hasMoreElements()) {
                    val addr = addrs.nextElement()
                    if (addr is Inet4Address && !addr.isLoopbackAddress && addr.isSiteLocalAddress) {
                        return@runCatching addr.address
                    }
                }
            }
            null
        }.getOrNull()
    }

    private fun upstreamPrivateIpv4Bytes(localIpv4: ByteArray?): ByteArray? {
        return runCatching {
            val proc =
                ProcessBuilder("/system/bin/ping", "-t", "2", "-c", "1", "-W", "1", "1.1.1.1")
                    .redirectErrorStream(true)
                    .start()
            val out = proc.inputStream.bufferedReader(Charsets.UTF_8).use { it.readText() }
            proc.waitFor(2, TimeUnit.SECONDS)
            proc.destroyForcibly()
            val ip = parseHopIpv4(out) ?: return@runCatching null
            val addr = InetAddress.getByName(ip)
            if (addr !is Inet4Address || addr.isLoopbackAddress || !addr.isSiteLocalAddress) {
                return@runCatching null
            }
            val bytes = addr.address
            if (localIpv4 != null &&
                localIpv4.size == 4 &&
                bytes[0] == localIpv4[0] &&
                bytes[1] == localIpv4[1] &&
                bytes[2] == localIpv4[2]
            ) {
                return@runCatching null
            }
            bytes
        }.getOrNull()
    }
}
