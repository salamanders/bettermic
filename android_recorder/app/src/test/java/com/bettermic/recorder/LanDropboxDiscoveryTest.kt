package com.bettermic.recorder

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.net.DatagramPacket
import java.net.DatagramSocket
import java.net.InetAddress
import java.net.ServerSocket

class LanDropboxDiscoveryTest {

    @Test
    fun sanitizesPhoneIdsCleanly() {
        assertEquals("wall-left--1", LanDropboxDiscovery.sanitizeId("Wall Left #1!"))
        assertEquals("pixel4", LanDropboxDiscovery.sanitizeId("   "))
    }

    @Test
    fun parsesUpstreamHopIpv4FromPingOutput() {
        assertEquals(
            "10.0.0.1",
            LanDropboxDiscovery.parseHopIpv4("From 10.0.0.1: icmp_seq=1 Time to live exceeded")
        )
        assertEquals(
            "192.168.1.1",
            LanDropboxDiscovery.parseHopIpv4("From 192.168.1.1 icmp_seq=1")
        )
        assertNull(LanDropboxDiscovery.parseHopIpv4("From 999.0.0.1: icmp_seq=1"))
        assertNull(LanDropboxDiscovery.parseHopIpv4("64 bytes from 1.1.1.1: icmp_seq=1"))
    }

    @Test
    fun parsesUdpDiscoveryReplies() {
        assertEquals(
            "http://192.168.1.50:47821",
            LanDropboxDiscovery.parseUdpReply("BETTERMIC_DROPBOX_V1 47821\n", "192.168.1.50")
        )
        assertNull(LanDropboxDiscovery.parseUdpReply("OTHER_SERVICE 47821", "192.168.1.50"))
        assertNull(LanDropboxDiscovery.parseUdpReply("BETTERMIC_DROPBOX_V1 99999", "192.168.1.50"))
    }

    @Test
    fun verifiesHealthEndpointOverLoopback() {
        val loopback = InetAddress.getLoopbackAddress()
        ServerSocket(0, 1, loopback).use { server ->
            val thread = Thread {
                server.accept().use { sock ->
                    sock.getInputStream().bufferedReader().readLine()
                    val body = """{"service":"bettermic-dropbox","version":1}"""
                    val resp =
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: ${body.length}\r\n\r\n$body"
                    sock.getOutputStream().write(resp.toByteArray(Charsets.UTF_8))
                }
            }.apply {
                isDaemon = true
                start()
            }

            assertTrue(
                LanDropboxDiscovery.probeHealth(
                    "http://127.0.0.1:${server.localPort}",
                    timeoutMs = 1_000
                )
            )
            thread.join(1_000)
        }

        ServerSocket(0, 1, loopback).use { server ->
            val thread = Thread {
                server.accept().use { sock ->
                    sock.getInputStream().bufferedReader().readLine()
                    val body = "not bettermic"
                    val resp = "HTTP/1.1 200 OK\r\nContent-Length: ${body.length}\r\n\r\n$body"
                    sock.getOutputStream().write(resp.toByteArray(Charsets.UTF_8))
                }
            }.apply {
                isDaemon = true
                start()
            }

            assertFalse(
                LanDropboxDiscovery.probeHealth(
                    "http://127.0.0.1:${server.localPort}",
                    timeoutMs = 1_000
                )
            )
            thread.join(1_000)
        }
    }

    @Test
    fun discoversDropboxViaUdpAndVerifiesHealth() {
        val loopback = InetAddress.getLoopbackAddress()
        ServerSocket(0, 2, loopback).use { httpServer ->
            DatagramSocket(0, loopback).use { udpServer ->
                val httpPort = httpServer.localPort
                val udpPort = udpServer.localPort

                val httpThread = Thread {
                    httpServer.accept().use { sock ->
                        sock.getInputStream().bufferedReader().readLine()
                        val body = """{"service":"bettermic-dropbox","version":1}"""
                        val resp =
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: ${body.length}\r\n\r\n$body"
                        sock.getOutputStream().write(resp.toByteArray(Charsets.UTF_8))
                    }
                }.apply {
                    isDaemon = true
                    start()
                }

                val udpThread = Thread {
                    val buf = ByteArray(256)
                    val req = DatagramPacket(buf, buf.size)
                    udpServer.receive(req)
                    val msg = String(req.data, req.offset, req.length, Charsets.US_ASCII)
                    if (msg == LanDropboxDiscovery.UDP_PROBE_MSG) {
                        val reply =
                            "${LanDropboxDiscovery.UDP_REPLY_PREFIX}$httpPort".toByteArray(Charsets.US_ASCII)
                        udpServer.send(DatagramPacket(reply, reply.size, req.address, req.port))
                    }
                }.apply {
                    isDaemon = true
                    start()
                }

                val discovered = LanDropboxDiscovery.discoverViaUdp(
                    targets = listOf(loopback),
                    port = udpPort,
                    timeoutMs = 1_000
                )
                assertEquals("http://127.0.0.1:$httpPort", discovered)
                udpThread.join(1_000)
                httpThread.join(1_000)
            }
        }
    }
}
