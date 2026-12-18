package com.bettermic.recorder

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs

class WandProtocolTest {
    @Test
    fun buildScheduleIncludesDefault12sAeSettleAndPreamble() {
        val sched = WandProtocol.buildSchedule(settleSec = 12, symbolMs = 500L, pulseCount = 4)
        assertEquals("ae_settle", sched.first().phase)
        assertEquals(0L, sched.first().startOffsetMs)
        assertEquals(12_000L, sched.first().endOffsetMs)
        assertFalse(sched.first().isWhite)

        val preamble = sched.filter { it.phase == "preamble" }
        assertEquals(WandProtocol.SYNC_PREAMBLE.size, preamble.size)
        assertEquals(WandProtocol.SYNC_PREAMBLE, preamble.map { it.isWhite })

        val strobes = sched.filter { it.phase == "strobe" }
        assertEquals(4, strobes.size)
        assertEquals("tail", sched.last().phase)
        assertFalse(sched.last().isWhite)
    }

    @Test
    fun grayCodeAdjacentValuesDifferByOneBit() {
        for (i in 0 until 15) {
            val diff = WandProtocol.toGrayCode(i) xor WandProtocol.toGrayCode(i + 1)
            assertEquals(1, Integer.bitCount(diff))
        }
    }

    @Test
    fun clampBoundsRejectExtremeParameters() {
        assertEquals(WandProtocol.MIN_SYMBOL_MS, WandProtocol.clampSymbolMs(10L))
        assertEquals(WandProtocol.MAX_SYMBOL_MS, WandProtocol.clampSymbolMs(99_999L))
        assertEquals(0, WandProtocol.clampSettleSec(-5))
        assertEquals(60, WandProtocol.clampSettleSec(999))
    }

    @Test
    fun zadoffChuBurstIsBoundedAndTapered() {
        val pcm = WandProtocol.generateZadoffChuPcm16(numSamples = 7199, sampleRateHz = 48_000, peakAmplitude = 0.75)
        assertEquals(7199, pcm.size)
        assertTrue(abs(pcm.first().toInt()) < 50)
        assertTrue(abs(pcm.last().toInt()) < 50)
        val maxAbs = pcm.maxOf { abs(it.toInt()) }
        assertTrue("Expected non-trivial signal, got $maxAbs", maxAbs > 10_000)
        assertTrue("Expected peak below clip, got $maxAbs", maxAbs <= (0.76 * Short.MAX_VALUE).toInt())
    }
}
