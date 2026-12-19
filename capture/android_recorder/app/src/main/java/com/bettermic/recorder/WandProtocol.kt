package com.bettermic.recorder

import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.sin

/**
 * Pure Kotlin optical-acoustic Calibration Wand protocol helpers (T1).
 *
 * Uses a default 12 s dark AE settle phase before strobing because Pixel 4
 * -2.0 EV locked 4 fps capture takes ~12 s (~48 frames) to stabilize.
 */
object WandProtocol {
    const val DEFAULT_SETTLE_SEC = 12
    const val DEFAULT_SYMBOL_MS = 500L
    const val DEFAULT_PULSE_COUNT = 32
    const val MIN_SYMBOL_MS = 250L
    const val MAX_SYMBOL_MS = 5_000L

    /** High-contrast 8-symbol preamble for unambiguous optical sync lock. */
    val SYNC_PREAMBLE: List<Boolean> = listOf(true, false, true, false, true, true, false, false)

    data class StrobeEvent(
        val index: Int,
        val startOffsetMs: Long,
        val endOffsetMs: Long,
        val isWhite: Boolean,
        val phase: String,
        val codeValue: Int
    )

    fun toGrayCode(n: Int): Int = n xor (n ushr 1)

    fun clampSymbolMs(rawMs: Long): Long = rawMs.coerceIn(MIN_SYMBOL_MS, MAX_SYMBOL_MS)

    fun clampSettleSec(rawSec: Int): Int = rawSec.coerceIn(0, 60)

    fun clampPulseCount(rawCount: Int): Int = rawCount.coerceIn(1, 512)

    /**
     * Build a deterministic strobe schedule:
     * 1. Dark AE settle (`settleSec` seconds of OLED black)
     * 2. 8-symbol sync preamble
     * 3. `pulseCount` alternating strobe flashes carrying a 4-bit Gray-code brightness/marker tag
     *    (pure white vs OLED black for maximum wall-bounce and direct-camera SNR).
     */
    fun buildSchedule(
        settleSec: Int = DEFAULT_SETTLE_SEC,
        symbolMs: Long = DEFAULT_SYMBOL_MS,
        pulseCount: Int = DEFAULT_PULSE_COUNT
    ): List<StrobeEvent> {
        val safeSettleMs = clampSettleSec(settleSec) * 1000L
        val safeSymbolMs = clampSymbolMs(symbolMs)
        val safePulses = clampPulseCount(pulseCount)
        val events = mutableListOf<StrobeEvent>()
        var cursorMs = 0L
        var idx = 0

        if (safeSettleMs > 0L) {
            events.add(
                StrobeEvent(
                    index = idx++,
                    startOffsetMs = cursorMs,
                    endOffsetMs = cursorMs + safeSettleMs,
                    isWhite = false,
                    phase = "ae_settle",
                    codeValue = 0
                )
            )
            cursorMs += safeSettleMs
        }

        for ((pIdx, isWhite) in SYNC_PREAMBLE.withIndex()) {
            events.add(
                StrobeEvent(
                    index = idx++,
                    startOffsetMs = cursorMs,
                    endOffsetMs = cursorMs + safeSymbolMs,
                    isWhite = isWhite,
                    phase = "preamble",
                    codeValue = pIdx
                )
            )
            cursorMs += safeSymbolMs
        }

        for (p in 0 until safePulses) {
            val gray = toGrayCode(p and 0x0F)
            val isWhite = (p % 2 == 0)
            events.add(
                StrobeEvent(
                    index = idx++,
                    startOffsetMs = cursorMs,
                    endOffsetMs = cursorMs + safeSymbolMs,
                    isWhite = isWhite,
                    phase = "strobe",
                    codeValue = gray
                )
            )
            cursorMs += safeSymbolMs
        }

        // End cleanly on OLED black
        events.add(
            StrobeEvent(
                index = idx,
                startOffsetMs = cursorMs,
                endOffsetMs = cursorMs + safeSymbolMs,
                isWhite = false,
                phase = "tail",
                codeValue = 0
            )
        )
        return events
    }

    /**
     * Synthesize a cosine-tapered real Zadoff-Chu burst (16-bit PCM) for optional
     * acoustic + optical dual-modality calibration playback on the Wand speaker.
     */
    fun generateZadoffChuPcm16(
        numSamples: Int = 7199,
        sampleRateHz: Int = 48_000,
        root: Int = 7,
        peakAmplitude: Double = 0.75
    ): ShortArray {
        val out = ShortArray(numSamples)
        if (numSamples <= 0 || sampleRateHz <= 0) return out
        val fadeSamples = (sampleRateHz * 0.010).toInt().coerceIn(1, numSamples / 4)
        val safePeak = peakAmplitude.coerceIn(0.0, 0.95)
        val nDouble = numSamples.toDouble()
        for (i in 0 until numSamples) {
            val phase = -PI * root * i * (i + 1.0) / nDouble
            val raw = cos(phase)
            val env = when {
                i < fadeSamples -> 0.5 * (1.0 - cos(PI * i / fadeSamples))
                i >= numSamples - fadeSamples -> 0.5 * (1.0 + cos(PI * (i - (numSamples - fadeSamples)) / fadeSamples))
                else -> 1.0
            }
            // Mild sin mix avoids DC bias at odd prime lengths while keeping flat spectrum
            val sample = (raw * 0.92 + sin(phase) * 0.08) * env * safePeak
            out[i] = (sample * Short.MAX_VALUE).toInt().coerceIn(Short.MIN_VALUE.toInt(), Short.MAX_VALUE.toInt()).toShort()
        }
        return out
    }
}
