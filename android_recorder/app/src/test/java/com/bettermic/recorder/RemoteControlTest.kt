package com.bettermic.recorder

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class RemoteControlTest {

    @Test
    fun parsesSupportedRemoteActionsCaseInsensitively() {
        assertEquals(RemoteAction.START, RemoteControl.parseAction("start"))
        assertEquals(RemoteAction.START, RemoteControl.parseAction(" START "))
        assertEquals(RemoteAction.STOP, RemoteControl.parseAction("stop"))
        assertEquals(RemoteAction.SYNC_NOW, RemoteControl.parseAction("sync_now"))
        assertEquals(RemoteAction.SYNC_NOW, RemoteControl.parseAction("SYNC"))
        assertEquals(RemoteAction.PLAY_PROBE, RemoteControl.parseAction("play_probe"))
        assertEquals(RemoteAction.STOP_PROBE, RemoteControl.parseAction("stop_probe"))
        assertNull(RemoteControl.parseAction(null))
        assertNull(RemoteControl.parseAction(""))
        assertNull(RemoteControl.parseAction("unknown"))
    }

    @Test
    fun sanitizesAndResolvesSessionIdsSafely() {
        assertEquals(
            "20261217_190000_lr4m_v1",
            RemoteControl.resolveSessionId(
                requestedSessionId = "20261217_190000_lr4m_v1",
                phoneId = "pixel4-abc123",
                timestamp = "20261217_190001"
            )
        )
        assertEquals(
            "20261217_190001_pixel4-abc123",
            RemoteControl.resolveSessionId(
                requestedSessionId = "  ",
                phoneId = "pixel4-abc123",
                timestamp = "20261217_190001"
            )
        )
        assertEquals(
            "shared-room-1",
            RemoteControl.sanitizeSessionId("../shared/room 1/")
        )
        assertNull(RemoteControl.sanitizeSessionId(".."))
        assertNull(RemoteControl.sanitizeSessionId("///"))
    }

    @Test
    fun parsesBooleanExtrasFromMultipleTypes() {
        assertTrue(RemoteControl.parseBooleanValue(true) == true)
        assertFalse(RemoteControl.parseBooleanValue(false) == true)
        assertEquals(true, RemoteControl.parseBooleanValue("true"))
        assertEquals(true, RemoteControl.parseBooleanValue("1"))
        assertEquals(false, RemoteControl.parseBooleanValue("false"))
        assertEquals(false, RemoteControl.parseBooleanValue("0"))
        assertEquals(true, RemoteControl.parseBooleanValue(1))
        assertEquals(false, RemoteControl.parseBooleanValue(0))
        assertNull(RemoteControl.parseBooleanValue("maybe"))
        assertNull(RemoteControl.parseBooleanValue(null))
    }
}
