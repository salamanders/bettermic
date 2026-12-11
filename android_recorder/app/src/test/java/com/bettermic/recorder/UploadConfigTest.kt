package com.bettermic.recorder

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class UploadConfigTest {

    @Test
    fun parsesLocalAndFirebaseConfigsCleanly() {
        val localJson = """
            {
              "phoneId": "Wall Left #1!",
              "mode": "LOCAL_DROPBOX",
              "localDropboxUrl": "http://192.168.1.42:8080",
              "authToken": "secret123"
            }
        """.trimIndent()

        val localCfg = UploadConfig.parseJson(localJson, "fallback-1")
        assertEquals("wall-left--1", localCfg.phoneId)
        assertEquals(UploadConfig.Mode.LOCAL_DROPBOX, localCfg.mode)
        assertEquals("http://192.168.1.42:8080", localCfg.localDropboxUrl)
        assertTrue(localCfg.isConfigured())

        val fbJson = """
            {
              "mode": "FIREBASE",
              "firebaseBucket": "bettermic-theater.firebasestorage.app",
              "firebaseProjectId": "bettermic-theater"
            }
        """.trimIndent()
        val fbCfg = UploadConfig.parseJson(fbJson, "pixel4-abc123")
        assertEquals("pixel4-abc123", fbCfg.phoneId)
        assertEquals(UploadConfig.Mode.FIREBASE, fbCfg.mode)
        assertEquals("bettermic-theater.firebasestorage.app", fbCfg.firebaseBucket)
        assertTrue(fbCfg.isConfigured())

        val emptyFb = UploadConfig(phoneId = "p1", mode = UploadConfig.Mode.FIREBASE, firebaseBucket = "")
        assertFalse(emptyFb.isConfigured())
    }
}
