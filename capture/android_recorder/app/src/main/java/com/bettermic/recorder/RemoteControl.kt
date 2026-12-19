package com.bettermic.recorder

import java.util.Locale

enum class RemoteAction {
    START,
    STOP,
    SYNC_NOW,
    PLAY_PROBE,
    STOP_PROBE
}

/**
 * Pure parsing and sanitization helpers for ADB / remote-control intents into [MainActivity].
 */
object RemoteControl {
    const val EXTRA_ACTION = "action"
    const val EXTRA_RECORD_VIDEO = RecorderForegroundService.EXTRA_RECORD_VIDEO
    const val EXTRA_SESSION_ID = RecorderForegroundService.EXTRA_SESSION_ID
    const val EXTRA_DROPBOX_URL = "dropbox_url"
    const val EXTRA_PROBE_PATH = "probe_path"

    private const val MAX_SESSION_ID_LEN = 96
    private val UNSAFE_SESSION_CHARS = Regex("[^a-zA-Z0-9._-]")

    fun parseAction(raw: String?): RemoteAction? {
        return when (raw?.trim()?.lowercase(Locale.US)) {
            "start" -> RemoteAction.START
            "stop" -> RemoteAction.STOP
            "sync_now", "sync" -> RemoteAction.SYNC_NOW
            "play_probe" -> RemoteAction.PLAY_PROBE
            "stop_probe" -> RemoteAction.STOP_PROBE
            else -> null
        }
    }

    fun sanitizeSessionId(raw: String?): String? {
        val trimmed = raw?.trim() ?: return null
        if (trimmed.isEmpty()) return null
        val cleaned = trimmed
            .replace(UNSAFE_SESSION_CHARS, "-")
            .trim('.', '-', '_')
            .take(MAX_SESSION_ID_LEN)
            .trim('.', '-', '_')
        if (cleaned.isEmpty() || cleaned == "." || cleaned == "..") return null
        return cleaned
    }

    fun resolveSessionId(
        requestedSessionId: String?,
        phoneId: String,
        timestamp: String
    ): String = sanitizeSessionId(requestedSessionId) ?: "${timestamp}_$phoneId"

    fun parseBooleanValue(raw: Any?): Boolean? {
        return when (raw) {
            is Boolean -> raw
            is Number -> raw.toInt() != 0
            is String -> when (raw.trim().lowercase(Locale.US)) {
                "1", "true", "yes", "on" -> true
                "0", "false", "no", "off" -> false
                else -> null
            }

            else -> null
        }
    }
}
