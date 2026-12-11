package com.bettermic.recorder

import android.content.Context
import android.os.Build
import android.provider.Settings
import org.json.JSONObject
import java.io.File

/**
 * Stores upload target settings (Home Laptop Wi-Fi Dropbox OR Firebase Cloud Storage + Firestore).
 *
 * Reads an optional ADB-pushed JSON file at <externalFilesDir>/upload_config.json so an operator
 * can configure all 20 Pixel 4 phones in one shot via deploy_fleet.sh without typing on 20 screens.
 */
data class UploadConfig(
    val phoneId: String,
    val mode: Mode = Mode.LOCAL_DROPBOX,
    val localDropboxUrl: String = DEFAULT_LOCAL_URL,
    val firebaseBucket: String = "",
    val firebaseProjectId: String = "",
    val authToken: String = ""
) {
    enum class Mode {
        LOCAL_DROPBOX,
        FIREBASE
    }

    fun isConfigured(): Boolean = when (mode) {
        Mode.LOCAL_DROPBOX -> localDropboxUrl.trim().startsWith("http://") || localDropboxUrl.trim().startsWith("https://")
        Mode.FIREBASE -> firebaseBucket.trim().isNotEmpty()
    }

    fun summaryText(): String = when (mode) {
        Mode.LOCAL_DROPBOX -> "Auto-upload target: Home Wi-Fi Dropbox (${localDropboxUrl.trim()})"
        Mode.FIREBASE -> "Auto-upload target: Firebase Storage (${firebaseBucket.trim()})" +
            if (firebaseProjectId.isNotBlank()) " + Firestore ($firebaseProjectId)" else ""
    }

    fun toJsonString(): String = JSONObject().apply {
        put("phoneId", phoneId)
        put("mode", mode.name)
        put("localDropboxUrl", localDropboxUrl.trim())
        put("firebaseBucket", firebaseBucket.trim())
        put("firebaseProjectId", firebaseProjectId.trim())
        put("authToken", authToken.trim())
    }.toString(2)

    companion object {
        const val DEFAULT_LOCAL_URL = "http://bettermic.local:8080"
        const val CONFIG_FILENAME = "upload_config.json"
        private const val PREFS_NAME = "bettermic_upload_prefs"

        fun parseJson(jsonText: String, fallbackPhoneId: String): UploadConfig {
            val obj = JSONObject(jsonText)
            val modeStr = obj.optString("mode", Mode.LOCAL_DROPBOX.name).uppercase()
            val mode = runCatching { Mode.valueOf(modeStr) }.getOrDefault(Mode.LOCAL_DROPBOX)
            val phoneId = obj.optString("phoneId", "").trim().ifEmpty { fallbackPhoneId }
            return UploadConfig(
                phoneId = sanitizeId(phoneId),
                mode = mode,
                localDropboxUrl = obj.optString("localDropboxUrl", DEFAULT_LOCAL_URL).trim(),
                firebaseBucket = obj.optString("firebaseBucket", "").trim(),
                firebaseProjectId = obj.optString("firebaseProjectId", "").trim(),
                authToken = obj.optString("authToken", "").trim()
            )
        }

        fun sanitizeId(raw: String): String {
            val cleaned = raw.lowercase().replace(Regex("[^a-z0-9_-]"), "-")
            return cleaned.trim('-').ifEmpty { "pixel4" }.take(32)
        }

        fun defaultPhoneId(context: Context): String {
            val androidId = runCatching {
                Settings.Secure.getString(context.contentResolver, Settings.Secure.ANDROID_ID)
            }.getOrNull().orEmpty()
            val suffix = if (androidId.length >= 6) androidId.takeLast(6) else "000000"
            val model = Build.MODEL.lowercase().replace(Regex("[^a-z0-9]"), "").take(8).ifEmpty { "p4" }
            return sanitizeId("$model-$suffix")
        }

        fun load(context: Context): UploadConfig {
            val fallbackId = defaultPhoneId(context)
            // 1. Check ADB-pushed file first if newer than prefs or prefs unset
            val extFile = File(context.getExternalFilesDir(null), CONFIG_FILENAME)
            val prefs = context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
            val prefsSavedAt = prefs.getLong("savedAtMs", 0L)

            if (extFile.exists() && extFile.lastModified() > prefsSavedAt) {
                runCatching {
                    val parsed = parseJson(extFile.readText(), fallbackId)
                    save(context, parsed, writeExternalFile = false)
                    return parsed
                }
            }

            if (prefs.contains("mode")) {
                val mode = runCatching {
                    Mode.valueOf(prefs.getString("mode", Mode.LOCAL_DROPBOX.name)!!)
                }.getOrDefault(Mode.LOCAL_DROPBOX)
                return UploadConfig(
                    phoneId = sanitizeId(prefs.getString("phoneId", fallbackId) ?: fallbackId),
                    mode = mode,
                    localDropboxUrl = prefs.getString("localDropboxUrl", DEFAULT_LOCAL_URL) ?: DEFAULT_LOCAL_URL,
                    firebaseBucket = prefs.getString("firebaseBucket", "") ?: "",
                    firebaseProjectId = prefs.getString("firebaseProjectId", "") ?: "",
                    authToken = prefs.getString("authToken", "") ?: ""
                )
            }

            return UploadConfig(phoneId = fallbackId)
        }

        fun save(context: Context, config: UploadConfig, writeExternalFile: Boolean = true) {
            val now = System.currentTimeMillis()
            context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE).edit()
                .putString("phoneId", sanitizeId(config.phoneId))
                .putString("mode", config.mode.name)
                .putString("localDropboxUrl", config.localDropboxUrl.trim())
                .putString("firebaseBucket", config.firebaseBucket.trim())
                .putString("firebaseProjectId", config.firebaseProjectId.trim())
                .putString("authToken", config.authToken.trim())
                .putLong("savedAtMs", now)
                .apply()

            if (writeExternalFile) {
                runCatching {
                    val extFile = File(context.getExternalFilesDir(null), CONFIG_FILENAME)
                    extFile.writeText(config.toJsonString())
                }
            }
        }
    }
}
