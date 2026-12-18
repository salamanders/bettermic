package com.bettermic.recorder

import android.content.Context
import android.net.ConnectivityManager
import android.net.NetworkCapabilities
import android.os.BatteryManager
import android.provider.Settings
import java.io.File
import java.nio.file.Files
import java.nio.file.StandardCopyOption

const val DEFAULT_CHUNK_DURATION_MS = 30L * 60L * 1_000L

fun Context.readBatteryPct(): Int =
    getSystemService(BatteryManager::class.java)
        ?.getIntProperty(BatteryManager.BATTERY_PROPERTY_CAPACITY)
        ?.takeIf { it in 0..100 }
        ?: -1

fun Context.isAirplaneModeOn(): Boolean =
    Settings.Global.getInt(contentResolver, Settings.Global.AIRPLANE_MODE_ON, 0) != 0

fun Context.hasUnmeteredWifi(): Boolean {
    val cm = getSystemService(ConnectivityManager::class.java) ?: return false
    val active = cm.activeNetwork ?: return false
    val caps = cm.getNetworkCapabilities(active) ?: return false
    return caps.hasTransport(NetworkCapabilities.TRANSPORT_WIFI) &&
            caps.hasCapability(NetworkCapabilities.NET_CAPABILITY_NOT_METERED)
}

fun moveFileAtomically(source: File, target: File) {
    Files.move(
        source.toPath(),
        target.toPath(),
        StandardCopyOption.REPLACE_EXISTING,
        StandardCopyOption.ATOMIC_MOVE
    )
}
