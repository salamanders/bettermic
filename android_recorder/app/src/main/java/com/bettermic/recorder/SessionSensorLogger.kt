package com.bettermic.recorder

import android.content.Context
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.os.Handler
import android.os.HandlerThread
import android.os.SystemClock
import android.util.Log
import java.io.BufferedWriter
import java.io.File
import java.util.Locale
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.atan2
import kotlin.math.sqrt

/**
 * Low-power recording sensor logger for offline array orientation & show-cue alignment.
 *
 * Captures:
 * - Startup 3-second average gravity + magnetometer vector -> gravity orientation & compass heading
 *   (magnetometer unregisters automatically after ~3 s so it uses zero battery during the show).
 * - Batched accelerometer (5 Hz, 5 s FIFO batching) -> logs jolt/bump spikes and >=5 deg tilt slips.
 * - Event-driven ambient light (2 Hz) -> logs house-lights-down, blackouts, and intermission transitions.
 */
class SessionSensorLogger(
    context: Context,
    private val sessionDir: File
) : SensorEventListener {

    class Result(
        val gravityMps2: FloatArray? = null,
        val magneticFieldUt: FloatArray? = null,
        val topHeadingDeg: Double? = null,
        val screenHeadingDeg: Double? = null,
        val startLux: Float? = null,
        val bumpCount: Int = 0,
        val maxTiltDeltaDeg: Double = 0.0
    )

    data class CompassHeadings(
        val topHeadingDeg: Double?,
        val screenHeadingDeg: Double?
    )

    private val sensorManager = context.getSystemService(SensorManager::class.java)
    private val accelSensor = sensorManager.getDefaultSensor(Sensor.TYPE_ACCELEROMETER)
    private val magSensor = sensorManager.getDefaultSensor(Sensor.TYPE_MAGNETIC_FIELD)
    private val lightSensor = sensorManager.getDefaultSensor(Sensor.TYPE_LIGHT)

    private val lock = Any()
    private var sensorThread: HandlerThread? = null
    private var csvWriter: BufferedWriter? = null
    private var running = false

    private val magSum = FloatArray(3)
    private var magCount = 0
    private var magRegistered = false

    private val accelStartSum = FloatArray(3)
    private var accelStartCount = 0
    private var startGravity: FloatArray? = null
    private var filteredGravity: FloatArray? = null
    private var lastLoggedTiltGravity: FloatArray? = null

    private var latestLux: Float? = null
    private var lastLoggedLux: Float? = null
    private var startLux: Float? = null

    private var bumpCount = 0
    private var maxTiltDeltaDeg = 0.0
    private var lastJoltLogMs = 0L
    private var lastPeriodicLogMs = 0L
    private var lastLightLogMs = 0L
    private var startEventWritten = false

    fun start() {
        synchronized(lock) {
            if (running) return
            running = true
            runCatching {
                csvWriter = File(sessionDir, "sensors.csv").bufferedWriter().apply {
                    write("boottime_ns,wall_time_ms,event,lux,gx,gy,gz,tilt_delta_deg,jolt_mps2\n")
                    flush()
                }
            }.onFailure {
                Log.w(TAG, "Failed to open sensors.csv", it)
            }
            val thread = HandlerThread("BetterMicSensors").apply { start() }
            val handler = Handler(thread.looper)
            sensorThread = thread

            if (magSensor != null) {
                magRegistered = sensorManager.registerListener(
                    this,
                    magSensor,
                    MAG_PERIOD_US,
                    handler
                )
            }
            if (accelSensor != null) {
                sensorManager.registerListener(
                    this,
                    accelSensor,
                    ACCEL_PERIOD_US,
                    ACCEL_BATCH_LATENCY_US,
                    handler
                )
            }
            if (lightSensor != null) {
                sensorManager.registerListener(
                    this,
                    lightSensor,
                    LIGHT_PERIOD_US,
                    handler
                )
            }
        }
    }

    override fun onSensorChanged(event: SensorEvent) {
        val eventMs = event.timestamp / 1_000_000L
        synchronized(lock) {
            if (!running) return
            when (event.sensor.type) {
                Sensor.TYPE_MAGNETIC_FIELD -> handleMagnetometer(event.values)
                Sensor.TYPE_ACCELEROMETER -> handleAccelerometer(
                    event.values,
                    event.timestamp,
                    eventMs
                )

                Sensor.TYPE_LIGHT -> handleLight(event.values[0], event.timestamp, eventMs)
            }
        }
    }

    override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) = Unit

    fun stop(): Result {
        val thread: HandlerThread?
        synchronized(lock) {
            if (running) {
                running = false
                sensorManager.unregisterListener(this)
                magRegistered = false
            }
            thread = sensorThread
            sensorThread = null
        }

        thread?.quitSafely()
        runCatching { thread?.join(1_000L) }

        synchronized(lock) {
            val grav = snapshotStartGravity()
            val mag = if (magCount > 0) {
                floatArrayOf(magSum[0] / magCount, magSum[1] / magCount, magSum[2] / magCount)
            } else {
                null
            }
            val currentGrav = filteredGravity ?: grav
            val stopTilt = if (grav != null && currentGrav != null) {
                angleBetweenVectorsDeg(grav, currentGrav)
            } else {
                0.0
            }
            writeRow(
                bootNs = SystemClock.elapsedRealtimeNanos(),
                wallMs = System.currentTimeMillis(),
                eventName = "stop",
                lux = latestLux,
                g = currentGrav,
                tiltDeltaDeg = stopTilt,
                joltMps2 = null
            )
            runCatching {
                csvWriter?.flush()
                csvWriter?.close()
            }
            csvWriter = null

            val headings = if (grav != null && mag != null) {
                computeCompassHeadings(grav, mag)
            } else {
                CompassHeadings(null, null)
            }
            return Result(
                gravityMps2 = grav,
                magneticFieldUt = mag,
                topHeadingDeg = headings.topHeadingDeg,
                screenHeadingDeg = headings.screenHeadingDeg,
                startLux = startLux,
                bumpCount = bumpCount,
                maxTiltDeltaDeg = maxTiltDeltaDeg
            )
        }
    }

    private fun handleMagnetometer(values: FloatArray) {
        if (magCount < STARTUP_MAG_SAMPLES) {
            magSum[0] += values[0]
            magSum[1] += values[1]
            magSum[2] += values[2]
            magCount++
        }
        if (magCount >= STARTUP_MAG_SAMPLES && magRegistered) {
            sensorManager.unregisterListener(this, magSensor)
            magRegistered = false
        }
    }

    private fun handleAccelerometer(values: FloatArray, bootNs: Long, nowMs: Long) {
        if (accelStartCount < STARTUP_ACCEL_SAMPLES) {
            accelStartSum[0] += values[0]
            accelStartSum[1] += values[1]
            accelStartSum[2] += values[2]
            accelStartCount++
            if (accelStartCount == STARTUP_ACCEL_SAMPLES) {
                val avg = floatArrayOf(
                    accelStartSum[0] / accelStartCount,
                    accelStartSum[1] / accelStartCount,
                    accelStartSum[2] / accelStartCount
                )
                startGravity = avg
                lastLoggedTiltGravity = avg.copyOf()
                lastPeriodicLogMs = nowMs
                if (!startEventWritten) {
                    startEventWritten = true
                    writeRow(bootNs, System.currentTimeMillis(), "start", latestLux, avg, 0.0, null)
                }
            }
        }

        val prevFilt = filteredGravity
        val filt = if (prevFilt == null) {
            floatArrayOf(values[0], values[1], values[2])
        } else {
            floatArrayOf(
                GRAVITY_ALPHA * prevFilt[0] + (1f - GRAVITY_ALPHA) * values[0],
                GRAVITY_ALPHA * prevFilt[1] + (1f - GRAVITY_ALPHA) * values[1],
                GRAVITY_ALPHA * prevFilt[2] + (1f - GRAVITY_ALPHA) * values[2]
            )
        }
        filteredGravity = filt

        val dx = values[0] - filt[0]
        val dy = values[1] - filt[1]
        val dz = values[2] - filt[2]
        val jolt = sqrt((dx * dx + dy * dy + dz * dz).toDouble())

        val baseGrav = startGravity ?: return
        val tiltFromStart = angleBetweenVectorsDeg(baseGrav, filt)
        if (tiltFromStart > maxTiltDeltaDeg) {
            maxTiltDeltaDeg = tiltFromStart
        }

        val wallMs = System.currentTimeMillis()
        if (jolt >= JOLT_THRESHOLD_MPS2 && nowMs - lastJoltLogMs >= JOLT_COOLDOWN_MS) {
            bumpCount++
            lastJoltLogMs = nowMs
            writeRow(bootNs, wallMs, "jolt", latestLux, filt, tiltFromStart, jolt)
        }

        val refTilt = lastLoggedTiltGravity
        if (refTilt != null && angleBetweenVectorsDeg(refTilt, filt) >= TILT_LOG_THRESHOLD_DEG) {
            lastLoggedTiltGravity = filt.copyOf()
            writeRow(bootNs, wallMs, "tilt", latestLux, filt, tiltFromStart, jolt)
        }

        if (nowMs - lastPeriodicLogMs >= PERIODIC_LOG_INTERVAL_MS) {
            lastPeriodicLogMs = nowMs
            writeRow(bootNs, wallMs, "periodic", latestLux, filt, tiltFromStart, null)
        }
    }

    private fun handleLight(lux: Float, bootNs: Long, nowMs: Long) {
        latestLux = lux
        if (startLux == null) {
            startLux = lux
        }
        if (isSignificantLightChange(lastLoggedLux, lux) &&
            (lastLightLogMs == 0L || nowMs - lastLightLogMs >= LIGHT_COOLDOWN_MS)
        ) {
            lastLoggedLux = lux
            lastLightLogMs = nowMs
            writeRow(bootNs, System.currentTimeMillis(), "light", lux, filteredGravity, null, null)
        }
    }

    private fun snapshotStartGravity(): FloatArray? {
        startGravity?.let { return it }
        if (accelStartCount <= 0) return null
        return floatArrayOf(
            accelStartSum[0] / accelStartCount,
            accelStartSum[1] / accelStartCount,
            accelStartSum[2] / accelStartCount
        )
    }

    private fun writeRow(
        bootNs: Long,
        wallMs: Long,
        eventName: String,
        lux: Float?,
        g: FloatArray?,
        tiltDeltaDeg: Double?,
        joltMps2: Double?
    ) {
        val w = csvWriter ?: return
        val luxStr = lux?.let { "%.1f".format(Locale.US, it) }.orEmpty()
        val gxStr = g?.let { "%.3f".format(Locale.US, it[0]) }.orEmpty()
        val gyStr = g?.let { "%.3f".format(Locale.US, it[1]) }.orEmpty()
        val gzStr = g?.let { "%.3f".format(Locale.US, it[2]) }.orEmpty()
        val tiltStr = tiltDeltaDeg?.let { "%.2f".format(Locale.US, it) }.orEmpty()
        val joltStr = joltMps2?.let { "%.2f".format(Locale.US, it) }.orEmpty()
        runCatching {
            w.write("$bootNs,$wallMs,$eventName,$luxStr,$gxStr,$gyStr,$gzStr,$tiltStr,$joltStr\n")
            if (eventName != "periodic") {
                w.flush()
            }
        }.onFailure {
            Log.w(TAG, "Failed to write sensors.csv row ($eventName)", it)
        }
    }

    companion object {
        private const val TAG = "SessionSensorLogger"
        private const val STARTUP_ACCEL_SAMPLES = 15 // ~3 s at 5 Hz
        private const val STARTUP_MAG_SAMPLES = 45 // ~3 s at 15 Hz
        private const val ACCEL_PERIOD_US = 200_000 // 5 Hz
        private const val ACCEL_BATCH_LATENCY_US = 5_000_000 // 5 s sensor-hub FIFO batch
        private const val MAG_PERIOD_US = 66_000 // ~15 Hz for 3 s startup only
        private const val LIGHT_PERIOD_US = 500_000 // 2 Hz event-driven
        private const val GRAVITY_ALPHA = 0.9f
        private const val JOLT_THRESHOLD_MPS2 = 2.5
        private const val JOLT_COOLDOWN_MS = 1_000L
        private const val TILT_LOG_THRESHOLD_DEG = 5.0
        private const val LIGHT_COOLDOWN_MS = 500L
        private const val PERIODIC_LOG_INTERVAL_MS = 60_000L

        fun angleBetweenVectorsDeg(a: FloatArray, b: FloatArray): Double {
            if (a.size < 3 || b.size < 3) return 0.0
            val na = sqrt((a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).toDouble())
            val nb = sqrt((b[0] * b[0] + b[1] * b[1] + b[2] * b[2]).toDouble())
            if (na < 1e-6 || nb < 1e-6) return 0.0
            val dot = (a[0] * b[0] + a[1] * b[1] + a[2] * b[2]).toDouble()
            val cosTheta = (dot / (na * nb)).coerceIn(-1.0, 1.0)
            return Math.toDegrees(acos(cosTheta))
        }

        fun computeCompassHeadings(gravity: FloatArray, mag: FloatArray): CompassHeadings {
            if (gravity.size < 3 || mag.size < 3) return CompassHeadings(null, null)
            val gNorm =
                sqrt((gravity[0] * gravity[0] + gravity[1] * gravity[1] + gravity[2] * gravity[2]).toDouble())
            if (gNorm < 1e-3) return CompassHeadings(null, null)

            // Stationary accelerometer points along world Up
            val ux = gravity[0] / gNorm
            val uy = gravity[1] / gNorm
            val uz = gravity[2] / gNorm

            // Local East = normalize(mag x Up)
            val exRaw = mag[1] * uz - mag[2] * uy
            val eyRaw = mag[2] * ux - mag[0] * uz
            val ezRaw = mag[0] * uy - mag[1] * ux
            val eNorm = sqrt(exRaw * exRaw + eyRaw * eyRaw + ezRaw * ezRaw)
            if (eNorm < 1e-3) return CompassHeadings(null, null)
            val ex = exRaw / eNorm
            val ey = eyRaw / eNorm
            val ez = ezRaw / eNorm

            // Local North = Up x East
            val ny = uz * ex - ux * ez
            val nz = ux * ey - uy * ex

            val topHeading =
                if (abs(uy) < 0.9) normalizeDeg(Math.toDegrees(atan2(ey, ny))) else null
            val screenHeading =
                if (abs(uz) < 0.9) normalizeDeg(Math.toDegrees(atan2(ez, nz))) else null
            return CompassHeadings(topHeading, screenHeading)
        }

        fun isSignificantLightChange(previousLux: Float?, currentLux: Float): Boolean {
            if (previousLux == null) return true
            return abs(currentLux - previousLux) >= maxOf(3.0f, previousLux * 0.25f)
        }

        private fun normalizeDeg(deg: Double): Double = deg.mod(360.0)
    }
}
