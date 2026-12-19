package com.bettermic.recorder

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class SessionSensorLoggerTest {

    @Test
    fun computesVectorAnglesAndHandlesZeroVectors() {
        assertEquals(
            0.0,
            SessionSensorLogger.angleBetweenVectorsDeg(
                floatArrayOf(0f, 0f, 9.81f),
                floatArrayOf(0f, 0f, 9.81f)
            ),
            1e-4
        )
        assertEquals(
            90.0,
            SessionSensorLogger.angleBetweenVectorsDeg(
                floatArrayOf(0f, 9.81f, 0f),
                floatArrayOf(0f, 0f, 9.81f)
            ),
            1e-4
        )
        assertEquals(
            180.0,
            SessionSensorLogger.angleBetweenVectorsDeg(
                floatArrayOf(0f, 9.81f, 0f),
                floatArrayOf(0f, -9.81f, 0f)
            ),
            1e-4
        )
        assertEquals(
            0.0,
            SessionSensorLogger.angleBetweenVectorsDeg(
                floatArrayOf(0f, 0f, 0f),
                floatArrayOf(0f, 0f, 9.81f)
            ),
            1e-4
        )
    }

    @Test
    fun computesCompassHeadingsForFlatAndWallMounts() {
        // Flat screen-up with +Y (top edge) facing magnetic North (Northern hemisphere dip)
        val flatNorth = SessionSensorLogger.computeCompassHeadings(
            gravity = floatArrayOf(0f, 0f, 9.81f),
            mag = floatArrayOf(0f, 20f, -40f)
        )
        assertNotNull(flatNorth.topHeadingDeg)
        assertEquals(0.0, flatNorth.topHeadingDeg!!, 0.5)
        assertNull(flatNorth.screenHeadingDeg)

        // Flat screen-up with +Y (top edge) rotated 90 deg clockwise -> facing East
        val flatEast = SessionSensorLogger.computeCompassHeadings(
            gravity = floatArrayOf(0f, 0f, 9.81f),
            mag = floatArrayOf(-20f, 0f, -40f)
        )
        assertNotNull(flatEast.topHeadingDeg)
        assertEquals(90.0, flatEast.topHeadingDeg!!, 0.5)
        assertNull(flatEast.screenHeadingDeg)

        // Upright wall-mounted (+Y up) with screen (+Z) facing South -> top vertical so screenHeading = 180 deg
        val wallSouth = SessionSensorLogger.computeCompassHeadings(
            gravity = floatArrayOf(0f, 9.81f, 0f),
            mag = floatArrayOf(0f, -40f, -20f)
        )
        assertNull(wallSouth.topHeadingDeg)
        assertNotNull(wallSouth.screenHeadingDeg)
        assertEquals(180.0, wallSouth.screenHeadingDeg!!, 0.5)

        // Upright wall-mounted (+Y up) with screen (+Z) facing East -> screenHeading = 90 deg
        val wallEast = SessionSensorLogger.computeCompassHeadings(
            gravity = floatArrayOf(0f, 9.81f, 0f),
            mag = floatArrayOf(20f, -40f, 0f)
        )
        assertNull(wallEast.topHeadingDeg)
        assertNotNull(wallEast.screenHeadingDeg)
        assertEquals(90.0, wallEast.screenHeadingDeg!!, 0.5)
    }

    @Test
    fun detectsSignificantAmbientLightTransitions() {
        assertTrue(SessionSensorLogger.isSignificantLightChange(null, 0.0f))
        assertFalse(SessionSensorLogger.isSignificantLightChange(10.0f, 11.5f))
        assertTrue(SessionSensorLogger.isSignificantLightChange(10.0f, 13.5f))
        assertFalse(SessionSensorLogger.isSignificantLightChange(200.0f, 220.0f))
        assertTrue(SessionSensorLogger.isSignificantLightChange(200.0f, 120.0f))
        assertTrue(SessionSensorLogger.isSignificantLightChange(1.0f, 4.5f))
    }
}
