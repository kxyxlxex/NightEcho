package org.nightecho.app

import android.Manifest
import androidx.compose.ui.test.junit4.createAndroidComposeRule
import androidx.compose.ui.test.onAllNodesWithText
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performScrollTo
import androidx.compose.ui.test.performTextClearance
import androidx.compose.ui.test.performTextInput
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import androidx.test.rule.GrantPermissionRule
import kotlinx.coroutines.runBlocking
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.RuleChain
import org.junit.rules.TestRule
import org.junit.runner.RunWith
import org.nightecho.app.data.AppDatabase
import org.nightecho.app.data.StudyExport
import org.nightecho.app.ml.VocalEvent
import org.nightecho.app.ml.VoiceBand
import java.io.File
import kotlin.math.PI
import kotlin.math.sin

/**
 * runs the real app on a device or emulator: every screen opens, the setup
 * check plays and records, and a short night goes through audio, the sonar
 * chain and the encrypted database. sonar results are meaningless on an
 * emulator; this only checks that nothing crashes and data is stored.
 */
@RunWith(AndroidJUnit4::class)
class SmokeTest {
    private val compose = createAndroidComposeRule<MainActivity>()

    @get:Rule
    val rules: TestRule = RuleChain
        .outerRule(GrantPermissionRule.grant(Manifest.permission.RECORD_AUDIO, Manifest.permission.POST_NOTIFICATIONS))
        .around(compose)

    private val home = "Setup check, then start a night"

    private fun back() {
        compose.activityRule.scenario.onActivity { it.onBackPressedDispatcher.onBackPressed() }
        compose.waitForIdle()
    }

    private fun waitFor(timeoutMs: Long, what: String, condition: () -> Boolean) {
        val end = System.currentTimeMillis() + timeoutMs
        while (!condition()) {
            if (System.currentTimeMillis() > end) throw AssertionError("timed out waiting for $what")
            Thread.sleep(200)
        }
    }

    @After
    fun stopService() {
        val ctx = InstrumentationRegistry.getInstrumentation().targetContext
        if (SonarService.session.value != null) {
            SonarService.stop(ctx)
            waitFor(60_000, "the service to stop") { SonarService.session.value == null }
        }
    }

    @Test
    fun everyScreenOpens() {
        compose.onNodeWithText(home).assertExists()
        for (label in listOf("Morning summary", "Weekly trends", "Caregiver alerts", "Pediatric mode",
                             "Intake questions", "Privacy and data")) {
            compose.onNodeWithText(label).performScrollTo().performClick()
            compose.waitForIdle()
            compose.onNodeWithText(home).assertDoesNotExist()
            back()
            compose.onNodeWithText(home).assertExists()
        }
    }

    @Test
    fun caregiverScreenRejectsBadQuietHours() {
        compose.onNodeWithText("Caregiver alerts").performScrollTo().performClick()
        compose.onNodeWithText("This phone is").assertExists()
        val quiet = compose.onNodeWithText("Quiet hours, e.g. 22:00-23:30")
        quiet.performScrollTo().performTextInput("22-23")
        compose.onNodeWithText("Save").performScrollTo().performClick()
        compose.onNodeWithText("Quiet hours must look like", substring = true).assertExists()
        quiet.performTextClearance()
        quiet.performTextInput("22:00-23:30")
        compose.onNodeWithText("Save").performScrollTo().performClick()
        compose.onNodeWithText("Saved.").assertExists()
    }

    @Test
    fun setupCheckRunsWithoutCrashing() {
        compose.onNodeWithText(home).performScrollTo().performClick()
        compose.onNodeWithText("Run setup check").performScrollTo().performClick()
        compose.waitUntil(30_000) {
            compose.onAllNodesWithText("Direct path", substring = true).fetchSemanticsNodes().isNotEmpty()
        }
    }

    @Test
    fun yamnetRunsOnTheDevice() {
        val ctx = InstrumentationRegistry.getInstrumentation().targetContext
        assertTrue("yamnet is downloaded into the assets at build time", VoiceBand.available(ctx))
        // a loud tone passes the silence gate, so the tflite interpreter really runs
        val pcm = FloatArray(48_000 * 2) { (0.3 * sin(2 * PI * 440.0 * it / 48_000.0)).toFloat() }
        val events = ArrayList<VocalEvent>()
        VoiceBand(ctx).process(pcm, events)
        assertTrue(events.all { it.score in 0f..1f })
    }

    @Test
    fun shortNightIsAnalysedAndStored() {
        val ctx = InstrumentationRegistry.getInstrumentation().targetContext
        SonarService.start(ctx, "adult", 0.2f)
        waitFor(20_000, "the night to start") { SonarService.session.value != null || SonarService.startError.value != null }
        assertNull("start failed: ${SonarService.startError.value}", SonarService.startError.value)
        val s = SonarService.session.value!!
        waitFor(120_000, "35 s of sonar output") { s.live.seconds >= 35 }
        assertFalse("the microphone stopped", s.audioFailed)
        assertEquals("adult", s.mode)
        SonarService.lastNight.value = null
        SonarService.stop(ctx)
        waitFor(60_000, "the morning analysis") { SonarService.lastNight.value != null }
        val night = SonarService.lastNight.value
        assertNotNull(night)
        val stored = runBlocking { AppDatabase.get(ctx).nights().recent(1) }
        assertEquals(night!!.date, stored.first().date)
        assertTrue(stored.first().droppedFrameFraction in 0.0..1.0)
        // the study export writes both csv files
        runBlocking { StudyExport.shareIntent(ctx, night) }
        val names = File(ctx.cacheDir, "exports").listFiles()!!.map { it.name }
        assertTrue(names.toString(), names.any { it.endsWith("_app_events.csv") } && names.any { it.endsWith("_phone_epochs.csv") })
    }
}
