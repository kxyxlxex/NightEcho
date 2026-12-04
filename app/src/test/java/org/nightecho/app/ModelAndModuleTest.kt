package org.nightecho.app

import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import org.nightecho.app.analysis.AlertQueue
import org.nightecho.app.analysis.AutismModule
import org.nightecho.app.analysis.Breathing
import org.nightecho.app.analysis.CaregiverSettings
import org.nightecho.app.analysis.DementiaModule
import org.nightecho.app.analysis.DisturbanceDetector
import org.nightecho.app.analysis.RbdNight
import org.nightecho.app.data.EventEntity
import org.nightecho.app.data.StudyExport
import org.nightecho.app.ml.RbdModel
import org.nightecho.app.ml.StagerInput
import org.nightecho.app.sonar.BedExit
import org.nightecho.app.sonar.Burst
import org.nightecho.app.sonar.SosFilter
import org.nightecho.app.sonar.circleCenter
import java.io.File
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.sin

class ModelAndModuleTest {
    @Test
    fun stagerNormalisationMatchesPython() {
        val j = JSONObject(File("src/test/resources/parity/stager_norm.json").readText())
        val marker = j.getDouble("nan_marker")
        val inp = j.getJSONArray("input")
        val win = Array(inp.length()) { e ->
            val ep = inp.getJSONArray(e)
            Array(ep.length()) { t ->
                val v = ep.getJSONArray(t)
                DoubleArray(3) { c -> v.getDouble(c).let { if (it == marker) Double.NaN else it } }
            }
        }
        val out = StagerInput.normalize(win)
        val exp = j.getJSONArray("expected")
        for (e in out.indices) for (t in 0 until 300) for (c in 0 until 3) {
            val want = exp.getJSONArray(e).getJSONArray(t).getDouble(c)
            assertEquals("e$e t$t c$c", want, out[e][t][c].toDouble(), 1e-5)
        }
    }

    @Test
    fun rbdModelJsonMatchesPython() {
        val f = File("src/test/resources/rbd_model_fixture.json")
        val spec = JSONObject(f.readText())
        val model = RbdModel(f.readText())
        // a model without the flag is treated as not validated
        assertFalse(model.validated)
        val ex = spec.getJSONArray("examples")
        assertTrue(ex.length() > 0)
        for (i in 0 until ex.length()) {
            val e = ex.getJSONObject(i)
            val xs = e.getJSONArray("x")
            val x = DoubleArray(xs.length()) { if (xs.isNull(it)) Double.NaN else xs.getDouble(it) }
            assertEquals(e.getDouble("risk"), model.risk(x), 1e-9)
        }
    }

    @Test
    fun sosFilterMatchesTransposedDirectForm() {
        // y = 0.5 x + 0.5 x[-1] for one section with no feedback
        val f = SosFilter(arrayOf(doubleArrayOf(0.5, 0.5, 0.0, 1.0, 0.0, 0.0)))
        assertEquals(0.5, f.step(1.0), 1e-12)
        assertEquals(1.0, f.step(1.0), 1e-12)
    }

    @Test
    fun circleFitIsExact() {
        val sums = DoubleArray(9)
        for (i in 0 until 300) {
            val th = -0.6 + 1.5 * i / 299
            val x = 3 + 0.7 * cos(th)
            val y = 2 + 0.7 * sin(th)
            val r = x * x + y * y
            sums[0] += 1.0; sums[1] += x; sums[2] += y; sums[3] += x * x; sums[4] += y * y; sums[5] += x * y
            sums[6] += x * r; sums[7] += y * r; sums[8] += r
        }
        val (cx, cy, ok) = circleCenter(sums)
        assertTrue(ok)
        assertEquals(3.0, cx, 1e-6)
        assertEquals(2.0, cy, 1e-6)
    }

    @Test
    fun disturbanceNeedsTenSecondsAtHalfAmplitude() {
        val n = 6000
        val x = DoubleArray(n) { i ->
            val amp = when (i) { in 3000 until 3150 -> 0.3; in 3150 until 3200 -> 2.0; in 4500 until 4560 -> 0.3; else -> 1.0 }
            amp * sin(2 * PI * 0.25 * i / 10.0)
        }
        val ev = DisturbanceDetector.detect(x)
        assertEquals(1, ev.size)
        assertTrue(ev[0].recovery)
    }

    @Test
    fun gatesKeepOnlyRemSleeperEvents() {
        val pRem = doubleArrayOf(0.1, 0.1, 0.9, 0.9, 0.1, 0.1, 0.9, 0.9, 0.9)
        val pWake = DoubleArray(9) { 0.1 }
        fun b(t: Double, fs: Double, fp: Double) = Burst(t, t + 1, 30.0, 20.0, 1.0, 1.0, 1.0, 12, -1, 12.0, 0.5, fs, fp)
        val bursts = listOf(b(65.0, 0.9, 0.0), b(125.0, 0.9, 0.0), b(184.0, 0.9, 0.0), b(245.0, 0.2, 0.7))
        val dist = listOf(org.nightecho.app.analysis.Disturbance(160.0, 178.0, 0.3, true))
        val f = RbdNight.features(bursts, pRem, pWake, dist, IntArray(270) { 12 }, null, 0.5)
        assertEquals(1, f.nKept)
    }

    @Test
    fun dementiaAlertsRespectSettings() {
        val s = CaregiverSettings(quietHours = listOf("23:00" to "23:30"), alertDelayS = 30.0, caregivers = listOf("a", "b"))
        val start = 22 * 3600.0
        assertEquals("cancelled_returned", DementiaModule.alertFor(BedExit(100.0, 94.0, 0.0, 0.0, 12), listOf(120.0), start, s).status)
        assertEquals("suppressed_quiet_hours", DementiaModule.alertFor(BedExit(5000.0, 4994.0, 0.0, 0.0, 12), emptyList(), start, s).status)
        val sent = DementiaModule.alertFor(BedExit(9000.0, 8994.0, 0.0, 0.0, 12), emptyList(), start, s)
        assertEquals("sent", sent.status)
        assertEquals(9150.0, sent.escalateAfterS!!, 1e-9)
    }

    @Test
    fun breathingRateMatchesPython() {
        // expected values from nightecho.features.breathing.rate_bpm on the same signals
        val t = DoubleArray(300) { it / 10.0 }
        val x = DoubleArray(300) { sin(2 * PI * 0.27 * t[it]) + 0.3 * sin(2 * PI * 0.6 * t[it] + 1.0) + 0.05 * t[it] }
        assertEquals(16.1987078127271, Breathing.rateBpm(x), 1e-6)
        val gaps = x.copyOf().also { for (i in 10 until 40) it[i] = Double.NaN }
        assertEquals(16.190311235889624, Breathing.rateBpm(gaps), 1e-6)
        val mostlyMissing = x.copyOf().also { for (i in 0 until 70) it[i] = Double.NaN }
        assertTrue(Breathing.rateBpm(mostlyMissing).isNaN())
        assertEquals(15.0004534019861, Breathing.rateBpm(DoubleArray(300) { sin(2 * PI * 0.25 * t[it]) }), 1e-6)
        assertEquals(2, Breathing.epochRates(x + x + DoubleArray(10)).size)
    }

    @Test
    fun studyExportCsv() {
        val ev = listOf(
            EventEntity(date = "d", timeS = 65.0, kind = "bed_exit", label = "", value = 60.0),
            EventEntity(date = "d", timeS = 12.5, kind = "burst", label = "", value = 3.0),
            EventEntity(date = "d", timeS = 30.0, kind = StudyExport.EPOCH_KIND, label = "", value = 14.25),
            EventEntity(date = "d", timeS = 0.0, kind = StudyExport.EPOCH_KIND, label = "", value = 15.0),
            EventEntity(date = "d", timeS = 70.0, kind = "vocal", label = "Speech, shout", value = 0.5),
        )
        val events = StudyExport.eventsCsv(22 * 3600.0 + 5, ev).trim().lines()
        assertEquals(listOf("kind,time_s,label,value", "session_start,0.0,22:00:05,79205.0000",
            "burst,12.5000,,3.0000", "bed_exit,65.0000,,60.0000", "vocal,70.0000,\"Speech, shout\",0.5000"), events)
        assertEquals(listOf("epoch_start_s,phone_bpm", "0.0000,15.0000", "30.0000,14.2500"),
            StudyExport.epochsCsv(ev).trim().lines())
    }

    @Test
    fun quietHoursParsing() {
        assertEquals(listOf("22:00" to "23:30", "5:00" to "06:15"), DementiaModule.parseQuietHours(" 22:00-23:30, 5:00 - 06:15 "))
        assertEquals(emptyList<Pair<String, String>>(), DementiaModule.parseQuietHours(""))
        assertEquals(null, DementiaModule.parseQuietHours("22-23"))
        assertEquals(null, DementiaModule.parseQuietHours("22:00-24:00"))
        assertEquals(null, DementiaModule.parseQuietHours("22:00"))
    }

    @Test
    fun alertWaitsForItsDelay() {
        val q = AlertQueue(CaregiverSettings(alertDelayS = 30.0), 22 * 3600.0)
        q.add(BedExit(100.0, 94.0, 0.0, 0.0, 12))
        q.add(BedExit(500.0, 494.0, 0.0, 0.0, 12))
        // nothing is decided before the delay, even though no return has been seen yet
        assertTrue(q.due(110.0, emptyList()).isEmpty())
        val first = q.due(130.0, listOf(120.0))
        assertEquals(1, first.size)
        assertEquals("cancelled_returned", first[0].second.status)
        assertTrue(q.due(131.0, listOf(120.0)).isEmpty())
        assertEquals("sent", q.due(530.0, listOf(120.0)).single().second.status)
        q.add(BedExit(900.0, 894.0, 0.0, 0.0, 12))
        assertEquals(900.0, q.drain().single().alertS, 0.0)
        assertTrue(q.due(1e9, emptyList()).isEmpty())
    }

    @Test
    fun autismMetricsMatchPython() {
        val p = DoubleArray(30) { 1.0 } + DoubleArray(10) + doubleArrayOf(1.0) + DoubleArray(200) + DoubleArray(6) { 1.0 } + DoubleArray(50)
        val m = AutismModule.childMetrics(p)
        assertEquals(20.5, m.onsetLatencyMin!!, 1e-9)
        assertEquals(1, m.wakings)
        val r = AutismModule.audibilityResult(listOf(-42.0, -36.0, -30.0), listOf(false, false, true))
        assertEquals(-36.0, r.nightLevelDb!!, 0.0)
        assertFalse(AutismModule.audibilityResult(listOf(-42.0), listOf(true)).usable)
        assertTrue(abs(DementiaModule.sleepSummary(DoubleArray(20) { 1.0 } + DoubleArray(100) + DoubleArray(4) { 1.0 } + DoubleArray(100)).awakenings - 1) == 0)
    }
}
