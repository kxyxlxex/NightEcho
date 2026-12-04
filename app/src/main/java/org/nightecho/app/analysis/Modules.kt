package org.nightecho.app.analysis

import org.nightecho.app.sonar.BedExit
import java.util.Locale

/** caregiver settings (step 6.5). quiet hours are "HH:mm" pairs when alerts are not sent. */
data class CaregiverSettings(
    val quietHours: List<Pair<String, String>> = emptyList(),
    val alertDelayS: Double = 0.0,
    val escalationS: Double = 120.0,
    val caregivers: List<String> = listOf("primary"),
)

data class Alert(val exitDetectedS: Double, val sendS: Double, val status: String, val escalateAfterS: Double?)

/**
 * holds bed exits on the phone until their alert delay has passed, so a return
 * to bed within the delay can cancel the alert (step 6.5).
 */
class AlertQueue(private val settings: CaregiverSettings, private val startClockS: Double) {
    private val pending = ArrayList<BedExit>()

    fun add(exit: BedExit) {
        pending.add(exit)
    }

    /** exits whose delay has passed by nowS, each decided with the returns seen so far. */
    fun due(nowS: Double, returns: List<Double>): List<Pair<BedExit, Alert>> {
        val ready = pending.filter { nowS >= it.alertS + settings.alertDelayS }
        pending.removeAll(ready.toSet())
        return ready.map { it to DementiaModule.alertFor(it, returns, startClockS, settings) }
    }

    /** exits still waiting, for example when monitoring stops. */
    fun drain(): List<BedExit> = ArrayList(pending).also { pending.clear() }
}

data class OutOfBed(val leftS: Double, val alertS: Double, val returnedS: Double?, val minutesOut: Double)

data class SleepSummary(val tstMin: Double, val onsetEpoch: Int?, val wasoMin: Double, val awakenings: Int,
                        val efficiency: Double, val timeInBedMin: Double)

/** dementia module (steps 6.1, 6.3-6.5), a port of nightecho.modules.dementia. */
object DementiaModule {
    private fun minutes(hhmm: String) = hhmm.split(":").let { it[0].toInt() * 60 + it[1].toInt() }
    private val HHMM = Regex("(\\d{1,2}):(\\d{2})")

    /** "22:00-23:30, 05:00-06:00" to pairs; null if any part is not a valid time range. */
    fun parseQuietHours(text: String): List<Pair<String, String>>? {
        val out = ArrayList<Pair<String, String>>()
        for (part in text.split(",").map { it.trim() }.filter { it.isNotEmpty() }) {
            val ends = part.split("-").map { it.trim() }
            if (ends.size != 2) return null
            for (e in ends) {
                val m = HHMM.matchEntire(e) ?: return null
                if (m.groupValues[1].toInt() > 23 || m.groupValues[2].toInt() > 59) return null
            }
            out.add(ends[0] to ends[1])
        }
        return out
    }

    fun inQuietHours(clockS: Double, quiet: List<Pair<String, String>>): Boolean {
        val m = ((clockS % 86400) / 60).toInt()
        return quiet.any { (a, b) ->
            val lo = minutes(a); val hi = minutes(b)
            (lo <= hi && m in lo until hi) || (lo > hi && (m >= lo || m < hi))
        }
    }

    fun alertFor(exit: BedExit, returns: List<Double>, startClockS: Double, s: CaregiverSettings): Alert {
        val send = exit.alertS + s.alertDelayS
        val back = returns.any { it >= exit.motionEndS && it <= send }
        val status = when {
            back -> "cancelled_returned"
            startClockS.isFinite() && inQuietHours(startClockS + send, s.quietHours) -> "suppressed_quiet_hours"
            else -> "sent"
        }
        return Alert(exit.alertS, send, status, if (s.caregivers.size > 1) send + s.escalationS else null)
    }

    fun outOfBedLog(exits: List<BedExit>, returns: List<Double>, nightEndS: Double): List<OutOfBed> = exits.map { e ->
        val back = returns.filter { it > e.motionEndS }.minOrNull()
        OutOfBed(e.motionEndS, e.alertS, back, ((back ?: nightEndS) - e.motionEndS) / 60.0)
    }

    fun sleepSummary(pWake: DoubleArray, minWakeEpochs: Int = 2): SleepSummary {
        val wake = BooleanArray(pWake.size) { pWake[it] >= 0.5 }
        val n = wake.size
        val sleepIdx = wake.indices.filter { !wake[it] }
        if (sleepIdx.isEmpty()) return SleepSummary(0.0, null, Double.NaN, 0, 0.0, n * 0.5)
        val onset = sleepIdx.first(); val last = sleepIdx.last()
        var bouts = 0; var run = 0; var waso = 0
        for (i in onset..last) {
            if (wake[i]) { run++; waso++ } else { if (run >= minWakeEpochs) bouts++; run = 0 }
        }
        val tst = sleepIdx.size
        return SleepSummary(tst * 0.5, onset, waso * 0.5, bouts, tst.toDouble() / n, n * 0.5)
    }

    fun clock(startClockS: Double, s: Double): String {
        val t = ((startClockS + s) % 86400).toInt()
        return String.format(Locale.US, "%02d:%02d", t / 3600, t % 3600 / 60)
    }
}

/** autism module (steps 6.6-6.8), a port of nightecho.modules.autism. */
object AutismModule {
    val LEVELS_DB = listOf(-42.0, -36.0, -30.0, -24.0, -18.0)

    data class Audibility(val usable: Boolean, val nightLevelDb: Double?, val advice: String)

    fun audibilityResult(levels: List<Double>, reacted: List<Boolean>): Audibility {
        reacted.forEachIndexed { i, r ->
            if (r) return if (i == 0) Audibility(false, null, "Reaction at the lowest level: do not use pediatric sonar for this child.")
            else Audibility(true, levels[i - 1], "Use one step below the first reaction.")
        }
        return Audibility(true, if (reacted.isEmpty()) null else levels[reacted.size - 1], "No reaction seen at any tested level.")
    }

    data class ChildNight(val onsetLatencyMin: Double?, val wakings: Int, val tstMin: Double)

    fun childMetrics(pWake: DoubleArray, lightsOutEpoch: Int = 0, steadyEpochs: Int = 20, minWakingEpochs: Int = 2): ChildNight {
        val wake = BooleanArray(pWake.size) { pWake[it] >= 0.5 }
        var run = 0
        var onset: Int? = null
        for (i in lightsOutEpoch until wake.size) {
            run = if (!wake[i]) run + 1 else 0
            if (run >= steadyEpochs) { onset = i - steadyEpochs + 1; break }
        }
        if (onset == null) return ChildNight(null, 0, (lightsOutEpoch until wake.size).count { !wake[it] } * 0.5)
        var wakings = 0; run = 0
        for (i in onset until wake.size) {
            if (wake[i]) run++ else { if (run >= minWakingEpochs) wakings++; run = 0 }
        }
        if (run >= minWakingEpochs) wakings++
        return ChildNight((onset - lightsOutEpoch) * 0.5, wakings, (onset until wake.size).count { !wake[it] } * 0.5)
    }

    val TAGS = listOf("melatonin", "bedtime routine change", "illness", "travel", "other")

    fun parentReport(childName: String, nights: List<Triple<String, ChildNight, List<String>>>): String {
        val sb = StringBuilder()
        sb.append("Weekly sleep report for $childName\n\n")
        sb.append("This report describes sleep measured by NightEcho, a research prototype. It does not diagnose ")
        sb.append("anything. Please share it with your child's clinician if it is useful.\n\n")
        for ((date, m, tags) in nights) {
            val lat = m.onsetLatencyMin?.let { String.format(Locale.US, "%.0f min", it) } ?: "n/a"
            sb.append("$date: fell asleep after $lat, ${m.wakings} wakings, ")
            sb.append(String.format(Locale.US, "%.1f h sleep", m.tstMin / 60))
            if (tags.isNotEmpty()) sb.append(" [${tags.joinToString()}]")
            sb.append('\n')
        }
        return sb.toString()
    }
}
