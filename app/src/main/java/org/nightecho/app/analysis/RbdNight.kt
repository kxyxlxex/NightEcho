package org.nightecho.app.analysis

import org.nightecho.app.ml.VocalEvent
import org.nightecho.app.sonar.Burst
import org.nightecho.app.sonar.Stats
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

data class Disturbance(val startS: Double, val endS: Double, val minRatio: Double, val recovery: Boolean)

/** breathing-disturbance events, a port of nightecho.features.disturbance.detect. */
object DisturbanceDetector {
    fun amplitude1Hz(breath: DoubleArray, fs: Int = 10, halfWindowS: Double = 2.5): DoubleArray {
        val nSec = breath.size / fs
        val h = (halfWindowS * fs).toInt()
        return DoubleArray(nSec) { j ->
            val c = j * fs + fs / 2
            var lo = Double.POSITIVE_INFINITY
            var hi = Double.NEGATIVE_INFINITY
            var cnt = 0
            for (i in max(0, c - h) until min(breath.size, c + h + 1)) {
                val v = breath[i]
                if (v.isFinite()) { lo = min(lo, v); hi = max(hi, v); cnt++ }
            }
            if (cnt >= h) hi - lo else Double.NaN
        }
    }

    fun detect(breath: DoubleArray, drop: Double = 0.5, minS: Int = 10, recoveryRatio: Double = 1.2,
               recoveryWindowS: Int = 15): List<Disturbance> {
        val amp = amplitude1Hz(breath)
        val base = DoubleArray(amp.size) { j ->
            val seg = (max(0, j - 120) until j).map { amp[it] }.filter { it.isFinite() }
            if (seg.size >= 30) Stats.median(seg.toDoubleArray()) else Double.NaN
        }
        val low = BooleanArray(amp.size) { amp[it].isFinite() && base[it].isFinite() && amp[it] <= drop * base[it] }
        val out = ArrayList<Disturbance>()
        var j = 0
        while (j < low.size) {
            if (!low[j]) { j++; continue }
            var k = j
            while (k < low.size && low[k]) k++
            if (k - j >= minS) {
                val ref = base[j]
                val after = (k until min(low.size, k + recoveryWindowS)).map { amp[it] }.filter { it.isFinite() }
                val rec = after.isNotEmpty() && after.max() >= recoveryRatio * ref
                val minRatio = (j until k).minOf { amp[it] / ref }
                out.add(Disturbance(j.toDouble(), k.toDouble(), minRatio, rec))
            }
            j = k
        }
        return out
    }
}

data class NightFeatures(
    val rbdIndex: Double, val nKept: Int, val nCandidates: Int, val eventDurationMedian: Double,
    val eventVigorMedian: Double, val vocalOverlap: Double, val secondHalfShare: Double, val nremRate: Double,
    val nremPeriodicity: Double, val sleepHours: Double, val remHours: Double, val lockedSleepFrac: Double,
    val valid: Boolean,
)

/**
 * per-event gates and nightly index (steps 5.1-5.6), a port of
 * nightecho.rbd.gates and nightecho.rbd.index for motion bursts and vocal events.
 */
object RbdNight {
    const val EPOCH_S = 30
    private const val MIN_REM_HOURS = 1.0 / 6.0

    fun features(bursts: List<Burst>, pRem: DoubleArray, pWake: DoubleArray, disturbances: List<Disturbance>,
                 lockBin1Hz: IntArray, vocal: List<VocalEvent>?, tau: Double, minSleeperFrac: Double = 0.5): NightFeatures {
        val nEp = pRem.size
        val sleep = BooleanArray(nEp) { pWake[it] < 0.5 }
        val remLike = BooleanArray(nEp) { sleep[it] && pRem[it] >= tau }
        val nremLike = BooleanArray(nEp) { sleep[it] && !remLike[it] }
        val sleepH = sleep.count { it } * EPOCH_S / 3600.0
        val remH = remLike.count { it } * EPOCH_S / 3600.0
        val nremH = nremLike.count { it } * EPOCH_S / 3600.0
        fun epochOf(t: Double) = min((t / EPOCH_S).toInt(), nEp - 1)
        fun afterPause(t: Double) = disturbances.any { val d = t - it.endS; d >= -2.0 && d <= 10.0 }
        // gates: rem, breathing pause, range (motion only)
        val keptMotion = bursts.filter { b ->
            pRem[epochOf(b.startS)] >= tau && !afterPause(b.startS) &&
                b.fracSleeper.isFinite() && b.fracSleeper >= minSleeperFrac && b.fracSleeper >= b.fracPartner
        }
        val vocalCands = vocal?.filter { it.label in setOf("speech", "shout", "laughter", "crying") } ?: emptyList()
        val keptVocal = vocalCands.filter { pRem[epochOf(it.timeS)] >= tau && !afterPause(it.timeS) }
        val kept = keptMotion.size + keptVocal.size
        val half = nEp * EPOCH_S / 2.0
        val secondHalf = keptMotion.count { it.startS >= half } + keptVocal.count { it.timeS >= half }
        val vocalOverlap = if (vocal == null) Double.NaN else if (keptMotion.isEmpty()) 0.0
        else keptMotion.count { b -> vocal.any { abs(it.timeS - b.startS) <= 2.0 } }.toDouble() / keptMotion.size
        val nremStarts = bursts.filter { nremLike[epochOf(it.startS)] }.map { it.startS }.sorted()
        val sleepSec = BooleanArray(min(lockBin1Hz.size, nEp * EPOCH_S)) { sleep[it / EPOCH_S] }
        val lockedFrac = if (sleepSec.none { it }) 0.0 else
            sleepSec.indices.count { sleepSec[it] && lockBin1Hz[it] >= 0 }.toDouble() / sleepSec.count { it }
        return NightFeatures(
            rbdIndex = kept / max(remH, MIN_REM_HOURS),
            nKept = kept, nCandidates = bursts.size + vocalCands.size,
            eventDurationMedian = if (keptMotion.isEmpty()) 0.0 else Stats.median(keptMotion.map { it.durationS }.toDoubleArray()),
            eventVigorMedian = if (keptMotion.isEmpty()) 0.0 else Stats.median(keptMotion.map { it.peakRel }.toDoubleArray()),
            vocalOverlap = vocalOverlap,
            secondHalfShare = if (kept == 0) 0.0 else secondHalf.toDouble() / kept,
            nremRate = nremStarts.size / max(nremH, MIN_REM_HOURS),
            nremPeriodicity = if (nremStarts.isEmpty()) 0.0 else periodic(nremStarts).count { it }.toDouble() / nremStarts.size,
            sleepHours = sleepH, remHours = remH, lockedSleepFrac = lockedFrac,
            valid = sleepH >= 4.0 && lockedFrac >= 0.8,
        )
    }

    fun periodic(starts: List<Double>, minCount: Int = 4, minIv: Double = 5.0, maxIv: Double = 90.0): BooleanArray {
        val flags = BooleanArray(starts.size)
        if (starts.size < minCount) return flags
        var run = mutableListOf(0)
        for (i in 1 until starts.size) {
            val iv = starts[i] - starts[i - 1]
            if (iv in minIv..maxIv) run.add(i) else {
                if (run.size >= minCount) run.forEach { flags[it] = true }
                run = mutableListOf(i)
            }
        }
        if (run.size >= minCount) run.forEach { flags[it] = true }
        return flags
    }

    /** subject features over valid nights (step 5.7); the screen needs at least 7 valid nights. */
    fun subjectFeatures(nights: List<NightFeatures>, age: Double?, antidepressant: Boolean?, rbd1q: Boolean?): Map<String, Double?> {
        val v = nights.filter { it.valid }
        fun med(f: (NightFeatures) -> Double): Double? {
            val xs = v.map(f).filter { it.isFinite() }
            return if (xs.isEmpty()) null else Stats.median(xs.toDoubleArray())
        }
        val idx = v.map { it.rbdIndex }
        val mean = if (idx.isEmpty()) 0.0 else idx.average()
        return mapOf(
            "rbd_index_median" to med { it.rbdIndex },
            "rbd_index_spread" to if (idx.isEmpty()) null else sqrt(idx.sumOf { (it - mean) * (it - mean) } / idx.size),
            "event_duration_median" to med { it.eventDurationMedian },
            "event_vigor_median" to med { it.eventVigorMedian },
            "vocal_overlap" to med { it.vocalOverlap },
            "second_half_share" to med { it.secondHalfShare },
            "nrem_rate" to med { it.nremRate },
            "nrem_periodicity" to med { it.nremPeriodicity },
            "age" to age,
            "antidepressant" to antidepressant?.let { if (it) 1.0 else 0.0 },
            "rbd1q" to rbd1q?.let { if (it) 1.0 else 0.0 },
        )
    }

    const val MIN_VALID_NIGHTS = 7
}
