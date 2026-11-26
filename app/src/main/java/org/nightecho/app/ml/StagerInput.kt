package org.nightecho.app.ml

import org.nightecho.app.sonar.Stats
import kotlin.math.ln1p
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

const val EPOCH_SAMPLES = 300
const val CHANNELS = 3

/**
 * per-window normalisation, a port of nightecho.staging.nn.normalize_window.
 * input [epochs][300][3] = breathing mm (nan if missing), motion (nan if
 * missing), valid flag (0 or 1). output in the same layout.
 */
object StagerInput {
    fun normalize(win: Array<Array<DoubleArray>>): Array<Array<FloatArray>> {
        val l = win.size
        val stds = ArrayList<Double>()
        for (e in 0 until l) {
            var nValid = 0
            for (t in 0 until EPOCH_SAMPLES) if (win[e][t][2] > 0.5) nValid++
            if (nValid.toDouble() / EPOCH_SAMPLES >= 0.5) {
                // population std of the valid breathing samples (nan counts as 0, as in numpy nan_to_num)
                var s = 0.0
                for (t in 0 until EPOCH_SAMPLES) if (win[e][t][2] > 0.5) s += clean(win[e][t][0])
                val mean = s / nValid
                var ss = 0.0
                for (t in 0 until EPOCH_SAMPLES) if (win[e][t][2] > 0.5) { val d = clean(win[e][t][0]) - mean; ss += d * d }
                stds.add(sqrt(ss / nValid))
            }
        }
        var scale = if (stds.isEmpty()) 1.0 else Stats.median(stds.toDoubleArray())
        if (scale <= 1e-6) scale = 1.0
        val finite = ArrayList<Double>()
        for (e in 0 until l) for (t in 0 until EPOCH_SAMPLES) if (win[e][t][1].isFinite()) finite.add(win[e][t][1])
        var mscale = if (finite.isEmpty()) 1.0 else Stats.median(finite.toDoubleArray())
        if (mscale <= 1e-9) mscale = 1.0
        return Array(l) { e ->
            Array(EPOCH_SAMPLES) { t ->
                val v = win[e][t][2] > 0.5
                val bz = if (v) clean(win[e][t][0]) else 0.0
                val bn = min(10.0, max(-10.0, bz / scale)) * (if (v) 1.0 else 0.0)
                val m = win[e][t][1]
                val mn = if (m.isFinite()) ln1p(max(m, 0.0) / mscale) else 0.0
                floatArrayOf(bn.toFloat(), mn.toFloat(), if (v) 1f else 0f)
            }
        }
    }

    private fun clean(x: Double) = if (x.isNaN()) 0.0 else x
}
