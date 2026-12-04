package org.nightecho.app.analysis

import kotlin.math.PI
import kotlin.math.ceil
import kotlin.math.cos
import kotlin.math.floor
import kotlin.math.sin

/** breathing rate per 30 s epoch, a port of nightecho.features.breathing.rate_bpm. */
object Breathing {
    const val FS = 10.0
    const val EPOCH_SAMPLES = 300

    /** spectral peak in 0.1-0.7 hz with zero padding and parabolic interpolation; nan if under 80% valid. */
    fun rateBpm(x: DoubleArray, fs: Double = FS, nfft: Int = 8192): Double {
        val n = minOf(x.size, nfft)
        if (n == 0) return Double.NaN
        val ok = (0 until n).count { x[it].isFinite() }
        if (ok < 0.8 * n) return Double.NaN
        val y = fillGaps(x.copyOf(n))
        val mean = y.average()
        for (i in y.indices) y[i] -= mean
        if (y.all { it == 0.0 }) return Double.NaN
        // numpy's hanning window
        val w = if (n == 1) doubleArrayOf(1.0) else DoubleArray(n) { 0.5 - 0.5 * cos(2.0 * PI * it / (n - 1)) }
        for (i in y.indices) y[i] *= w[i]
        val binHz = fs / nfft
        val lo = ceil(0.1 / binHz).toInt()
        val hi = floor(0.7 / binHz).toInt()
        var k = lo
        var best = -1.0
        for (b in lo..hi) {
            val p = power(y, b, nfft)
            if (p > best) { best = p; k = b }
        }
        var off = 0.0
        if (k > 0 && k < nfft / 2) {
            val a = power(y, k - 1, nfft)
            val c = power(y, k + 1, nfft)
            val denom = a - 2 * best + c
            if (denom != 0.0) off = 0.5 * (a - c) / denom
        }
        return (k + off) * binHz * 60.0
    }

    /** one rate per complete 30 s epoch of a 10 hz breathing signal. */
    fun epochRates(breath: DoubleArray): DoubleArray =
        DoubleArray(breath.size / EPOCH_SAMPLES) { e ->
            rateBpm(breath.copyOfRange(e * EPOCH_SAMPLES, (e + 1) * EPOCH_SAMPLES))
        }

    // linear interpolation over gaps, holding the edge values (numpy interp)
    private fun fillGaps(x: DoubleArray): DoubleArray {
        val idx = x.indices.filter { x[it].isFinite() }
        if (idx.size == x.size) return x
        var j = 0
        for (i in x.indices) {
            if (x[i].isFinite()) continue
            while (j < idx.size - 1 && idx[j + 1] < i) j++
            x[i] = when {
                i < idx.first() -> x[idx.first()]
                i > idx.last() -> x[idx.last()]
                else -> {
                    val a = idx[j]; val b = idx[j + 1]
                    x[a] + (x[b] - x[a]) * (i - a).toDouble() / (b - a)
                }
            }
        }
        return x
    }

    // |sum y e^(-2 pi i k t / nfft)|^2, with the phase advanced by rotation
    private fun power(y: DoubleArray, k: Int, nfft: Int): Double {
        val step = -2.0 * PI * k / nfft
        val cs = cos(step); val sn = sin(step)
        var c = 1.0; var s = 0.0
        var re = 0.0; var im = 0.0
        for (v in y) {
            re += v * c; im += v * s
            val c2 = c * cs - s * sn
            s = c * sn + s * cs
            c = c2
        }
        return re * re + im * im
    }
}
