package org.nightecho.app.sonar

import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.roundToInt
import kotlin.math.sin

/** one complex range profile (re, im) of nBins values. */
class Frame(val re: DoubleArray, val im: DoubleArray)

/**
 * chain steps 2-4, a port of nightecho.sonar.frontend: complex band-pass fir,
 * alignment to the direct speaker-to-microphone path, dechirp and range dft.
 */
class Frontend(private val p: SonarParams) {
    private val n = p.nChirp
    private val taps = p.firRe.size
    private val hist = DoubleArray(taps - 1)
    private val refRe = DoubleArray(n)
    private val refIm = DoubleArray(n)
    private val twCos = DoubleArray(n) { cos(2.0 * PI * it / n) }
    private val twSin = DoubleArray(n) { sin(2.0 * PI * it / n) }
    private val alignSamples = (p.alignSeconds * p.fs).roundToInt()
    private var pendRe = DoubleArray(0)
    private var pendIm = DoubleArray(0)
    var offset: Int? = null
        private set
    var alignPeakRatio: Double? = null
        private set
    var framesOut = 0L
        private set

    init {
        for (i in 0 until n) {
            val t = i.toDouble() / p.fs
            val ph = 2.0 * PI * (p.f0 * t + 0.5 * p.sweepRate * t * t)
            refRe[i] = cos(ph)
            refIm[i] = sin(ph)
        }
    }

    fun process(pcm: DoubleArray): List<Frame> {
        val yRe = DoubleArray(pcm.size)
        val yIm = DoubleArray(pcm.size)
        val m = taps - 1
        for (j in pcm.indices) {
            var sr = 0.0
            var si = 0.0
            for (i in 0 until taps) {
                val idx = j - i
                val x = if (idx >= 0) pcm[idx] else hist[m + idx]
                sr += p.firRe[i] * x
                si += p.firIm[i] * x
            }
            yRe[j] = sr
            yIm[j] = si
        }
        // keep the last taps-1 inputs for the next block
        if (pcm.size >= m) {
            System.arraycopy(pcm, pcm.size - m, hist, 0, m)
        } else {
            System.arraycopy(hist, pcm.size, hist, 0, m - pcm.size)
            System.arraycopy(pcm, 0, hist, m - pcm.size, pcm.size)
        }
        pendRe += yRe
        pendIm += yIm
        if (offset == null) {
            if (pendRe.size < alignSamples) return emptyList()
            val off = align()
            offset = off
            pendRe = pendRe.copyOfRange(off, pendRe.size)
            pendIm = pendIm.copyOfRange(off, pendIm.size)
        }
        val frames = pendRe.size / n
        val out = ArrayList<Frame>(frames)
        for (f in 0 until frames) out.add(dechirp(f * n))
        pendRe = pendRe.copyOfRange(frames * n, pendRe.size)
        pendIm = pendIm.copyOfRange(frames * n, pendIm.size)
        framesOut += frames
        return out
    }

    /** fold the chirp cross-correlation over periods and take the strongest lag. */
    private fun align(): Int {
        val periods = (alignSamples - n) / n
        val folded = DoubleArray(n)
        for (l in 0 until n) {
            var acc = 0.0
            for (mm in 0 until periods) {
                val lag = l + mm * n
                var sr = 0.0
                var si = 0.0
                for (i in 0 until n) {
                    // y * conj(ref)
                    val a = pendRe[lag + i]
                    val b = pendIm[lag + i]
                    sr += a * refRe[i] + b * refIm[i]
                    si += b * refRe[i] - a * refIm[i]
                }
                acc += hypot(sr, si)
            }
            folded[l] = acc
        }
        var best = 0
        for (l in 1 until n) if (folded[l] > folded[best]) best = l
        alignPeakRatio = folded[best] / (Stats.median(folded) + 1e-12)
        return best
    }

    private fun dechirp(start: Int): Frame {
        val pr = DoubleArray(n)
        val pi = DoubleArray(n)
        for (i in 0 until n) {
            val yr = pendRe[start + i]
            val yi = pendIm[start + i]
            // ref * conj(y)
            pr[i] = refRe[i] * yr + refIm[i] * yi
            pi[i] = refIm[i] * yr - refRe[i] * yi
        }
        val re = DoubleArray(p.nBins)
        val im = DoubleArray(p.nBins)
        for (k in 0 until p.nBins) {
            var sr = 0.0
            var si = 0.0
            for (i in 0 until n) {
                val t = (k.toLong() * i % n).toInt()
                sr += pr[i] * twCos[t] + pi[i] * twSin[t]
                si += pi[i] * twCos[t] - pr[i] * twSin[t]
            }
            re[k] = sr
            im[k] = si
        }
        return Frame(re, im)
    }
}

object Stats {
    /** numpy-style median (mean of the two middle values for even sizes). */
    fun median(values: DoubleArray): Double {
        if (values.isEmpty()) return Double.NaN
        val s = values.copyOf()
        s.sort()
        val m = s.size / 2
        return if (s.size % 2 == 1) s[m] else 0.5 * (s[m - 1] + s[m])
    }
}
