package org.nightecho.app.sonar

import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.ceil
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

data class Burst(
    val startS: Double, val endS: Double, val peak: Double, val peakRel: Double, val energy: Double,
    val baselineMedian: Double, val baselineMad: Double, val lockBin: Int, val partnerBin: Int,
    val centroidBin: Double, val fracChest: Double, val fracSleeper: Double, val fracPartner: Double,
) {
    val durationS: Double get() = endS - startS
}

data class BedExit(val alertS: Double, val motionEndS: Double, val presence: Double, val threshold: Double, val lockBin: Int)

/** results of one second of processing, handed to listeners as they happen. */
class SecondOutput(
    val second: Int, val breathMm: DoubleArray, val motion: DoubleArray, val quality: BooleanArray,
    val lockBin: Int, val partnerBin: Int, val presence: Double, val noise: Double, val state: Int,
    val circleOk: Boolean,
)

/**
 * chain steps 5-9, a line-by-line port of nightecho.sonar.chain.SonarChain.
 * feed frames one at a time; every 100 frames one second is processed, so the
 * output never depends on how frames were batched. see the python module for
 * the reasoning behind each rule.
 */
class Chain(private val p: SonarParams, legZoneM: Double = 0.8) {
    companion object {
        const val IN_BED = 0
        const val OUT_OF_BED = 1
        const val CIRCLE_WINDOW_S = 30
        const val CIRCLE_MAX_RATIO = 25.0
        const val CIRCLE_HOLD_S = 180
    }

    private val k0 = p.kMin
    private val nb = p.kMax - p.kMin + 1
    private val fps = p.framesPerSecond
    private val dec = p.framesPer10Hz
    private val per = fps / dec
    private val win = (p.clutterWindowS * p.frameRate).roundToInt()
    private val legBins = ceil(legZoneM / p.rangeBinM).toInt()
    private val zone = p.zoneHalfwidthBins

    // clutter moving average
    private val ringRe = Array(win) { DoubleArray(nb) }
    private val ringIm = Array(win) { DoubleArray(nb) }
    private val sumRe = DoubleArray(nb)
    private val sumIm = DoubleArray(nb)
    private var ringCount = 0
    private var ringPos = 0
    private var prevRe: DoubleArray? = null
    private var prevIm: DoubleArray? = null

    // one second of frames
    private val xRe = Array(fps) { DoubleArray(nb) }
    private val xIm = Array(fps) { DoubleArray(nb) }
    private val rRe = Array(fps) { DoubleArray(nb) }
    private val rIm = Array(fps) { DoubleArray(nb) }
    private val de = Array(fps) { DoubleArray(nb) }
    private var inSecond = 0

    private val lockFiltRe = Array(nb) { SosFilter(p.breathSos) }
    private val lockFiltIm = Array(nb) { SosFilter(p.breathSos) }
    private val breathFilt = SosFilter(p.breathSos)
    private val lockEnergy = Array(p.lockWindowS) { DoubleArray(nb) }
    private val presS1Re = Array(p.presenceWindowS) { DoubleArray(nb) }
    private val presS1Im = Array(p.presenceWindowS) { DoubleArray(nb) }
    private val presS2 = Array(p.presenceWindowS) { DoubleArray(nb) }
    private val circ = Array(CIRCLE_WINDOW_S) { Array(9) { DoubleArray(nb) } }
    private var circLastBin = -1
    private var circLastX = 0.0
    private var circLastY = 0.0
    private var circLastS = 0

    private val dhist = Array(p.motionBaselineS * 10) { DoubleArray(nb) { Double.NaN } }
    private var dcount = 0L
    private var binBase: DoubleArray? = null
    var med: Double? = null
        private set
    var mad: Double? = null
        private set

    var lock: Int? = null
        private set
    var partner = -1
        private set
    private var challenger = -1
    private var challengerS = 0
    private var lockChangedS = 0
    private var prevAng: Double? = null
    private var unwrapped = 0.0

    private var active = false
    private var bStart = 0
    private var bLast = 0
    private var bPeak = 0.0
    private var bEnergy = 0.0
    private var bProfile = DoubleArray(nb)
    private var bLock = -1
    private var bPartner = -1
    private var lastBurstEnd = -1e9

    var state = IN_BED
        private set
    private var largeEnd: Double? = null
    private var occLog: Double? = null
    private var exitLock = -1
    private var exitPartner = -1
    private var exitOcc = 0.0
    private var returnRun = 0
    private var returnStart = 0.0

    var second = 0
        private set
    val bursts = ArrayList<Burst>()
    val exits = ArrayList<BedExit>()
    val returns = ArrayList<Double>()
    var listener: ((SecondOutput) -> Unit)? = null
    var onBurst: ((Burst) -> Unit)? = null
    var onExit: ((BedExit) -> Unit)? = null
    var onReturn: ((Double) -> Unit)? = null

    fun process(frame: Frame) {
        val j = inSecond
        val pr = prevRe
        val pi = prevIm
        for (k in 0 until nb) {
            val re = frame.re[k0 + k]
            val im = frame.im[k0 + k]
            xRe[j][k] = re
            xIm[j][k] = im
            // step 5: trailing moving average including this frame
            if (ringCount == win) {
                sumRe[k] -= ringRe[ringPos][k]
                sumIm[k] -= ringIm[ringPos][k]
            }
            ringRe[ringPos][k] = re
            ringIm[ringPos][k] = im
            sumRe[k] += re
            sumIm[k] += im
            val dr = re - (pr?.get(k) ?: re)
            val di = im - (pi?.get(k) ?: im)
            de[j][k] = dr * dr + di * di
        }
        ringPos = (ringPos + 1) % win
        ringCount = min(ringCount + 1, win)
        for (k in 0 until nb) {
            rRe[j][k] = xRe[j][k] - sumRe[k] / ringCount
            rIm[j][k] = xIm[j][k] - sumIm[k] / ringCount
        }
        prevRe = xRe[j].copyOf()
        prevIm = xIm[j].copyOf()
        inSecond++
        if (inSecond == fps) {
            oneSecond()
            inSecond = 0
        }
    }

    fun finish() {
        if (active) closeBurst()
    }

    private fun oneSecond() {
        val s = second
        val tEnd = (s + 1).toDouble()
        // 10 hz block means and per-second sums
        val de10 = Array(per) { DoubleArray(nb) }
        val eSec = DoubleArray(nb)
        val circS = Array(9) { DoubleArray(nb) }
        val s1Re = DoubleArray(nb)
        val s1Im = DoubleArray(nb)
        for (k in 0 until nb) {
            for (m in 0 until per) {
                var ar = 0.0
                var ai = 0.0
                var ad = 0.0
                for (q in 0 until dec) {
                    val f = m * dec + q
                    ar += rRe[f][k]
                    ai += rIm[f][k]
                    ad += de[f][k]
                }
                de10[m][k] = ad / dec
                val yr = lockFiltRe[k].step(ar / dec)
                val yi = lockFiltIm[k].step(ai / dec)
                eSec[k] += yr * yr + yi * yi
            }
            var sx = 0.0; var sy = 0.0; var sxx = 0.0; var syy = 0.0; var sxy = 0.0
            var sxr = 0.0; var syr = 0.0; var sr = 0.0
            for (f in 0 until fps) {
                val x = xRe[f][k]
                val y = xIm[f][k]
                val r = x * x + y * y
                sx += x; sy += y; sxx += x * x; syy += y * y; sxy += x * y
                sxr += x * r; syr += y * r; sr += r
            }
            circS[0][k] = fps.toDouble(); circS[1][k] = sx; circS[2][k] = sy; circS[3][k] = sxx
            circS[4][k] = syy; circS[5][k] = sxy; circS[6][k] = sxr; circS[7][k] = syr; circS[8][k] = sr
            s1Re[k] = sx
            s1Im[k] = sy
        }
        // ---- step 7: breathing
        val breath = DoubleArray(per) { Double.NaN }
        val quality = BooleanArray(per)
        var circleOk = false
        val lk = lock
        if (lk != null && state == IN_BED) {
            val c = center(lk, s)
            circleOk = c.third
            val cum = DoubleArray(fps)
            var u = unwrapped
            var prev = prevAng
            for (f in 0 until fps) {
                val zr = if (circleOk) xRe[f][lk] - c.first else rRe[f][lk]
                val zi = if (circleOk) xIm[f][lk] - c.second else rIm[f][lk]
                val ang = atan2(zi, zr)
                val pv = prev ?: ang
                val d = (ang - pv + PI).mod(2 * PI) - PI
                u += d
                cum[f] = u
                prev = ang
            }
            prevAng = prev
            unwrapped = u
            val settled = (s - lockChangedS) >= p.lockSettleS
            for (m in 0 until per) {
                var acc = 0.0
                for (q in 0 until dec) acc += cum[m * dec + q]
                breath[m] = p.displacementMm(breathFilt.step(acc / dec))
                quality[m] = settled
            }
        }
        // ---- step 8: motion
        val motion = DoubleArray(per) { Double.NaN }
        val base = binBase
        if (base != null) {
            for (m in 0 until per) {
                val prof = DoubleArray(nb) { de10[m][it] / base[it] }
                var v = 0.0
                for (k in 0 until nb) v += prof[k]
                motion[m] = v
                motionSample(s * per + m, v, prof)
            }
        }
        for (m in 0 until per) {
            val row = ((dcount + m) % dhist.size).toInt()
            System.arraycopy(de10[m], 0, dhist[row], 0, nb)
        }
        dcount += per
        if ((s + 1) % p.motionUpdateS == 0 && (s + 1) >= p.motionWarmupS) updateMotionBaseline(tEnd)
        // ---- presence
        val slot = s % p.presenceWindowS
        for (k in 0 until nb) {
            presS1Re[slot][k] = s1Re[k]; presS1Im[slot][k] = s1Im[k]; presS2[slot][k] = circS[8][k]
        }
        val cnt = (min(s + 1, p.presenceWindowS) * fps).toDouble()
        val v = DoubleArray(nb)
        for (k in 0 until nb) {
            var a = 0.0; var b = 0.0; var c2 = 0.0
            for (w in 0 until p.presenceWindowS) { a += presS1Re[w][k]; b += presS1Im[w][k]; c2 += presS2[w][k] }
            val mr = a / cnt
            val mi = b / cnt
            v[k] = max(c2 / cnt - (mr * mr + mi * mi), 0.0)
        }
        val noise = Stats.median(v)
        val presence = lock?.let { l -> (0 until nb).filter { abs(it - l) <= zone }.maxOf { v[it] } } ?: Double.NaN
        bedExitStep(tEnd, v, presence, noise)
        // ---- circle sums and lock
        for (q in 0 until 9) System.arraycopy(circS[q], 0, circ[s % CIRCLE_WINDOW_S][q], 0, nb)
        System.arraycopy(eSec, 0, lockEnergy[s % p.lockWindowS], 0, nb)
        if ((s + 1) >= p.lockWindowS && state == IN_BED) {
            val e30 = DoubleArray(nb)
            for (w in 0 until p.lockWindowS) for (k in 0 until nb) e30[k] += lockEnergy[w][k]
            var best = 0
            for (k in 1 until nb) if (e30[k] > e30[best]) best = k
            val l = lock
            if (l == null) setLock(best, s + 1)
            else if (best != l) {
                if (best == challenger) challengerS++ else { challenger = best; challengerS = 1 }
                if (challengerS >= p.lockSwitchS) setLock(best, s + 1)
            } else { challenger = -1; challengerS = 0 }
            partner = partnerFrom(e30)
        }
        listener?.invoke(SecondOutput(s, breath, motion, quality, lock?.let { it + k0 } ?: -1,
            if (partner < 0) -1 else partner + k0, presence, noise, state, circleOk))
        second++
    }

    private fun center(b: Int, s: Int): Triple<Double, Double, Boolean> {
        val have = min(s, CIRCLE_WINDOW_S)
        if (have >= 10) {
            val sums = DoubleArray(9)
            val slots = if (have == CIRCLE_WINDOW_S) (0 until CIRCLE_WINDOW_S).toList()
            else (0 until have).map { Math.floorMod(s - 1 - it, CIRCLE_WINDOW_S) }
            for (w in slots) for (q in 0 until 9) sums[q] += circ[w][q][b]
            val (cx, cy, ok) = circleCenter(sums)
            if (ok) {
                circLastBin = b; circLastX = cx; circLastY = cy; circLastS = s
                return Triple(cx, cy, true)
            }
        }
        if (circLastBin == b && s - circLastS <= CIRCLE_HOLD_S) return Triple(circLastX, circLastY, true)
        return Triple(0.0, 0.0, false)
    }

    private fun setLock(b: Int, s: Int) {
        lock = b
        challenger = -1
        challengerS = 0
        lockChangedS = s
    }

    private fun partnerFrom(e30: DoubleArray): Int {
        val l = lock ?: return -1
        var best = -1
        for (k in 0 until nb) {
            if (abs(k - l) < p.partnerMinSepBins) continue
            if (best < 0 || e30[k] > e30[best]) best = k
        }
        if (best < 0) return -1
        return if (e30[best] >= p.partnerMinRatio * e30[l]) best else -1
    }

    private fun updateMotionBaseline(tEnd: Double) {
        val rows = dhist.filter { !it[0].isNaN() }
        val base = DoubleArray(nb) { k -> max(Stats.median(DoubleArray(rows.size) { rows[it][k] }), 1e-30) }
        binBase = base
        val m = DoubleArray(rows.size) { r -> var a = 0.0; for (k in 0 until nb) a += rows[r][k] / base[k]; a }
        val md = Stats.median(m)
        med = md
        mad = max(Stats.median(DoubleArray(m.size) { abs(m[it] - md) }), 1e-12)
    }

    private fun motionSample(m: Int, value: Double, prof: DoubleArray) {
        val md = med ?: return
        val thr = md + p.motionMadK * mad!!
        if (value > thr) {
            if (!active) {
                active = true
                bStart = m
                bPeak = 0.0
                bEnergy = 0.0
                bProfile = DoubleArray(nb)
                bLock = lock ?: -1
                bPartner = partner
            }
            bLast = m
            bPeak = max(bPeak, value)
            bEnergy += (value - md) * 0.1
            for (k in 0 until nb) bProfile[k] += prof[k]
        } else if (active && m - bLast >= (p.motionGapS * 10).roundToInt()) {
            closeBurst()
        }
    }

    private fun inPartner(k: Int, partner: Int) = partner >= 0 && abs(k - partner) <= zone

    private fun closeBurst() {
        active = false
        val startS = bStart / 10.0
        val endS = (bLast + 1) / 10.0
        if (endS - startS < p.motionMinS - 1e-9) return
        val tot = bProfile.sum().let { if (it == 0.0) 1e-12 else it }
        val l = bLock
        val pt = bPartner
        var chest = Double.NaN
        var sleeper = Double.NaN
        if (l >= 0) {
            chest = (0 until nb).filter { abs(it - l) <= zone }.sumOf { bProfile[it] } / tot
            sleeper = (0 until nb).filter { it >= l - zone && it <= l + legBins && !inPartner(it, pt) }.sumOf { bProfile[it] } / tot
        }
        val pz = if (pt >= 0) (0 until nb).filter { inPartner(it, pt) }.sumOf { bProfile[it] } / tot else 0.0
        var cen = 0.0
        for (k in 0 until nb) cen += bProfile[k] * k
        val b = Burst(startS, endS, bPeak, (bPeak - med!!) / mad!!, bEnergy, med!!, mad!!,
            if (l >= 0) l + k0 else -1, if (pt >= 0) pt + k0 else -1, cen / tot + k0, chest, sleeper, pz)
        bursts.add(b)
        onBurst?.invoke(b)
        lastBurstEnd = endS
        if (b.durationS >= p.largeMotionMinS - 1e-9 && b.peakRel >= p.largeMotionMadK) largeEnd = endS
    }

    private fun bedExitStep(t: Double, v: DoubleArray, presence: Double, noise: Double) {
        val l = lock ?: return
        if (state == IN_BED) {
            val quiet = !active && (t - p.presenceWindowS >= lastBurstEnd)
            val occ = occLog?.let { exp(it) } ?: 0.0
            val thr = max(p.emptyNoiseK * noise, p.emptyOccupiedFrac * occ)
            if (quiet && largeEnd == null && presence >= p.exitArmK * noise) {
                val alpha = 1.0 - exp(-1.0 / p.occupiedTauS)
                val lp = ln(max(presence, 1e-300))
                occLog = occLog?.let { it + alpha * (lp - it) } ?: lp
            }
            val armed = occ >= p.exitArmK * noise
            if (largeEnd != null && !armed) largeEnd = null
            val le = largeEnd
            if (le != null) {
                if (t - le > p.bedExitSearchS) largeEnd = null
                else if (quiet && t - p.bedExitEmptyS >= le && presence < thr) {
                    val e = BedExit(t, le, presence, thr, l + k0)
                    exits.add(e)
                    onExit?.invoke(e)
                    state = OUT_OF_BED
                    exitLock = l; exitPartner = partner; exitOcc = occ
                    largeEnd = null
                    returnRun = 0
                    challenger = -1; challengerS = 0
                }
            }
        } else {
            var best = -1
            for (k in 0 until nb) {
                if (abs(k - exitLock) > zone + 1 || inPartner(k, exitPartner)) continue
                if (best < 0 || v[k] > v[best]) best = k
            }
            val thr = max(p.emptyNoiseK * noise, p.returnOccupiedFrac * exitOcc)
            if (best >= 0 && v[best] >= thr) {
                if (returnRun == 0) returnStart = t - 1.0
                returnRun++
                if (returnRun >= p.returnHoldS) {
                    returns.add(returnStart)
                    onReturn?.invoke(returnStart)
                    state = IN_BED
                    setLock(best, t.toInt())
                    returnRun = 0
                }
            } else returnRun = 0
        }
    }
}

/** kasa least-squares circle fit from running sums; see python circle_center. */
fun circleCenter(sums: DoubleArray, maxRatio: Double = Chain.CIRCLE_MAX_RATIO): Triple<Double, Double, Boolean> {
    val n = sums[0]
    if (n < 10) return Triple(0.0, 0.0, false)
    val mx = sums[1] / n
    val my = sums[2] / n
    val cxx = sums[3] / n - mx * mx
    val cyy = sums[4] / n - my * my
    val cxy = sums[5] / n - mx * my
    val mr = sums[8] / n
    val cxr = sums[6] / n - mx * mr
    val cyr = sums[7] / n - my * mr
    val det = cxx * cyy - cxy * cxy
    val spread2 = cxx + cyy
    if (spread2 <= 0 || det <= 1e-12 * spread2 * spread2) return Triple(0.0, 0.0, false)
    val cx = 0.5 * (cxr * cyy - cyr * cxy) / det
    val cy = 0.5 * (cyr * cxx - cxr * cxy) / det
    val r2 = (mx - cx) * (mx - cx) + (my - cy) * (my - cy) + spread2
    return Triple(cx, cy, r2 <= maxRatio * maxRatio * spread2)
}
