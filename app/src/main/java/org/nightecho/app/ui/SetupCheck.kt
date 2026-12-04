package org.nightecho.app.ui

import android.content.Context
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.withContext
import org.nightecho.app.sonar.AudioEngine
import org.nightecho.app.sonar.Frame
import org.nightecho.app.sonar.Frontend
import org.nightecho.app.sonar.SonarParams
import kotlin.math.log10

data class SetupResult(val directPathVisible: Boolean, val peakRatio: Double, val distanceM: Double?,
                       val movingSnrDb: Double?, val advice: String)

/**
 * setup check (step 8.9): play and record for a few seconds, confirm the
 * direct speaker-to-microphone path, and find the strongest moving reflector
 * (the breathing chest) to report its distance.
 */
suspend fun runSetupCheck(context: Context, mode: String, volume: Float, seconds: Int = 8): SetupResult {
    val p = SonarParams.fromAssets(context, mode)
    val fe = Frontend(p)
    val frames = ArrayList<Frame>()
    val engine = AudioEngine(context, p, volume) { pcm ->
        synchronized(frames) { frames.addAll(fe.process(DoubleArray(pcm.size) { pcm[it].toDouble() })) }
    }
    try {
        engine.start()
    } catch (e: IllegalStateException) {
        engine.stop()
        return SetupResult(false, 0.0, null, null, "Could not open the microphone: ${e.message}. Allow it and close other recording apps.")
    }
    delay(seconds * 1000L)
    engine.stop()
    return withContext(Dispatchers.Default) {
        val ratio = fe.alignPeakRatio ?: 0.0
        if (frames.size < 200) return@withContext SetupResult(false, ratio, null, null, "No sonar frames: check that the volume is up and the microphone is free.")
        val dyn = DoubleArray(p.nBins)
        for (k in p.kMin..p.kMax) {
            var mr = 0.0; var mi = 0.0
            for (f in frames) { mr += f.re[k]; mi += f.im[k] }
            mr /= frames.size; mi /= frames.size
            var v = 0.0
            for (f in frames) { val a = f.re[k] - mr; val b = f.im[k] - mi; v += a * a + b * b }
            dyn[k] = v / frames.size
        }
        val win = (p.kMin..p.kMax).toList()
        val best = win.maxBy { dyn[it] }
        val med = win.map { dyn[it] }.sorted()[win.size / 2]
        val snr = 10 * log10(dyn[best] / (med + 1e-30))
        val dist = best * p.rangeBinM + 0.05
        val visible = ratio > 5
        val advice = when {
            !visible -> "The direct speaker-to-microphone path is weak. Raise the volume or try the narrow 18-20 kHz mode."
            snr < 6 -> "No clear breathing echo yet. Lie still facing the phone, 0.3-1 m away."
            dist > 1.2 -> "You are about ${"%.1f".format(dist)} m away. Move the phone closer (0.3-1 m)."
            else -> "Looks good: breathing echo at about ${"%.2f".format(dist)} m."
        }
        SetupResult(visible, ratio, dist, snr, advice)
    }
}

/** pediatric audibility check (step 6.6): play the sweep at one level for a short time. */
suspend fun playLevel(context: Context, levelDb: Double, seconds: Int = 10) {
    val p = SonarParams.fromAssets(context, "pediatric")
    val volume = Math.pow(10.0, levelDb / 20.0).toFloat()
    val engine = AudioEngine(context, p, volume, record = false) { }
    engine.start()
    delay(seconds * 1000L)
    engine.stop()
}
