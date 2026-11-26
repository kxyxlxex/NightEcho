package org.nightecho.app.sonar

import android.content.Context
import org.json.JSONObject
import kotlin.math.PI
import kotlin.math.roundToInt

/**
 * every sonar constant, read from sonar_params_<mode>.json written by
 * `nightecho export` so the phone uses the same filter taps as python.
 */
class SonarParams(json: String) {
    private val root = JSONObject(json)
    private val c = root.getJSONObject("config")
    private val d = root.getJSONObject("derived")

    val mode: String = c.getString("mode")
    val fs: Int = c.getInt("fs")
    val f0: Double = c.getDouble("f0")
    val f1: Double = c.getDouble("f1")
    val chirpS: Double = c.getDouble("chirp_s")
    val alignSeconds: Double = c.getDouble("align_seconds")
    val nBins: Int = c.getInt("n_bins")
    val clutterWindowS: Double = c.getDouble("clutter_window_s")
    val lockWindowS: Int = c.getInt("lock_window_s")
    val lockSwitchS: Int = c.getInt("lock_switch_s")
    val partnerMinSepBins: Int = c.getInt("partner_min_sep_bins")
    val partnerMinRatio: Double = c.getDouble("partner_min_ratio")
    val zoneHalfwidthBins: Int = c.getInt("zone_halfwidth_bins")
    val lockSettleS: Double = c.getDouble("lock_settle_s")
    val motionMadK: Double = c.getDouble("motion_mad_k")
    val motionMinS: Double = c.getDouble("motion_min_s")
    val motionGapS: Double = c.getDouble("motion_gap_s")
    val motionBaselineS: Int = c.getInt("motion_baseline_s")
    val motionUpdateS: Int = c.getInt("motion_update_s")
    val motionWarmupS: Int = c.getInt("motion_warmup_s")
    val largeMotionMinS: Double = c.getDouble("large_motion_min_s")
    val largeMotionMadK: Double = c.getDouble("large_motion_mad_k")
    val presenceWindowS: Int = c.getInt("presence_window_s")
    val bedExitEmptyS: Int = c.getInt("bed_exit_empty_s")
    val bedExitSearchS: Int = c.getInt("bed_exit_search_s")
    val emptyNoiseK: Double = c.getDouble("empty_noise_k")
    val emptyOccupiedFrac: Double = c.getDouble("empty_occupied_frac")
    val occupiedTauS: Double = c.getDouble("occupied_tau_s")
    val exitArmK: Double = c.getDouble("exit_arm_k")
    val returnHoldS: Int = c.getInt("return_hold_s")
    val returnOccupiedFrac: Double = c.getDouble("return_occupied_frac")

    val nChirp: Int = d.getInt("n_chirp")
    val rangeBinM: Double = d.getDouble("range_bin_m")
    val wavelengthM: Double = d.getDouble("wavelength_m")
    val kMin: Int = d.getInt("k_min")
    val kMax: Int = d.getInt("k_max")
    val sweepRate: Double = d.getDouble("sweep_rate")

    val firRe: DoubleArray = doubles(root.getJSONArray("fir_real"))
    val firIm: DoubleArray = doubles(root.getJSONArray("fir_imag"))
    val taper: DoubleArray = doubles(root.getJSONArray("taper"))
    val breathSos: Array<DoubleArray> = root.getJSONArray("breath_sos_10hz").let { a ->
        Array(a.length()) { doubles(a.getJSONArray(it)) }
    }

    val frameRate: Double get() = 1.0 / chirpS
    val framesPerSecond: Int get() = frameRate.roundToInt()
    val framesPer10Hz: Int get() = (frameRate / 10).roundToInt()

    fun displacementMm(phase: Double): Double = phase * wavelengthM / (4.0 * PI) * 1000.0

    companion object {
        fun fromAssets(context: Context, mode: String = "adult"): SonarParams =
            SonarParams(context.assets.open("sonar_params_$mode.json").bufferedReader().use { it.readText() })

        private fun doubles(a: org.json.JSONArray) = DoubleArray(a.length()) { a.getDouble(it) }
    }
}
