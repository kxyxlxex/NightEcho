package org.nightecho.app

import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.os.BatteryManager
import org.json.JSONObject
import org.nightecho.app.alerts.AlertRelayClient
import org.nightecho.app.analysis.AlertQueue
import org.nightecho.app.analysis.Breathing
import org.nightecho.app.analysis.CaregiverSettings
import org.nightecho.app.analysis.DementiaModule
import org.nightecho.app.analysis.DisturbanceDetector
import org.nightecho.app.analysis.NightFeatures
import org.nightecho.app.analysis.RbdNight
import org.nightecho.app.data.AppDatabase
import org.nightecho.app.data.EventEntity
import org.nightecho.app.data.NightEntity
import org.nightecho.app.data.StudyExport
import org.nightecho.app.ml.EpochBuffer
import org.nightecho.app.ml.RbdModel
import org.nightecho.app.ml.Stager
import org.nightecho.app.ml.VocalEvent
import org.nightecho.app.ml.VoiceBand
import org.nightecho.app.sonar.AudioEngine
import org.nightecho.app.sonar.BedExit
import org.nightecho.app.sonar.Chain
import org.nightecho.app.sonar.Frontend
import org.nightecho.app.sonar.SonarParams
import java.time.LocalDate
import java.time.LocalTime
import java.util.Collections
import java.util.concurrent.Executors

/** live numbers for the night screen. */
data class LiveState(val seconds: Int = 0, val breathMm: Double = Double.NaN, val lockedRangeM: Double = Double.NaN,
                     val inBed: Boolean = true, val remProb: Double = Double.NaN, val exits: Int = 0,
                     val source: String = "", val droppedFraction: Double = 0.0)

/**
 * one night of monitoring (steps 8.4-8.10): audio -> front end -> chain ->
 * epochs -> stager every 30 s, bed-exit alerts, voice labels, battery and
 * dropped-frame logging. stop() runs the morning analysis and stores only
 * features, labels and timestamps in the encrypted database.
 */
class NightSession(private val context: Context, val mode: String, volume: Float,
                   private val settings: CaregiverSettings, private val household: String?,
                   private val secret: String?) {
    private val params = SonarParams.fromAssets(context, mode)
    private val frontend = Frontend(params)
    private val chain = Chain(params)
    private val epochs = EpochBuffer()
    private val stager = if (Stager.available(context)) Stager(context) else null
    private val voice = if (VoiceBand.available(context)) VoiceBand(context) else null
    private val vocal = ArrayList<VocalEvent>()
    private val breath = ArrayList<Double>()
    private val lockBins = ArrayList<Int>()
    private val health: MutableList<EventEntity> = Collections.synchronizedList(ArrayList())
    private val worker = Executors.newSingleThreadExecutor()
    private val startMs = System.currentTimeMillis()
    private val startClockS = LocalTime.now().toSecondOfDay().toDouble()
    private val date = LocalDate.now().toString()
    private val alerts = AlertQueue(settings, startClockS)
    private var maxTempC = 0.0
    var lightsOutS = 0.0
    @Volatile var live = LiveState()
        private set

    private val engine = AudioEngine(context, params, volume) { pcm ->
        val copy = pcm.copyOf()
        worker.execute { onAudio(copy) }
    }

    init {
        chain.listener = { out ->
            for (m in out.breathMm.indices) {
                breath.add(out.breathMm[m])
                if (epochs.add(out.breathMm[m], out.motion[m], out.quality[m])) onEpoch()
            }
            lockBins.add(out.lockBin)
            live = live.copy(seconds = out.second + 1, breathMm = out.breathMm.last(),
                lockedRangeM = if (out.lockBin >= 0) out.lockBin * params.rangeBinM else Double.NaN,
                inBed = out.state == Chain.IN_BED, source = engine.source, droppedFraction = engine.droppedFraction())
            if ((out.second + 1) % 60 == 0) logHealth(out.second + 1.0)
            decideAlerts(out.second + 1.0)
        }
        chain.onExit = { e -> onBedExit(e) }
    }

    /** throws IllegalStateException if the microphone cannot be opened. */
    fun start() = engine.start()

    val audioFailed: Boolean get() = engine.failed

    private fun onAudio(pcm: FloatArray) {
        val x = DoubleArray(pcm.size) { pcm[it].toDouble() }
        for (f in frontend.process(x)) chain.process(f)
        voice?.process(pcm, vocal)
    }

    private fun onEpoch() {
        val p = stager?.latest(epochs.epochs) ?: return
        live = live.copy(remProb = p[2])
    }

    private fun onBedExit(e: BedExit) {
        live = live.copy(exits = chain.exits.size)
        alerts.add(e)
        decideAlerts(e.alertS)
    }

    private fun decideAlerts(nowS: Double) {
        for ((e, alert) in alerts.due(nowS, chain.returns)) {
            health.add(EventEntity(date = date, timeS = e.alertS, kind = "alert", label = alert.status, value = alert.sendS))
            if (alert.status == "sent" && household != null && secret != null && AlertRelayClient.configured()) {
                AlertRelayClient.sendBedExit(household, secret, "$date-${e.alertS.toLong()}",
                    startMs + (e.alertS * 1000).toLong(), DementiaModule.clock(startClockS, e.alertS),
                    escalate = settings.caregivers.size > 1) { code ->
                    // the relay's answer, so delivery problems show up in the night's log
                    AppDatabase.get(context).nights().addEvents(listOf(EventEntity(date = date, timeS = e.alertS,
                        kind = "alert_relay", label = code.toString(), value = alert.sendS)))
                }
            }
        }
    }

    private fun logHealth(t: Double) {
        val i = context.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
        val temp = (i?.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, 0) ?: 0) / 10.0
        maxTempC = maxOf(maxTempC, temp)
        health.add(EventEntity(date = date, timeS = t, kind = "battery_temp_c", label = "", value = temp))
        health.add(EventEntity(date = date, timeS = t, kind = "dropped_fraction", label = engine.source, value = engine.droppedFraction()))
    }

    /** stop audio, then analyse the night and store features only. */
    suspend fun stop(): NightEntity {
        engine.stop()
        worker.shutdown()
        worker.awaitTermination(10, java.util.concurrent.TimeUnit.SECONDS)
        chain.finish()
        // exits whose alert delay had not passed when monitoring stopped
        alerts.drain().forEach {
            health.add(EventEntity(date = date, timeS = it.alertS, kind = "alert", label = "not_sent_monitoring_stopped",
                value = it.alertS + settings.alertDelayS))
        }
        val nEp = epochs.epochs.size
        val probs = stager?.night(epochs.epochs)
        val pWake = DoubleArray(nEp) { probs?.get(it)?.get(0) ?: Double.NaN }
        val pRem = DoubleArray(nEp) { probs?.get(it)?.get(2) ?: Double.NaN }
        val dist = DisturbanceDetector.detect(breath.toDoubleArray())
        val night = if (probs != null) RbdNight.features(chain.bursts, pRem, pWake, dist, lockBins.toIntArray(),
            if (voice != null) vocal else null, stager!!.tau) else null
        val sleep = if (probs != null) DementiaModule.sleepSummary(pWake) else null
        val log = DementiaModule.outOfBedLog(chain.exits, chain.returns, nEp * 30.0)
        val db = AppDatabase.get(context).nights()
        val entity = NightEntity(
            date = date, startClockS = startClockS, mode = mode, hours = nEp / 120.0, rbdIndex = night?.rbdIndex,
            nightFeaturesJson = night?.let { jsonOf(mapOf(
                "rbd_index" to it.rbdIndex, "event_duration_median" to it.eventDurationMedian,
                "event_vigor_median" to it.eventVigorMedian, "vocal_overlap" to it.vocalOverlap,
                "second_half_share" to it.secondHalfShare, "nrem_rate" to it.nremRate,
                "nrem_periodicity" to it.nremPeriodicity, "sleep_hours" to it.sleepHours, "rem_hours" to it.remHours,
                "locked_sleep_frac" to it.lockedSleepFrac)).toString() } ?: "{}",
            sleepSummaryJson = sleep?.let { jsonOf(mapOf("tst_min" to it.tstMin, "waso_min" to it.wasoMin,
                "awakenings" to it.awakenings, "efficiency" to it.efficiency)).toString() } ?: "{}",
            bedExits = log.size, minutesOut = log.sumOf { it.minutesOut },
            droppedFrameFraction = engine.droppedFraction(), maxBatteryTempC = maxTempC,
            valid = night?.valid ?: false, lightsOutS = lightsOutS,
        )
        db.upsert(entity)
        val events = synchronized(health) { ArrayList<EventEntity>(health) }
        chain.bursts.forEach { events.add(EventEntity(date = date, timeS = it.startS, kind = "burst", label = "", value = it.peakRel)) }
        chain.exits.forEach { events.add(EventEntity(date = date, timeS = it.alertS, kind = "bed_exit", label = "", value = it.motionEndS)) }
        chain.returns.forEach { events.add(EventEntity(date = date, timeS = it, kind = "return", label = "", value = 0.0)) }
        vocal.forEach { events.add(EventEntity(date = date, timeS = it.timeS, kind = "vocal", label = it.label, value = it.score.toDouble())) }
        // breathing rate per 30 s epoch for the stage 2 belt comparison; epochs with too little signal are left out
        Breathing.epochRates(breath.toDoubleArray()).forEachIndexed { e, bpm ->
            if (bpm.isFinite()) events.add(EventEntity(date = date, timeS = e * 30.0, kind = StudyExport.EPOCH_KIND, label = "", value = bpm))
        }
        db.addEvents(events)
        updateScreening()
        return entity
    }

    /** after 7 valid nights, run the subject-level model (refer vs routine re-screen). */
    private suspend fun updateScreening() {
        val db = AppDatabase.get(context).nights()
        if (context.assets.list("")?.contains("rbd_model.json") != true) return
        val valid = db.recent(30).filter { it.valid }
        if (valid.size < RbdNight.MIN_VALID_NIGHTS) return
        val model = RbdModel(context.assets.open("rbd_model.json").bufferedReader().use { it.readText() })
        val nights = valid.map { n ->
            val j = JSONObject(n.nightFeaturesJson)
            NightFeatures(j.optDouble("rbd_index"), 0, 0, j.optDouble("event_duration_median"),
                j.optDouble("event_vigor_median"), j.optDouble("vocal_overlap"), j.optDouble("second_half_share"),
                j.optDouble("nrem_rate"), j.optDouble("nrem_periodicity"), j.optDouble("sleep_hours"),
                j.optDouble("rem_hours"), j.optDouble("locked_sleep_frac"), n.valid)
        }
        val intake = db.intake()
        val values = RbdNight.subjectFeatures(nights, intake?.age?.toDouble(), intake?.antidepressant, intake?.rbd1q)
        val x = model.vector(values)
        db.put(org.nightecho.app.data.SettingEntity("rbd_screen", jsonOf(mapOf(
            "risk" to model.risk(x), "refer" to model.refer(x), "nights" to valid.size, "date" to date,
            "validated" to model.validated)).toString()))
    }
}

/** json object that stores nan and infinity as null (android's org.json rejects them). */
fun jsonOf(values: Map<String, Any?>): JSONObject {
    val o = JSONObject()
    for ((k, v) in values) {
        o.put(k, when {
            v == null -> JSONObject.NULL
            v is Double && !v.isFinite() -> JSONObject.NULL
            else -> v
        })
    }
    return o
}
