package org.nightecho.app.ui

import android.Manifest
import android.content.Context
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.RadioButton
import androidx.compose.material3.Slider
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.unit.dp
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import org.json.JSONObject
import org.nightecho.app.SonarService
import org.nightecho.app.alerts.CaregiverRegistration
import org.nightecho.app.analysis.AutismModule
import org.nightecho.app.analysis.DementiaModule
import org.nightecho.app.data.AppDatabase
import org.nightecho.app.data.IntakeEntity
import org.nightecho.app.data.NightEntity
import org.nightecho.app.data.StudyExport
import org.nightecho.app.ml.Stager
import org.nightecho.app.sonar.AudioEngine

private fun prefs(c: Context) = c.getSharedPreferences("settings", Context.MODE_PRIVATE)

@Composable
fun Screen(title: String, content: @Composable () -> Unit) {
    Column(Modifier.padding(16.dp).verticalScroll(rememberScrollState()), verticalArrangement = Arrangement.spacedBy(12.dp)) {
        Text(title, style = MaterialTheme.typography.headlineSmall)
        content()
    }
}

@Composable
fun InfoCard(text: String) = Card(Modifier.fillMaxWidth()) { Text(text, Modifier.padding(12.dp)) }

@Composable
fun HomeScreen(go: (String) -> Unit) {
    val ctx = LocalContext.current
    val running by SonarService.session.collectAsState()
    Screen("NightEcho") {
        InfoCard("Research prototype. NightEcho estimates risk and describes sleep; it does not diagnose. " +
            "Keep the phone plugged in on the nightstand, never under a pillow.")
        if (!Stager.available(ctx)) InfoCard("Sleep-staging model not installed yet. Run `nightecho export` after training; " +
            "breathing, movement and bed-exit alerts still work.")
        Button({ go(if (running != null) "night" else "setup") }, Modifier.fillMaxWidth()) {
            Text(if (running != null) "Night in progress" else "Setup check, then start a night")
        }
        listOf("summary" to "Morning summary", "trends" to "Weekly trends", "caregiver" to "Caregiver alerts",
            "pediatric" to "Pediatric mode", "intake" to "Intake questions", "privacy" to "Privacy and data")
            .forEach { (r, l) -> OutlinedButton({ go(r) }, Modifier.fillMaxWidth()) { Text(l) } }
    }
}

@Composable
fun SetupScreen(go: (String) -> Unit) {
    val ctx = LocalContext.current
    val scope = rememberCoroutineScope()
    val p = prefs(ctx)
    var volume by remember { mutableStateOf(p.getFloat("volume", 0.2f)) }
    var result by remember { mutableStateOf<SetupResult?>(null) }
    var busy by remember { mutableStateOf(false) }
    val mode = p.getString("mode", "adult")!!
    var micOk by remember { mutableStateOf(AudioEngine.micAllowed(ctx)) }
    val askMic = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { micOk = it }
    Screen("Setup check") {
        if (!micOk) {
            InfoCard("NightEcho needs the microphone to hear its sonar echoes. Sound is processed on the phone " +
                "and never saved. If the request does not appear, allow the microphone in the phone's app settings.")
            Button({ askMic.launch(Manifest.permission.RECORD_AUDIO) }) { Text("Allow the microphone") }
            return@Screen
        }
        Text("Place the phone 0.3-1 m from your chest, speaker facing you. Lie still for 8 seconds.")
        Text("Volume ${"%.2f".format(volume)} (keep it low; pets hear above 22 kHz)")
        Slider(volume, { volume = it; p.edit().putFloat("volume", it).apply() }, valueRange = 0.02f..0.6f)
        Button({ busy = true; scope.launch { result = runSetupCheck(ctx, mode, volume); busy = false } }, enabled = !busy) {
            Text(if (busy) "Listening..." else "Run setup check")
        }
        result?.let {
            InfoCard("Direct path: ${if (it.directPathVisible) "visible" else "weak"} (peak ratio ${"%.1f".format(it.peakRatio)})\n" +
                "Distance: ${it.distanceM?.let { d -> "%.2f m".format(d) } ?: "unknown"}\n${it.advice}")
        }
        Button({ SonarService.start(ctx, mode, volume); go("night") }) { Text("Start night ($mode mode)") }
    }
}

@Composable
fun NightScreen(go: (String) -> Unit) {
    val ctx = LocalContext.current
    val session by SonarService.session.collectAsState()
    var tick by remember { mutableStateOf(0) }
    LaunchedEffect(Unit) { while (true) { delay(1000); tick++ } }
    Screen("Night in progress") {
        val s = session
        val error by SonarService.startError.collectAsState()
        if (s == null) {
            Text(error ?: "Not running.")
            return@Screen
        }
        val live = s.live
        tick.let { }
        if (s.audioFailed) InfoCard("The microphone stopped, perhaps because another app is using it. " +
            "Stop the night and start it again.")
        InfoCard("Time: ${live.seconds / 60} min\nIn bed: ${live.inBed}\nLocked range: ${"%.2f".format(live.lockedRangeM)} m\n" +
            "REM probability (provisional): ${"%.2f".format(live.remProb)}\nBed exits: ${live.exits}\n" +
            "Audio source: ${live.source}\nDropped frames: ${"%.3f".format(live.droppedFraction * 100)}%")
        if (s.mode == "pediatric") OutlinedButton({ s.lightsOutS = live.seconds.toDouble() }) { Text("Lights out now") }
        Button({ SonarService.stop(ctx); go("summary") }) { Text("Stop and analyse") }
    }
}

@Composable
fun SummaryScreen() {
    val ctx = LocalContext.current
    val scope = rememberCoroutineScope()
    var exportError by remember { mutableStateOf("") }
    var night by remember { mutableStateOf<NightEntity?>(null) }
    var screen by remember { mutableStateOf<String?>(null) }
    val last by SonarService.lastNight.collectAsState()
    LaunchedEffect(last) {
        val db = AppDatabase.get(ctx).nights()
        night = db.recent(1).firstOrNull()
        screen = db.get("rbd_screen")
    }
    Screen("Morning summary") {
        val n = night ?: run { Text("No nights recorded yet."); return@Screen }
        val sleep = JSONObject(n.sleepSummaryJson)
        InfoCard("Night of ${n.date}: ${"%.1f".format(n.hours)} h recorded\n" +
            "Total sleep: ${"%.0f".format(sleep.optDouble("tst_min"))} min, awakenings: ${sleep.optInt("awakenings")}\n" +
            "Wake after sleep onset: ${"%.0f".format(sleep.optDouble("waso_min"))} min\n" +
            "Bed exits: ${n.bedExits} (${"%.0f".format(n.minutesOut)} min out of bed)\n" +
            "Valid night for screening: ${n.valid}\nDropped frames: ${"%.3f".format(n.droppedFrameFraction * 100)}%, " +
            "max battery ${"%.1f".format(n.maxBatteryTempC)} C")
        OutlinedButton({
            scope.launch {
                exportError = runCatching { ctx.startActivity(StudyExport.shareIntent(ctx, n)) }
                    .exceptionOrNull()?.let { "Export failed: ${it.message}" } ?: ""
            }
        }, Modifier.fillMaxWidth()) { Text("Export this night for the study (CSV)") }
        Text("Shares event times and the breathing rate per 30 s for this night, only where you send it. No audio.",
            style = MaterialTheme.typography.bodySmall)
        if (exportError.isNotBlank()) Text(exportError)
        val sc = screen?.let { JSONObject(it) }
        InfoCard(when {
            sc == null -> "Dream-enactment screening needs at least 7 valid nights."
            !sc.optBoolean("validated", false) -> "This build's screening model has not passed validation, so its " +
                "result means nothing yet and is not shown. Do not use this app to decide about a sleep study."
            sc.getBoolean("refer") -> "Your nights show a higher-than-usual pattern of movement in dream sleep. " +
                "This is a risk estimate, not a diagnosis. A sleep specialist can check it with a video sleep study."
            else -> "No higher-risk pattern found. Consider re-screening in 12 months."
        })
    }
}

@Composable
fun TrendsScreen() {
    val ctx = LocalContext.current
    val nights = remember { mutableStateListOf<NightEntity>() }
    LaunchedEffect(Unit) { nights.clear(); nights.addAll(AppDatabase.get(ctx).nights().recent(7).reversed()) }
    Screen("Weekly trends (descriptive, no diagnosis)") {
        for ((label, key) in listOf("Wake after sleep onset (min)" to "waso_min", "Awakenings" to "awakenings", "Sleep efficiency" to "efficiency")) {
            Text(label)
            val vals = nights.map { JSONObject(it.sleepSummaryJson).optDouble(key, 0.0) }
            val top = (vals.maxOrNull() ?: 1.0).coerceAtLeast(1e-6)
            val color = MaterialTheme.colorScheme.primary
            Canvas(Modifier.fillMaxWidth().height(80.dp)) {
                val w = size.width / maxOf(vals.size, 1)
                vals.forEachIndexed { i, v ->
                    val h = (v / top * size.height).toFloat()
                    drawRect(color, Offset(i * w + 4, size.height - h), Size(w - 8, h))
                }
            }
            Text(nights.joinToString("  ") { it.date.takeLast(5) }, style = MaterialTheme.typography.bodySmall)
        }
    }
}

@Composable
fun CaregiverScreen() {
    val ctx = LocalContext.current
    val p = prefs(ctx)
    val cp = ctx.getSharedPreferences(CaregiverRegistration.PREFS, Context.MODE_PRIVATE)
    var role by remember { mutableStateOf(cp.getString("role", "") ?: "") }
    var household by remember { mutableStateOf(p.getString("household", "") ?: "") }
    var secret by remember { mutableStateOf(p.getString("secret", "") ?: "") }
    var quiet by remember { mutableStateOf(p.getString("quiet_hours", "") ?: "") }
    var delayS by remember { mutableStateOf(p.getFloat("alert_delay_s", 0f).toString()) }
    var second by remember { mutableStateOf(p.getBoolean("second_caregiver", false)) }
    var status by remember { mutableStateOf("") }
    Screen("Caregiver alerts") {
        InfoCard("Bed-exit alerts are a convenience, not a medical alarm, until testing proves them reliable. " +
            "Alerts go through your relay server with Firebase Cloud Messaging. Use the same household id and " +
            "secret on the sleeper's phone and on each caregiver's phone.")
        Text("This phone is", style = MaterialTheme.typography.titleSmall)
        for ((value, label) in listOf("" to "the sleeper's phone (it sends alerts)",
                                      "primary" to "the first caregiver's phone",
                                      "secondary" to "the second caregiver's phone")) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                RadioButton(role == value, { role = value })
                Text(label)
            }
        }
        OutlinedTextField(household, { household = it.trim() }, label = { Text("Household id") })
        OutlinedTextField(secret, { secret = it.trim() }, label = { Text("Shared secret") })
        if (role.isEmpty()) {
            OutlinedTextField(quiet, { quiet = it }, label = { Text("Quiet hours, e.g. 22:00-23:30") })
            OutlinedTextField(delayS, { delayS = it }, label = { Text("Alert delay (s)") },
                keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Number))
            Row(verticalAlignment = Alignment.CenterVertically) {
                Text("Alert a second caregiver if no reply"); Spacer(Modifier.padding(8.dp)); Switch(second, { second = it })
            }
        }
        Button({
            if (DementiaModule.parseQuietHours(quiet) == null) {
                status = "Quiet hours must look like 22:00-23:30 (several ranges separated by commas)."
                return@Button
            }
            p.edit().putString("household", household).putString("secret", secret).putString("quiet_hours", quiet)
                .putFloat("alert_delay_s", delayS.toFloatOrNull()?.coerceAtLeast(0f) ?: 0f)
                .putBoolean("second_caregiver", second).apply()
            cp.edit().putString("household", household).putString("secret", secret).putString("role", role).apply()
            status = if (role.isEmpty()) "Saved." else "Registering with the relay..."
            CaregiverRegistration.registerNow(ctx) { status = it }
        }) { Text("Save") }
        if (status.isNotBlank()) Text(status)
        val delay = cp.getString("last_delay_s", "")
        if (role.isNotEmpty() && !delay.isNullOrBlank()) Text("Last alert reached this phone after $delay s")
    }
}

@Composable
fun PediatricScreen() {
    val ctx = LocalContext.current
    val scope = rememberCoroutineScope()
    val p = prefs(ctx)
    var on by remember { mutableStateOf(p.getString("mode", "adult") == "pediatric") }
    val reacted = remember { mutableStateListOf<Boolean>() }
    var playing by remember { mutableStateOf(false) }
    var result by remember { mutableStateOf<AutismModule.Audibility?>(null) }
    Screen("Pediatric mode") {
        Row { Text("Pediatric mode (20-22 kHz, lower volume)"); Spacer(Modifier.padding(8.dp))
            Switch(on, { on = it; p.edit().putString("mode", if (it) "pediatric" else "adult").apply() }) }
        InfoCard("Audibility check, with a parent's permission and the child's assent: play the sweep while your child " +
            "is awake and watch for any reaction. The night volume is set one step below the first reaction.")
        val levels = AutismModule.LEVELS_DB
        val i = reacted.size
        if (i < levels.size && result == null) {
            Text("Step ${i + 1} of ${levels.size}: ${levels[i]} dB")
            Button({ playing = true; scope.launch { playLevel(ctx, levels[i]); playing = false } }, enabled = !playing) {
                Text(if (playing) "Playing..." else "Play 10 s")
            }
            fun finish() {
                val r = AutismModule.audibilityResult(levels, reacted)
                r.nightLevelDb?.let { p.edit().putFloat("volume", Math.pow(10.0, it / 20.0).toFloat()).apply() }
                result = r
            }
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                OutlinedButton({ reacted.add(false); if (reacted.size == levels.size) finish() }, enabled = !playing) { Text("No reaction") }
                OutlinedButton({ reacted.add(true); finish() }, enabled = !playing) { Text("Reaction seen") }
            }
        } else {
            result?.let { r -> InfoCard(r.advice + (r.nightLevelDb?.let { "\nNight level: $it dB" } ?: "")) }
        }
    }
}

@Composable
fun IntakeScreen() {
    val ctx = LocalContext.current
    val scope = rememberCoroutineScope()
    var age by remember { mutableStateOf("") }
    var meds by remember { mutableStateOf("") }
    var antidep by remember { mutableStateOf(false) }
    var rbd1q by remember { mutableStateOf(false) }
    LaunchedEffect(Unit) {
        AppDatabase.get(ctx).nights().intake()?.let {
            age = it.age?.toString() ?: ""; meds = it.medications; antidep = it.antidepressant == true; rbd1q = it.rbd1q == true
        }
    }
    Screen("Intake questions") {
        OutlinedTextField(age, { age = it }, label = { Text("Age") }, keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Number))
        OutlinedTextField(meds, { meds = it }, label = { Text("Medications") })
        Row { Text("Taking an antidepressant"); Spacer(Modifier.padding(8.dp)); Switch(antidep, { antidep = it }) }
        Text("Have you ever been told, or suspected yourself, that you seem to \"act out your dreams\" while asleep " +
            "(for example, punching, flailing your arms in the air, making running movements)?")
        Row { Text(if (rbd1q) "Yes" else "No"); Spacer(Modifier.padding(8.dp)); Switch(rbd1q, { rbd1q = it }) }
        Button({ scope.launch { AppDatabase.get(ctx).nights().saveIntake(IntakeEntity(1, age.toIntOrNull(), antidep, rbd1q, meds)) } }) {
            Text("Save")
        }
    }
}

@Composable
fun PrivacyScreen() {
    val ctx = LocalContext.current
    val p = prefs(ctx)
    var upload by remember { mutableStateOf(p.getBoolean("upload_opt_in", false)) }
    Screen("Privacy and data") {
        InfoCard("Raw audio is never saved or uploaded. Only event labels, timestamps and nightly features are kept, " +
            "in an encrypted database on this phone. Health data is never used for advertising.")
        Row { Text("Share de-identified nightly features with the research team"); Spacer(Modifier.padding(8.dp))
            Switch(upload, { upload = it; p.edit().putBoolean("upload_opt_in", it).apply() }) }
        Text(if (upload) "Your choice is saved. Nothing is sent automatically: a night leaves this phone only when " +
            "you export it from the morning summary." else "Nothing leaves this phone unless you export a night yourself.")
    }
}
