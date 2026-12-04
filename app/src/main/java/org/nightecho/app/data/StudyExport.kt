package org.nightecho.app.data

import android.content.Context
import android.content.Intent
import android.net.Uri
import androidx.core.content.FileProvider
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File
import java.util.Locale

/**
 * exports one night for the team's stage 2 and 3 analyses (steps 9.4, 9.6):
 * app_events.csv (kind, time_s, label, value) and phone_epochs.csv
 * (epoch_start_s, phone_bpm), read by `nightecho bland-altman` and
 * `nightecho stage3`. times are seconds from the start of monitoring; the
 * first event row gives the wall-clock start. only labels, times and rates
 * leave the phone, and only when the user shares them.
 */
object StudyExport {
    const val EPOCH_KIND = "epoch_bpm"

    private fun num(v: Double): String = if (v.isFinite()) String.format(Locale.US, "%.4f", v) else ""

    private fun clock(s: Double): String {
        val t = (s % 86400).toInt()
        return String.format(Locale.US, "%02d:%02d:%02d", t / 3600, t % 3600 / 60, t % 60)
    }

    private fun quote(s: String): String = if (s.any { it == ',' || it == '"' || it == '\n' }) "\"" + s.replace("\"", "\"\"") + "\"" else s

    fun eventsCsv(startClockS: Double, events: List<EventEntity>): String {
        val sb = StringBuilder("kind,time_s,label,value\n")
        sb.append("session_start,0.0,").append(clock(startClockS)).append(',').append(num(startClockS)).append('\n')
        for (e in events.filter { it.kind != EPOCH_KIND }.sortedBy { it.timeS }) {
            sb.append(quote(e.kind)).append(',').append(num(e.timeS)).append(',').append(quote(e.label)).append(',')
                .append(num(e.value)).append('\n')
        }
        return sb.toString()
    }

    fun epochsCsv(events: List<EventEntity>): String {
        val sb = StringBuilder("epoch_start_s,phone_bpm\n")
        for (e in events.filter { it.kind == EPOCH_KIND }.sortedBy { it.timeS }) {
            sb.append(num(e.timeS)).append(',').append(num(e.value)).append('\n')
        }
        return sb.toString()
    }

    /** writes both files for the night and returns a share-sheet intent for them. */
    suspend fun shareIntent(context: Context, night: NightEntity): Intent = withContext(Dispatchers.IO) {
        val events = AppDatabase.get(context).nights().events(night.date)
        val dir = File(context.cacheDir, "exports").apply { mkdirs() }
        dir.listFiles()?.forEach { it.delete() }
        val files = listOf(
            File(dir, "nightecho_${night.date}_app_events.csv").apply { writeText(eventsCsv(night.startClockS, events)) },
            File(dir, "nightecho_${night.date}_phone_epochs.csv").apply { writeText(epochsCsv(events)) },
        )
        val uris = ArrayList<Uri>(files.map { FileProvider.getUriForFile(context, "${context.packageName}.exports", it) })
        val send = Intent(Intent.ACTION_SEND_MULTIPLE).setType("text/csv")
            .putParcelableArrayListExtra(Intent.EXTRA_STREAM, uris)
            .putExtra(Intent.EXTRA_SUBJECT, "NightEcho night ${night.date}")
            .addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        Intent.createChooser(send, "Export night ${night.date}")
    }
}
