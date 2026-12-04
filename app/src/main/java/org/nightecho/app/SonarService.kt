package org.nightecho.app

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.PowerManager
import androidx.core.app.NotificationCompat
import androidx.core.app.ServiceCompat
import androidx.lifecycle.LifecycleService
import androidx.lifecycle.lifecycleScope
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.launch
import org.nightecho.app.analysis.CaregiverSettings
import org.nightecho.app.analysis.DementiaModule
import org.nightecho.app.data.NightEntity
import org.nightecho.app.sonar.AudioEngine

/**
 * foreground service that keeps sonar running all night with the screen off
 * (step 8.4). the phone should be plugged in on the nightstand.
 */
class SonarService : LifecycleService() {
    companion object {
        const val CHANNEL = "night_monitor"
        val session = MutableStateFlow<NightSession?>(null)
        val lastNight = MutableStateFlow<NightEntity?>(null)
        /** why the last start failed, shown on the night screen. */
        val startError = MutableStateFlow<String?>(null)

        fun start(context: Context, mode: String, volume: Float) {
            startError.value = null
            context.startForegroundService(Intent(context, SonarService::class.java)
                .putExtra("mode", mode).putExtra("volume", volume))
        }

        fun stop(context: Context) {
            context.startService(Intent(context, SonarService::class.java).setAction("stop"))
        }
    }

    private var wakeLock: PowerManager.WakeLock? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        super.onStartCommand(intent, flags, startId)
        if (intent?.action == "stop") {
            val s = session.value
            lifecycleScope.launch {
                lastNight.value = s?.stop()
                session.value = null
                wakeLock?.let { if (it.isHeld) it.release() }
                wakeLock = null
                ServiceCompat.stopForeground(this@SonarService, ServiceCompat.STOP_FOREGROUND_REMOVE)
                stopSelf()
            }
            return START_NOT_STICKY
        }
        if (session.value != null) return START_STICKY
        try {
            ServiceCompat.startForeground(this, 1, notification(), ServiceInfo.FOREGROUND_SERVICE_TYPE_MICROPHONE)
        } catch (e: SecurityException) {
            return fail("NightEcho needs the microphone permission.")
        }
        if (!AudioEngine.micAllowed(this)) return fail("NightEcho needs the microphone permission.")
        wakeLock = getSystemService(PowerManager::class.java)
            .newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "nightecho:night").apply { acquire(12 * 3600 * 1000L) }
        val mode = intent?.getStringExtra("mode") ?: "adult"
        val volume = intent?.getFloatExtra("volume", 0.2f) ?: 0.2f
        val prefs = getSharedPreferences("settings", MODE_PRIVATE)
        val settings = CaregiverSettings(
            quietHours = DementiaModule.parseQuietHours(prefs.getString("quiet_hours", "") ?: "") ?: emptyList(),
            alertDelayS = prefs.getFloat("alert_delay_s", 0f).toDouble(),
            escalationS = prefs.getFloat("escalation_s", 120f).toDouble(),
            caregivers = if (prefs.getBoolean("second_caregiver", false)) listOf("primary", "secondary") else listOf("primary"),
        )
        val s = NightSession(this, mode, volume, settings, prefs.getString("household", null)?.takeIf { it.isNotBlank() },
            prefs.getString("secret", null)?.takeIf { it.isNotBlank() })
        try {
            s.start()
        } catch (e: IllegalStateException) {
            return fail("Could not open the microphone: ${e.message}. Close other recording apps and try again.")
        }
        startError.value = null
        session.value = s
        return START_STICKY
    }

    private fun fail(message: String): Int {
        startError.value = message
        wakeLock?.let { if (it.isHeld) it.release() }
        wakeLock = null
        ServiceCompat.stopForeground(this, ServiceCompat.STOP_FOREGROUND_REMOVE)
        stopSelf()
        return START_NOT_STICKY
    }

    private fun notification(): Notification {
        val nm = getSystemService(NotificationManager::class.java)
        nm.createNotificationChannel(NotificationChannel(CHANNEL, getString(R.string.monitor_channel), NotificationManager.IMPORTANCE_LOW))
        val open = PendingIntent.getActivity(this, 0, Intent(this, MainActivity::class.java), PendingIntent.FLAG_IMMUTABLE)
        return NotificationCompat.Builder(this, CHANNEL)
            .setSmallIcon(R.drawable.ic_moon)
            .setContentTitle(getString(R.string.monitor_title))
            .setContentText(getString(R.string.monitor_text))
            .setContentIntent(open)
            .setOngoing(true)
            .build()
    }
}
