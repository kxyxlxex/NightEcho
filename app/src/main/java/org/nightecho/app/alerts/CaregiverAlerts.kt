package org.nightecho.app.alerts

import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import androidx.core.app.NotificationCompat
import com.google.firebase.messaging.FirebaseMessagingService
import com.google.firebase.messaging.RemoteMessage
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import org.json.JSONObject
import org.nightecho.app.BuildConfig
import org.nightecho.app.R
import java.net.HttpURLConnection
import java.net.URL
import javax.crypto.Mac
import javax.crypto.spec.SecretKeySpec

/**
 * caregiver alerts through firebase cloud messaging (step 6.2). the sleeper's
 * phone posts a signed alert to the relay (server/relay.py); the relay sends
 * fcm messages to the caregivers and escalates to the second caregiver if the
 * first does not acknowledge. timestamps let us measure end-to-end delay.
 */
object AlertRelayClient {
    fun configured(): Boolean = BuildConfig.ALERT_RELAY_URL.isNotBlank()

    private fun sign(secret: String, body: String): String {
        val mac = Mac.getInstance("HmacSHA256")
        mac.init(SecretKeySpec(secret.toByteArray(), "HmacSHA256"))
        return mac.doFinal(body.toByteArray()).joinToString("") { "%02x".format(it) }
    }

    fun post(path: String, household: String, secret: String, payload: JSONObject): Int {
        val body = payload.put("household", household).toString()
        val conn = URL(BuildConfig.ALERT_RELAY_URL.trimEnd('/') + path).openConnection() as HttpURLConnection
        conn.requestMethod = "POST"
        conn.doOutput = true
        conn.connectTimeout = 5000
        conn.readTimeout = 5000
        conn.setRequestProperty("Content-Type", "application/json")
        conn.setRequestProperty("X-Signature", sign(secret, body))
        conn.outputStream.use { it.write(body.toByteArray()) }
        return conn.responseCode.also { conn.disconnect() }
    }

    fun sendBedExit(household: String, secret: String, eventId: String, detectedAtMs: Long, clock: String) {
        CoroutineScope(Dispatchers.IO).launch {
            runCatching {
                post("/v1/alerts", household, secret, JSONObject()
                    .put("event_id", eventId).put("kind", "bed_exit").put("detected_at_ms", detectedAtMs).put("clock", clock))
            }
        }
    }
}

const val ALERT_CHANNEL = "caregiver_alerts"

fun ensureAlertChannel(context: Context) {
    val nm = context.getSystemService(NotificationManager::class.java)
    nm.createNotificationChannel(NotificationChannel(ALERT_CHANNEL, "Caregiver alerts", NotificationManager.IMPORTANCE_HIGH))
}

/** runs on the caregiver's phone. */
class CaregiverMessagingService : FirebaseMessagingService() {
    override fun onNewToken(token: String) {
        getSharedPreferences("caregiver", MODE_PRIVATE).edit().putString("fcm_token", token).apply()
    }

    override fun onMessageReceived(message: RemoteMessage) {
        val data = message.data
        val received = System.currentTimeMillis()
        val detected = data["detected_at_ms"]?.toLongOrNull()
        val delayS = detected?.let { (received - it) / 1000.0 }
        getSharedPreferences("caregiver", MODE_PRIVATE).edit()
            .putString("last_delay_s", delayS?.toString() ?: "").apply()
        ensureAlertChannel(this)
        val ack = Intent(this, AckReceiver::class.java).putExtra("event_id", data["event_id"])
        val pi = PendingIntent.getBroadcast(this, 0, ack, PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT)
        val n = NotificationCompat.Builder(this, ALERT_CHANNEL)
            .setSmallIcon(R.drawable.ic_moon)
            .setContentTitle(getString(R.string.alert_title))
            .setContentText(getString(R.string.alert_text, data["clock"] ?: ""))
            .setPriority(NotificationCompat.PRIORITY_HIGH)
            .addAction(0, getString(R.string.alert_ack), pi)
            .setAutoCancel(true)
            .build()
        getSystemService(NotificationManager::class.java).notify(data["event_id"].hashCode(), n)
    }
}

class AckReceiver : BroadcastReceiver() {
    override fun onReceive(context: Context, intent: Intent) {
        val prefs = context.getSharedPreferences("caregiver", Context.MODE_PRIVATE)
        val household = prefs.getString("household", null) ?: return
        val secret = prefs.getString("secret", null) ?: return
        val id = intent.getStringExtra("event_id") ?: return
        CoroutineScope(Dispatchers.IO).launch {
            runCatching { AlertRelayClient.post("/v1/ack", household, secret, JSONObject().put("event_id", id)) }
        }
    }
}
