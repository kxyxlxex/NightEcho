package org.nightecho.app.alerts

import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import androidx.core.app.NotificationCompat
import com.google.firebase.FirebaseApp
import com.google.firebase.messaging.FirebaseMessaging
import com.google.firebase.messaging.FirebaseMessagingService
import com.google.firebase.messaging.RemoteMessage
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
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

    /** one signed post; returns the http status. */
    fun post(path: String, household: String, secret: String, payload: JSONObject): Int {
        val body = payload.put("household", household).toString()
        val conn = URL(BuildConfig.ALERT_RELAY_URL.trimEnd('/') + path).openConnection() as HttpURLConnection
        try {
            conn.requestMethod = "POST"
            conn.doOutput = true
            conn.connectTimeout = 5000
            conn.readTimeout = 5000
            conn.setRequestProperty("Content-Type", "application/json")
            conn.setRequestProperty("X-Signature", sign(secret, body))
            conn.outputStream.use { it.write(body.toByteArray()) }
            return conn.responseCode
        } finally {
            conn.disconnect()
        }
    }

    /**
     * retries network errors and server errors (2, 4, 8, 16 s apart). the relay
     * ignores a repeat of an event it already delivered, so retrying is safe.
     * returns the last http status, or -1 if the relay was never reached.
     */
    suspend fun postWithRetry(path: String, household: String, secret: String, payload: JSONObject,
                              attempts: Int = 5): Int = withContext(Dispatchers.IO) {
        var code = -1
        var waitMs = 2000L
        for (i in 0 until attempts) {
            code = runCatching { post(path, household, secret, payload) }.getOrDefault(-1)
            if (code in 200..499) break
            if (i < attempts - 1) {
                delay(waitMs)
                waitMs *= 2
            }
        }
        code
    }

    fun sendBedExit(household: String, secret: String, eventId: String, detectedAtMs: Long, clock: String,
                    escalate: Boolean, onResult: suspend (Int) -> Unit = {}) {
        CoroutineScope(Dispatchers.IO).launch {
            val payload = JSONObject().put("event_id", eventId).put("kind", "bed_exit")
                .put("detected_at_ms", detectedAtMs).put("clock", clock).put("escalate", escalate)
            onResult(postWithRetry("/v1/alerts", household, secret, payload))
        }
    }
}

/** registers a caregiver's phone with the relay so it receives alerts. */
object CaregiverRegistration {
    const val PREFS = "caregiver"
    val ROLES = listOf("primary", "secondary")

    fun firebaseReady(context: Context): Boolean = FirebaseApp.getApps(context).isNotEmpty()

    /** gets this phone's fcm token, then registers it. onStatus gets one short line for the screen. */
    fun registerNow(context: Context, onStatus: (String) -> Unit) {
        val p = context.getSharedPreferences(PREFS, Context.MODE_PRIVATE)
        val household = p.getString("household", "").orEmpty()
        val secret = p.getString("secret", "").orEmpty()
        val role = p.getString("role", "").orEmpty()
        when {
            role !in ROLES -> return
            !AlertRelayClient.configured() -> onStatus("This build has no relay address (nightecho.relayUrl).")
            household.isBlank() || secret.isBlank() -> onStatus("Enter the household id and shared secret first.")
            !firebaseReady(context) -> onStatus("This build has no Firebase setup (google-services.json).")
            else -> FirebaseMessaging.getInstance().token
                .addOnSuccessListener { token -> send(context, household, secret, role, token, onStatus) }
                .addOnFailureListener { onStatus("Could not get a Firebase token: ${it.message}") }
        }
    }

    fun send(context: Context, household: String, secret: String, role: String, token: String,
             onStatus: (String) -> Unit) {
        context.getSharedPreferences(PREFS, Context.MODE_PRIVATE).edit().putString("fcm_token", token).apply()
        CoroutineScope(Dispatchers.IO).launch {
            val payload = JSONObject().put("role", role).put("token", token)
            val code = AlertRelayClient.postWithRetry("/v1/register", household, secret, payload, attempts = 3)
            onStatus(when (code) {
                200 -> "Registered as the ${if (role == "primary") "first" else "second"} caregiver."
                401 -> "The relay did not accept this household id and secret."
                -1 -> "Could not reach the relay."
                else -> "The relay answered with error $code."
            })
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
        val p = getSharedPreferences(CaregiverRegistration.PREFS, MODE_PRIVATE)
        p.edit().putString("fcm_token", token).apply()
        val role = p.getString("role", "").orEmpty()
        val household = p.getString("household", "").orEmpty()
        val secret = p.getString("secret", "").orEmpty()
        if (role in CaregiverRegistration.ROLES && household.isNotBlank() && secret.isNotBlank() &&
            AlertRelayClient.configured()) {
            CaregiverRegistration.send(this, household, secret, role, token) { }
        }
    }

    override fun onMessageReceived(message: RemoteMessage) {
        val data = message.data
        val eventId = data["event_id"] ?: return
        val received = System.currentTimeMillis()
        val detected = data["detected_at_ms"]?.toLongOrNull()
        val delayS = detected?.let { (received - it) / 1000.0 }
        getSharedPreferences(CaregiverRegistration.PREFS, MODE_PRIVATE).edit()
            .putString("last_delay_s", delayS?.toString() ?: "").apply()
        ensureAlertChannel(this)
        // one request code per event, so each notification's button acknowledges its own event
        val ack = Intent(this, AckReceiver::class.java).putExtra("event_id", eventId)
        val pi = PendingIntent.getBroadcast(this, eventId.hashCode(), ack,
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT)
        val text = if (data["escalated"] == "true") R.string.alert_text_escalated else R.string.alert_text
        val n = NotificationCompat.Builder(this, ALERT_CHANNEL)
            .setSmallIcon(R.drawable.ic_moon)
            .setContentTitle(getString(R.string.alert_title))
            .setContentText(getString(text, data["clock"] ?: ""))
            .setPriority(NotificationCompat.PRIORITY_HIGH)
            .setCategory(NotificationCompat.CATEGORY_ALARM)
            .addAction(0, getString(R.string.alert_ack), pi)
            .setAutoCancel(true)
            .build()
        getSystemService(NotificationManager::class.java).notify(eventId.hashCode(), n)
    }
}

class AckReceiver : BroadcastReceiver() {
    override fun onReceive(context: Context, intent: Intent) {
        val id = intent.getStringExtra("event_id") ?: return
        context.getSystemService(NotificationManager::class.java).cancel(id.hashCode())
        val prefs = context.getSharedPreferences(CaregiverRegistration.PREFS, Context.MODE_PRIVATE)
        val household = prefs.getString("household", null) ?: return
        val secret = prefs.getString("secret", null) ?: return
        // one try: a receiver has only a few seconds, and a lost ack only means the second caregiver is alerted too
        val pending = goAsync()
        CoroutineScope(Dispatchers.IO).launch {
            try {
                runCatching { AlertRelayClient.post("/v1/ack", household, secret, JSONObject().put("event_id", id)) }
            } finally {
                pending.finish()
            }
        }
    }
}
