package org.nightecho.app.data

import android.content.Context
import android.security.keystore.KeyGenParameterSpec
import android.security.keystore.KeyProperties
import android.util.Base64
import androidx.room.Dao
import androidx.room.Database
import androidx.room.Entity
import androidx.room.Insert
import androidx.room.OnConflictStrategy
import androidx.room.PrimaryKey
import androidx.room.Query
import androidx.room.Room
import androidx.room.RoomDatabase
import net.zetetic.database.sqlcipher.SupportOpenHelperFactory
import java.security.KeyStore
import java.security.SecureRandom
import javax.crypto.Cipher
import javax.crypto.KeyGenerator
import javax.crypto.SecretKey
import javax.crypto.spec.GCMParameterSpec

/**
 * encrypted on-phone storage (step 8.8). only nightly features, event labels
 * and timestamps are stored; raw audio never is. nothing is uploaded unless
 * the user opts in on the privacy screen.
 */
@Entity(tableName = "nights")
data class NightEntity(
    @PrimaryKey val date: String,
    val startClockS: Double,
    val mode: String,
    val hours: Double,
    val rbdIndex: Double?,
    val nightFeaturesJson: String,
    val sleepSummaryJson: String,
    val bedExits: Int,
    val minutesOut: Double,
    val droppedFrameFraction: Double,
    val maxBatteryTempC: Double,
    val valid: Boolean,
    val tags: String = "",
    val lightsOutS: Double = 0.0,
)

@Entity(tableName = "events")
data class EventEntity(
    @PrimaryKey(autoGenerate = true) val id: Long = 0,
    val date: String,
    val timeS: Double,
    val kind: String,
    val label: String,
    val value: Double,
)

@Entity(tableName = "intake")
data class IntakeEntity(
    @PrimaryKey val id: Int = 1,
    val age: Int?,
    val antidepressant: Boolean?,
    val rbd1q: Boolean?,
    val medications: String,
)

@Entity(tableName = "settings")
data class SettingEntity(@PrimaryKey val key: String, val value: String)

@Dao
interface NightDao {
    @Insert(onConflict = OnConflictStrategy.REPLACE)
    suspend fun upsert(n: NightEntity)

    @Query("SELECT * FROM nights ORDER BY date DESC LIMIT :limit")
    suspend fun recent(limit: Int): List<NightEntity>

    @Insert
    suspend fun addEvents(e: List<EventEntity>)

    @Query("SELECT * FROM events WHERE date = :date ORDER BY timeS")
    suspend fun events(date: String): List<EventEntity>

    @Insert(onConflict = OnConflictStrategy.REPLACE)
    suspend fun saveIntake(i: IntakeEntity)

    @Query("SELECT * FROM intake WHERE id = 1")
    suspend fun intake(): IntakeEntity?

    @Insert(onConflict = OnConflictStrategy.REPLACE)
    suspend fun put(s: SettingEntity)

    @Query("SELECT value FROM settings WHERE `key` = :key")
    suspend fun get(key: String): String?
}

@Database(entities = [NightEntity::class, EventEntity::class, IntakeEntity::class, SettingEntity::class], version = 1)
abstract class AppDatabase : RoomDatabase() {
    abstract fun nights(): NightDao

    companion object {
        @Volatile private var instance: AppDatabase? = null

        fun get(context: Context): AppDatabase = instance ?: synchronized(this) {
            instance ?: build(context.applicationContext).also { instance = it }
        }

        private fun build(context: Context): AppDatabase {
            System.loadLibrary("sqlcipher")
            val pass = DbKey.passphrase(context)
            return Room.databaseBuilder(context, AppDatabase::class.java, "nightecho.db")
                .openHelperFactory(SupportOpenHelperFactory(pass))
                .build()
        }
    }
}

/** a random database passphrase, stored wrapped by an android keystore aes-gcm key. */
object DbKey {
    private const val ALIAS = "nightecho_db_key"
    private const val PREFS = "nightecho_keys"

    private fun keystoreKey(): SecretKey {
        val ks = KeyStore.getInstance("AndroidKeyStore").apply { load(null) }
        (ks.getEntry(ALIAS, null) as? KeyStore.SecretKeyEntry)?.let { return it.secretKey }
        val gen = KeyGenerator.getInstance(KeyProperties.KEY_ALGORITHM_AES, "AndroidKeyStore")
        gen.init(KeyGenParameterSpec.Builder(ALIAS, KeyProperties.PURPOSE_ENCRYPT or KeyProperties.PURPOSE_DECRYPT)
            .setBlockModes(KeyProperties.BLOCK_MODE_GCM)
            .setEncryptionPaddings(KeyProperties.ENCRYPTION_PADDING_NONE)
            .build())
        return gen.generateKey()
    }

    fun passphrase(context: Context): ByteArray {
        val prefs = context.getSharedPreferences(PREFS, Context.MODE_PRIVATE)
        val stored = prefs.getString("wrapped", null)
        val key = keystoreKey()
        if (stored != null) {
            val (iv, ct) = stored.split(":").map { Base64.decode(it, Base64.NO_WRAP) }
            val c = Cipher.getInstance("AES/GCM/NoPadding")
            c.init(Cipher.DECRYPT_MODE, key, GCMParameterSpec(128, iv))
            return c.doFinal(ct)
        }
        val pass = ByteArray(32).also { SecureRandom().nextBytes(it) }
        val c = Cipher.getInstance("AES/GCM/NoPadding")
        c.init(Cipher.ENCRYPT_MODE, key)
        val wrapped = Base64.encodeToString(c.iv, Base64.NO_WRAP) + ":" + Base64.encodeToString(c.doFinal(pass), Base64.NO_WRAP)
        // written synchronously: losing it after the database is created would lock the data away for good
        check(prefs.edit().putString("wrapped", wrapped).commit()) { "could not save the database key" }
        return pass
    }
}
