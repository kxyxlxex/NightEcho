package org.nightecho.app.sonar

import android.Manifest
import android.annotation.SuppressLint
import android.content.Context
import android.content.pm.PackageManager
import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioManager
import android.media.AudioRecord
import android.media.AudioTimestamp
import android.media.AudioTrack
import android.media.MediaRecorder
import kotlin.math.PI
import kotlin.math.cos

/**
 * plays the looping chirp with AudioTrack and records 48 khz mono with
 * AudioRecord (step 8.4), using the UNPROCESSED source when the phone
 * supports it and VOICE_RECOGNITION (then MIC) otherwise. samples are handed
 * to the callback as floats and the buffer is reused, so audio is never
 * stored. with record = false it only plays (the pediatric audibility check).
 */
class AudioEngine(
    private val context: Context,
    private val p: SonarParams,
    private val volume: Float,
    private val record: Boolean = true,
    private val onSamples: (FloatArray) -> Unit,
) {
    companion object {
        fun micAllowed(context: Context): Boolean =
            context.checkSelfPermission(Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED
    }

    private var track: AudioTrack? = null
    private var recorder: AudioRecord? = null
    private var thread: Thread? = null
    @Volatile private var running = false
    var source: String = ""
        private set
    @Volatile var samplesRead = 0L
        private set
    @Volatile var samplesDropped = 0L
        private set
    /** true once the microphone stopped delivering audio, for example when another app took it. */
    @Volatile var failed = false
        private set

    fun chirpLoop(seconds: Int = 1): ShortArray {
        val n = p.nChirp
        val one = DoubleArray(n) { i ->
            val t = i.toDouble() / p.fs
            cos(2.0 * PI * (p.f0 * t + 0.5 * p.sweepRate * t * t)) * p.taper[i]
        }
        val reps = seconds * p.framesPerSecond
        return ShortArray(n * reps) { (one[it % n] * 32767.0).toInt().toShort() }
    }

    @SuppressLint("MissingPermission")
    private fun openRecorder(): AudioRecord {
        check(micAllowed(context)) { "microphone permission not granted" }
        val am = context.getSystemService(AudioManager::class.java)
        val sources = buildList {
            if (am.getProperty(AudioManager.PROPERTY_SUPPORT_AUDIO_SOURCE_UNPROCESSED) == "true") {
                add(MediaRecorder.AudioSource.UNPROCESSED to "UNPROCESSED")
            }
            add(MediaRecorder.AudioSource.VOICE_RECOGNITION to "VOICE_RECOGNITION")
            add(MediaRecorder.AudioSource.MIC to "MIC")
        }
        val minBuf = AudioRecord.getMinBufferSize(p.fs, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT)
        for ((src, name) in sources) {
            val r = runCatching {
                AudioRecord(src, p.fs, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT, maxOf(minBuf, p.fs))
            }.getOrNull() ?: continue
            if (r.state == AudioRecord.STATE_INITIALIZED) {
                source = name
                return r
            }
            r.release()
        }
        throw IllegalStateException("could not open the microphone at ${p.fs} Hz")
    }

    /** throws IllegalStateException if the microphone cannot be opened. */
    fun start() {
        val r = if (record) openRecorder() else null
        val loop = chirpLoop()
        val t = AudioTrack.Builder()
            .setAudioAttributes(AudioAttributes.Builder().setUsage(AudioAttributes.USAGE_MEDIA)
                .setContentType(AudioAttributes.CONTENT_TYPE_UNKNOWN).build())
            .setAudioFormat(AudioFormat.Builder().setEncoding(AudioFormat.ENCODING_PCM_16BIT)
                .setSampleRate(p.fs).setChannelMask(AudioFormat.CHANNEL_OUT_MONO).build())
            .setTransferMode(AudioTrack.MODE_STATIC)
            .setBufferSizeInBytes(loop.size * 2)
            .build()
        t.write(loop, 0, loop.size)
        t.setLoopPoints(0, loop.size, -1)
        t.setVolume(volume)
        track = t
        recorder = r
        running = true
        r?.startRecording()
        t.play()
        if (r != null) {
            thread = Thread({ loop(r) }, "nightecho-audio").apply {
                priority = Thread.MAX_PRIORITY
                start()
            }
        }
    }

    private fun loop(r: AudioRecord) {
        val block = p.fs / 10
        val buf = ShortArray(block)
        val out = FloatArray(block)
        val ts = AudioTimestamp()
        while (running) {
            val n = r.read(buf, 0, block)
            if (n == AudioRecord.ERROR_DEAD_OBJECT) {
                failed = true
                break
            }
            if (n <= 0) {
                // other errors: wait instead of spinning
                Thread.sleep(20)
                continue
            }
            for (i in 0 until n) out[i] = buf[i] / 32768f
            samplesRead += n
            // the hal frame position runs ahead of what we read if frames were dropped
            if (r.getTimestamp(ts, AudioTimestamp.TIMEBASE_MONOTONIC) == AudioRecord.SUCCESS) {
                samplesDropped = maxOf(samplesDropped, ts.framePosition - samplesRead - block)
            }
            onSamples(if (n == block) out else out.copyOf(n))
        }
    }

    fun droppedFraction(): Double = if (samplesRead == 0L) 0.0 else samplesDropped.coerceAtLeast(0).toDouble() / (samplesRead + samplesDropped)

    fun stop() {
        running = false
        thread?.join(1000)
        recorder?.run { stop(); release() }
        track?.run { stop(); release() }
        recorder = null
        track = null
    }
}
