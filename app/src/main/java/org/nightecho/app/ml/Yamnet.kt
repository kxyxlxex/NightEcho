package org.nightecho.app.ml

import android.content.Context
import org.tensorflow.lite.Interpreter
import java.io.FileInputStream
import java.nio.channels.FileChannel
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.sqrt

data class VocalEvent(val timeS: Double, val label: String, val score: Float)

/**
 * voice band (chain step 10): low-pass below 8 khz, resample 48 -> 16 khz,
 * skip silent frames, run yamnet on 0.975 s frames. only labels and
 * timestamps leave this class; audio buffers are overwritten and never stored.
 */
class VoiceBand(context: Context, private val gateDbfs: Double = -55.0, private val minScore: Float = 0.3f) {
    companion object {
        const val FRAME = 15600
        private val GROUPS = mapOf(
            "speech" to listOf("speech", "child speech kid speaking", "conversation", "narration monologue", "babbling", "whispering"),
            "shout" to listOf("shout", "bellow", "whoop", "yell", "children shouting", "screaming"),
            "laughter" to listOf("laughter", "baby laughter", "giggle", "snicker", "belly laugh", "chuckle chortle"),
            "crying" to listOf("crying sobbing", "baby cry infant cry", "whimper", "wail moan"),
            "snoring" to listOf("snoring"),
        )

        fun norm(s: String) = s.lowercase().replace(Regex("[^a-z ]"), " ").replace(Regex("\\s+"), " ").trim()

        fun available(context: Context) = context.assets.list("")?.contains("yamnet.tflite") == true

        /** 63-tap windowed-sinc low-pass at 7.2 khz for 48 khz input. */
        fun lowpass(): DoubleArray {
            val n = 63
            val fc = 7200.0 / 48000.0
            val h = DoubleArray(n) { i ->
                val m = i - (n - 1) / 2.0
                val sinc = if (m == 0.0) 2 * fc else sin(2 * PI * fc * m) / (PI * m)
                sinc * (0.54 - 0.46 * cos(2 * PI * i / (n - 1)))
            }
            val s = h.sum()
            return DoubleArray(n) { h[it] / s }
        }
    }

    private val interpreter: Interpreter
    private val groupOf = HashMap<Int, String>()
    private val lp = lowpass()
    private val hist = DoubleArray(lp.size - 1)
    private var phase = 0
    private val frame = FloatArray(FRAME)
    private var fill = 0
    private var samples16k = 0L
    private val gate = Math.pow(10.0, gateDbfs / 20.0)

    init {
        val fd = context.assets.openFd("yamnet.tflite")
        val buf = FileInputStream(fd.fileDescriptor).channel.use {
            it.map(FileChannel.MapMode.READ_ONLY, fd.startOffset, fd.declaredLength)
        }
        interpreter = Interpreter(buf)
        val lookup = GROUPS.flatMap { (g, names) -> names.map { norm(it) to g } }.toMap()
        context.assets.open("yamnet_class_map.csv").bufferedReader().useLines { lines ->
            lines.drop(1).forEach { line ->
                val idx = line.substringBefore(',').toIntOrNull() ?: return@forEach
                val name = line.substringAfterLast(',').trim('"')
                lookup[norm(name)]?.let { groupOf[idx] = it }
            }
        }
    }

    /** feed 48 khz samples; returns any vocal events found. */
    fun process(pcm48: FloatArray, events: MutableList<VocalEvent>) {
        val m = lp.size - 1
        for (j in pcm48.indices) {
            val x = pcm48[j].toDouble()
            phase = (phase + 1) % 3
            if (phase == 0) {
                // filter only on every third sample (decimation by 3); hist[m - 1] is the previous sample
                var acc = lp[0] * x
                for (i in 1 until lp.size) acc += lp[i] * hist[m - i]
                frame[fill++] = acc.toFloat()
                samples16k++
                if (fill == FRAME) {
                    classify(events)
                    fill = 0
                }
            }
            System.arraycopy(hist, 1, hist, 0, m - 1)
            hist[m - 1] = x
        }
    }

    private fun classify(events: MutableList<VocalEvent>) {
        var ss = 0.0
        for (v in frame) ss += v * v
        val t = (samples16k - FRAME) / 16000.0
        if (sqrt(ss / FRAME) >= gate) {
            val inShape = interpreter.getInputTensor(0).shape()
            val input: Any = if (inShape.size == 2) arrayOf(frame.copyOf()) else frame.copyOf()
            val nOut = interpreter.getOutputTensor(0).shape().last()
            val out = arrayOf(FloatArray(nOut))
            interpreter.run(input, out)
            val best = HashMap<String, Float>()
            for ((idx, g) in groupOf) if (idx < nOut && out[0][idx] >= minScore) best[g] = maxOf(best[g] ?: 0f, out[0][idx])
            best.forEach { (g, s) -> events.add(VocalEvent(t, g, s)) }
        }
        frame.fill(0f)
    }
}
