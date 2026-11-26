package org.nightecho.app.ml

import android.content.Context
import org.json.JSONObject
import org.tensorflow.lite.Interpreter
import java.io.FileInputStream
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel
import kotlin.math.exp

/** collects the 10 hz chain outputs into 30-second epochs. */
class EpochBuffer {
    val epochs = ArrayList<Array<DoubleArray>>()
    private var cur = Array(EPOCH_SAMPLES) { DoubleArray(CHANNELS) }
    private var fill = 0

    fun add(breathMm: Double, motion: Double, valid: Boolean): Boolean {
        cur[fill][0] = breathMm
        cur[fill][1] = motion
        cur[fill][2] = if (valid && breathMm.isFinite()) 1.0 else 0.0
        fill++
        if (fill == EPOCH_SAMPLES) {
            epochs.add(cur)
            cur = Array(EPOCH_SAMPLES) { DoubleArray(CHANNELS) }
            fill = 0
            return true
        }
        return false
    }
}

/**
 * tensorflow lite sleep stager (step 8.7). runs every 30 s on the window that
 * ends at the newest epoch, and once over the whole night in the morning with
 * the same 50% overlapping windows the python pipeline uses.
 */
class Stager(context: Context) {
    private val meta = JSONObject(context.assets.open("stager_meta.json").bufferedReader().use { it.readText() })
    val seqLen = meta.getInt("seq_len")
    val stride = meta.getInt("stride")
    val temperature = meta.getDouble("temperature")
    val tau = meta.getDouble("rem_gate_tau")
    private val interpreter = Interpreter(load(context, "stager.tflite"))

    private fun load(context: Context, name: String): MappedByteBuffer {
        val fd = context.assets.openFd(name)
        FileInputStream(fd.fileDescriptor).channel.use {
            return it.map(FileChannel.MapMode.READ_ONLY, fd.startOffset, fd.declaredLength)
        }
    }

    private fun runWindow(epochs: List<Array<DoubleArray>>, start: Int): Pair<Array<FloatArray>, Int> {
        val take = minOf(seqLen, epochs.size - start)
        val win = Array(seqLen) { e ->
            if (e < take) epochs[start + e] else Array(EPOCH_SAMPLES) { doubleArrayOf(Double.NaN, Double.NaN, 0.0) }
        }
        val x = arrayOf(StagerInput.normalize(win))
        val out = arrayOf(Array(seqLen) { FloatArray(3) })
        interpreter.run(x, out)
        return out[0] to take
    }

    /** calibrated [wake, nrem, rem] probabilities for every epoch of the night. */
    fun night(epochs: List<Array<DoubleArray>>): Array<DoubleArray> {
        val n = epochs.size
        val acc = Array(n) { DoubleArray(3) }
        val cnt = IntArray(n)
        for (s in windowStarts(n)) {
            val (z, take) = runWindow(epochs, s)
            for (i in 0 until take) { for (c in 0 until 3) acc[s + i][c] += z[i][c].toDouble(); cnt[s + i]++ }
        }
        return Array(n) { i -> softmax(DoubleArray(3) { acc[i][it] / maxOf(cnt[i], 1) }, temperature) }
    }

    /** provisional probabilities for the newest epoch (live view). */
    fun latest(epochs: List<Array<DoubleArray>>): DoubleArray? {
        if (epochs.isEmpty()) return null
        val start = maxOf(0, epochs.size - seqLen)
        val (z, take) = runWindow(epochs, start)
        return softmax(DoubleArray(3) { z[take - 1][it].toDouble() }, temperature)
    }

    fun windowStarts(n: Int): List<Int> {
        if (n <= seqLen) return listOf(0)
        val s = (0..(n - seqLen) step stride).toMutableList()
        if (s.last() != n - seqLen) s.add(n - seqLen)
        return s
    }

    companion object {
        fun softmax(z: DoubleArray, t: Double): DoubleArray {
            val m = z.max()
            val e = DoubleArray(z.size) { exp((z[it] - m) / t) }
            val s = e.sum()
            return DoubleArray(z.size) { e[it] / s }
        }

        fun available(context: Context) = context.assets.list("")?.contains("stager.tflite") == true
    }
}
