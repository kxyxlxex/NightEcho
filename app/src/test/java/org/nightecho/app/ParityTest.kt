package org.nightecho.app

import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.BeforeClass
import org.junit.Test
import org.nightecho.app.sonar.Chain
import org.nightecho.app.sonar.Frame
import org.nightecho.app.sonar.Frontend
import org.nightecho.app.sonar.SecondOutput
import org.nightecho.app.sonar.SonarParams
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.zip.GZIPInputStream
import kotlin.math.abs
import kotlin.math.max

/**
 * step 8.6 parity check: the kotlin front end and chain must reproduce the
 * python outputs written by `nightecho parity` from the same samples.
 */
class ParityTest {
    companion object {
        private val dir = File("src/test/resources/parity")
        lateinit var params: SonarParams
        lateinit var expected: JSONObject

        @BeforeClass @JvmStatic
        fun load() {
            params = SonarParams(File("src/main/assets/sonar_params_adult.json").readText())
            expected = JSONObject(File(dir, "parity_expected.json").readText())
        }

        fun gz(name: String): ByteBuffer =
            ByteBuffer.wrap(GZIPInputStream(File(dir, name).inputStream()).readBytes()).order(ByteOrder.LITTLE_ENDIAN)
    }

    private fun close(a: Double, b: Double, rel: Double, abs0: Double) =
        abs(a - b) <= max(abs0, rel * max(abs(a), abs(b)))

    @Test
    fun frontendMatchesPython() {
        val e = expected.getJSONObject("frontend")
        val buf = gz("audio_4s.pcm16le.gz")
        val pcm = DoubleArray(e.getInt("n_samples")) { buf.short.toDouble() / 32768.0 }
        val fe = Frontend(params)
        // feed in odd-sized blocks, like AudioRecord would
        val frames = ArrayList<Frame>()
        var i = 0
        while (i < pcm.size) { val n = minOf(4801, pcm.size - i); frames.addAll(fe.process(pcm.copyOfRange(i, i + n))); i += n }
        assertEquals(e.getInt("align_offset"), fe.offset)
        assertEquals(e.getInt("n_frames"), frames.size)
        val ref = gz("frontend_frames.f64le.gz")
        var worst = 0.0
        for (f in frames) for (k in 0 until params.nBins) {
            val re = ref.double
            val im = ref.double
            val scale = max(1.0, max(abs(re), abs(im)))
            worst = max(worst, max(abs(f.re[k] - re), abs(f.im[k] - im)) / scale)
        }
        assertTrue("worst relative frame difference $worst", worst < 1e-8)
    }

    @Test
    fun chainMatchesPython() {
        val e = expected.getJSONObject("chain")
        val n = e.getInt("n_frames")
        val buf = gz("chain_frames.c64le.gz")
        val chain = Chain(params)
        val seconds = ArrayList<SecondOutput>()
        chain.listener = { seconds.add(it) }
        repeat(n) {
            val re = DoubleArray(params.nBins)
            val im = DoubleArray(params.nBins)
            for (k in 0 until params.nBins) { re[k] = buf.float.toDouble(); im[k] = buf.float.toDouble() }
            chain.process(Frame(re, im))
        }
        chain.finish()
        val lock = e.getJSONArray("lock_bin")
        val state = e.getJSONArray("state")
        assertEquals(lock.length(), seconds.size)
        for (s in seconds.indices) {
            assertEquals("lock at $s", lock.getInt(s), seconds[s].lockBin)
            assertEquals("partner at $s", e.getJSONArray("partner_bin").getInt(s), seconds[s].partnerBin)
            assertEquals("state at $s", state.getInt(s), seconds[s].state)
        }
        val breath = e.getJSONArray("breath_mm")
        val motion = e.getJSONArray("motion")
        val quality = e.getJSONArray("quality")
        var j = 0
        for (s in seconds) for (m in s.breathMm.indices) {
            compare("breath $j", breath, j, s.breathMm[m], 1e-6, 1e-6)
            compare("motion $j", motion, j, s.motion[m], 1e-6, 1e-9)
            assertEquals("quality $j", quality.getInt(j) == 1, s.quality[m])
            j++
        }
        val bursts = e.getJSONArray("bursts")
        assertEquals(bursts.length(), chain.bursts.size)
        for (b in chain.bursts.indices) {
            val x = bursts.getJSONObject(b)
            val k = chain.bursts[b]
            assertEquals(x.getDouble("start_s"), k.startS, 1e-9)
            assertEquals(x.getDouble("end_s"), k.endS, 1e-9)
            assertTrue(close(x.getDouble("peak_rel"), k.peakRel, 1e-6, 1e-6))
            assertEquals(x.getInt("lock_bin"), k.lockBin)
            assertTrue(close(x.getDouble("frac_sleeper"), k.fracSleeper, 1e-6, 1e-9))
        }
        val exits = e.getJSONArray("exits")
        assertEquals(exits.length(), chain.exits.size)
        for (x in 0 until exits.length()) {
            assertEquals(exits.getJSONObject(x).getDouble("alert_s"), chain.exits[x].alertS, 1e-9)
            assertEquals(exits.getJSONObject(x).getDouble("motion_end_s"), chain.exits[x].motionEndS, 1e-9)
        }
        assertTrue("the parity scene must contain a bed exit", chain.exits.isNotEmpty())
    }

    private fun compare(what: String, arr: JSONArray, i: Int, got: Double, rel: Double, abs0: Double) {
        if (arr.isNull(i)) { assertTrue("$what expected nan, got $got", got.isNaN()); return }
        val want = arr.getDouble(i)
        assertTrue("$what: want $want got $got", close(want, got, rel, abs0))
    }
}
