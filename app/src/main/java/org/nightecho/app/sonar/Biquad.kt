package org.nightecho.app.sonar

/**
 * cascade of second-order sections in transposed direct form ii, the same
 * recursion as scipy.signal.sosfilt. sos rows are [b0, b1, b2, a0, a1, a2].
 */
class SosFilter(private val sos: Array<DoubleArray>) {
    private val z = DoubleArray(sos.size * 2)

    fun step(input: Double): Double {
        var x = input
        for (s in sos.indices) {
            val c = sos[s]
            val y = c[0] * x + z[2 * s]
            z[2 * s] = c[1] * x - c[4] * y + z[2 * s + 1]
            z[2 * s + 1] = c[2] * x - c[5] * y
            x = y
        }
        return x
    }

    fun reset() = z.fill(0.0)
}
