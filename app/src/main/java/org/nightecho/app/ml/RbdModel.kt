package org.nightecho.app.ml

import org.json.JSONArray
import org.json.JSONObject
import kotlin.math.exp

/**
 * subject-level rbd classifier exported by `nightecho export` (step 8.7).
 * xgboost trees and logistic regression are evaluated exactly as
 * nightecho.rbd.classifier.JsonModel does, then platt scaling and the
 * >= 90% sensitivity threshold decide refer or re-screen.
 */
class RbdModel(json: String) {
    private val spec = JSONObject(json)
    val kind: String = spec.getString("kind")
    val features: List<String> = spec.getJSONArray("features").let { a -> List(a.length()) { a.getString(it) } }
    val threshold: Double = spec.getDouble("threshold")
    /** false unless the run behind this model met its pre-registered target; then results are for testing only. */
    val validated: Boolean = spec.optBoolean("validated", false)
    private val plattA = spec.getJSONObject("platt").getDouble("a")
    private val plattB = spec.getJSONObject("platt").getDouble("b")

    fun raw(x: DoubleArray): Double = if (kind == "lr") lr(x) else xgb(x)

    fun risk(x: DoubleArray): Double = 1.0 / (1.0 + exp(-(plattA * raw(x) + plattB)))

    fun refer(x: DoubleArray): Boolean = risk(x) >= threshold

    fun vector(values: Map<String, Double?>): DoubleArray =
        DoubleArray(features.size) { values[features[it]] ?: Double.NaN }

    private fun lr(x: DoubleArray): Double {
        val imp = spec.getJSONArray("impute")
        val mean = spec.getJSONArray("mean")
        val scale = spec.getJSONArray("scale")
        val coef = spec.getJSONArray("coef")
        var z = spec.getDouble("intercept")
        for (i in x.indices) {
            val v = if (x[i].isFinite()) x[i] else imp.getDouble(i)
            z += (v - mean.getDouble(i)) / scale.getDouble(i) * coef.getDouble(i)
        }
        return z
    }

    private fun xgb(x: DoubleArray): Double {
        var z = spec.getDouble("base_margin")
        val trees = spec.getJSONArray("trees")
        for (t in 0 until trees.length()) z += leaf(trees.getJSONObject(t), x)
        return z
    }

    private fun leaf(root: JSONObject, x: DoubleArray): Double {
        var node = root
        while (!node.has("leaf")) {
            val split = node.getString("split")
            val f = split.removePrefix("f").toInt()
            val v = x[f]
            val next = if (!v.isFinite()) node.getInt("missing")
            else if (v < node.getDouble("split_condition")) node.getInt("yes") else node.getInt("no")
            node = child(node.getJSONArray("children"), next)
        }
        return node.getDouble("leaf")
    }

    private fun child(children: JSONArray, id: Int): JSONObject {
        for (i in 0 until children.length()) {
            val c = children.getJSONObject(i)
            if (c.getInt("nodeid") == id) return c
        }
        error("tree node $id missing")
    }
}
