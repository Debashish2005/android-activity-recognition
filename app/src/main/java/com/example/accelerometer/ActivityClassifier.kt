package com.example.accelerometer

import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.sqrt

data class SensorSample(
    val timestamp: Long,
    val fx: Float,
    val fy: Float,
    val fz: Float,
)

data class PredictionResult(
    val label: String,
    val confidence: Double,
    val probabilities: Map<String, Double>,
)

class ActivityClassifier(private val model: LogisticRegressionModel) {
    fun predict(samples: List<SensorSample>): PredictionResult {
        val features = extractFeatures(samples)
        return model.predict(features)
    }

    private fun extractFeatures(samples: List<SensorSample>): Map<String, Double> {
        val fx = samples.map { it.fx.toDouble() }
        val fy = samples.map { it.fy.toDouble() }
        val fz = samples.map { it.fz.toDouble() }
        val magnitude = samples.map { sqrt(it.fx * it.fx + it.fy * it.fy + it.fz * it.fz).toDouble() }

        val featureMap = linkedMapOf<String, Double>()
        featureMap.putAll(axisFeatures("fx", fx))
        featureMap.putAll(axisFeatures("fy", fy))
        featureMap.putAll(axisFeatures("fz", fz))
        featureMap.putAll(axisFeatures("mag", magnitude))

        val deltas = if (samples.size > 1) {
            samples.zipWithNext { a, b -> (b.timestamp - a.timestamp) / 1_000_000.0 }
        } else {
            listOf(0.0)
        }
        featureMap["sample_dt_mean_ms"] = mean(deltas)
        featureMap["sample_dt_std_ms"] = std(deltas)
        return featureMap
    }

    private fun axisFeatures(prefix: String, values: List<Double>): Map<String, Double> {
        val diffs = if (values.size > 1) {
            values.zipWithNext { a, b -> b - a }
        } else {
            listOf(0.0)
        }
        val mean = mean(values)
        val min = values.minOrNull() ?: 0.0
        val max = values.maxOrNull() ?: 0.0
        val energy = values.map { it * it }.averageOrZero()
        return linkedMapOf(
            "${prefix}_mean" to mean,
            "${prefix}_std" to std(values),
            "${prefix}_min" to min,
            "${prefix}_max" to max,
            "${prefix}_range" to (max - min),
            "${prefix}_energy" to energy,
            "${prefix}_mad" to values.map { abs(it - mean) }.averageOrZero(),
            "${prefix}_diff_std" to std(diffs),
        )
    }

    private fun mean(values: List<Double>): Double = values.averageOrZero()

    private fun std(values: List<Double>): Double {
        if (values.isEmpty()) return 0.0
        val mean = values.average()
        return sqrt(values.map { (it - mean) * (it - mean) }.average())
    }
}

private fun List<Double>.averageOrZero(): Double = if (isEmpty()) 0.0 else average()

class LogisticRegressionModel(
    private val labels: List<String>,
    private val featureNames: List<String>,
    private val means: List<Double>,
    private val scales: List<Double>,
    private val coefficients: List<List<Double>>,
    private val intercepts: List<Double>,
) {

    fun predict(featureMap: Map<String, Double>): PredictionResult {
        val ordered = featureNames.mapIndexed { index, name ->
            val scale = scales[index].takeIf { it != 0.0 } ?: 1.0
            (featureMap.getValue(name) - means[index]) / scale
        }

        val logits = coefficients.mapIndexed { index, row ->
            row.zip(ordered).sumOf { (weight, value) -> weight * value } + intercepts[index]
        }
        val maxLogit = logits.maxOrNull() ?: 0.0
        val exps = logits.map { exp(it - maxLogit) }
        val total = exps.sum().takeIf { it != 0.0 } ?: 1.0
        val probs = exps.map { it / total }

        val bestIndex = probs.indices.maxByOrNull { probs[it] } ?: 0
        return PredictionResult(
            label = labels[bestIndex],
            confidence = probs[bestIndex],
            probabilities = labels.zip(probs).toMap(),
        )
    }
}
