package com.example.accelerometer

import android.content.Context
import org.json.JSONObject

data class ModelBundle(
    val classifier: ActivityClassifier,
    val requiredWindowSize: Int,
)

object ModelLoader {
    fun load(context: Context): ModelBundle {
        val rawJson = context.assets.open("activity_model.json").bufferedReader().use { it.readText() }
        val json = JSONObject(rawJson)

        val labels = json.getJSONArray("labels").toStringList()
        val featureNames = json.getJSONArray("feature_names").toStringList()
        val means = json.getJSONArray("scaler_mean").toDoubleList()
        val scales = json.getJSONArray("scaler_scale").toDoubleList()
        val coefficients = json.getJSONArray("coefficients").toNestedDoubleList()
        val intercepts = json.getJSONArray("intercepts").toDoubleList()
        val windowSize = json.getInt("window_size")

        val model = LogisticRegressionModel(
            labels = labels,
            featureNames = featureNames,
            means = means,
            scales = scales,
            coefficients = coefficients,
            intercepts = intercepts,
        )
        return ModelBundle(
            classifier = ActivityClassifier(model),
            requiredWindowSize = windowSize,
        )
    }
}

private fun org.json.JSONArray.toStringList(): List<String> =
    List(length()) { index -> getString(index) }

private fun org.json.JSONArray.toDoubleList(): List<Double> =
    List(length()) { index -> getDouble(index) }

private fun org.json.JSONArray.toNestedDoubleList(): List<List<Double>> =
    List(length()) { index -> getJSONArray(index).toDoubleList() }
