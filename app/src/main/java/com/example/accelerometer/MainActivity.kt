package com.example.accelerometer

import android.content.Context
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.os.Bundle
import androidx.appcompat.app.AppCompatActivity
import com.example.accelerometer.databinding.ActivityMainBinding
import java.util.ArrayDeque
import java.util.Locale

class MainActivity : AppCompatActivity(), SensorEventListener {
    private companion object {
        const val ALPHA = 0.8f
    }

    private lateinit var binding: ActivityMainBinding
    private lateinit var sensorManager: SensorManager
    private var accelerometer: Sensor? = null

    private lateinit var classifier: ActivityClassifier
    private var requiredWindowSize: Int = 100
    private val sampleBuffer = ArrayDeque<SensorSample>()
    private var monitoring = false
    private var sampleCounter = 0
    private val gravity = FloatArray(3)
    private val linear = FloatArray(3)
    private val kalmanX = KalmanFilter()
    private val kalmanY = KalmanFilter()
    private val kalmanZ = KalmanFilter()

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)

        val modelBundle = ModelLoader.load(this)
        classifier = modelBundle.classifier
        requiredWindowSize = modelBundle.requiredWindowSize

        sensorManager = getSystemService(Context.SENSOR_SERVICE) as SensorManager
        accelerometer = sensorManager.getDefaultSensor(Sensor.TYPE_ACCELEROMETER)

        binding.toggleButton.setOnClickListener {
            if (monitoring) stopMonitoring() else startMonitoring()
        }

        if (accelerometer == null) {
            binding.statusText.text = getString(R.string.status_no_sensor)
            binding.toggleButton.isEnabled = false
        }
    }

    override fun onResume() {
        super.onResume()
        if (monitoring) registerSensor()
    }

    override fun onPause() {
        super.onPause()
        sensorManager.unregisterListener(this)
    }

    override fun onSensorChanged(event: SensorEvent) {
        if (!monitoring || event.sensor.type != Sensor.TYPE_ACCELEROMETER) return

        val filteredSample = preprocessSample(event)
        val sample = SensorSample(
            timestamp = event.timestamp,
            fx = filteredSample[0],
            fy = filteredSample[1],
            fz = filteredSample[2],
        )

        if (sampleBuffer.size == requiredWindowSize) {
            sampleBuffer.removeFirst()
        }
        sampleBuffer.addLast(sample)
        sampleCounter += 1

        binding.axisText.text = buildString {
            append("fx: ")
            append(String.format(Locale.US, "%.3f", sample.fx))
            append("\nfy: ")
            append(String.format(Locale.US, "%.3f", sample.fy))
            append("\nfz: ")
            append(String.format(Locale.US, "%.3f", sample.fz))
        }

        if (sampleBuffer.size < requiredWindowSize) {
            binding.statusText.text = getString(R.string.status_buffering)
            return
        }

        if (sampleCounter % 10 == 0) {
            val result = classifier.predict(sampleBuffer.toList())
            binding.predictionText.text = displayLabel(result.label)
            binding.confidenceText.text = String.format(
                Locale.US,
                "Confidence: %.1f%%",
                result.confidence * 100.0,
            )
            binding.statusText.text = getString(R.string.status_running)
        }
    }

    override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) = Unit

    private fun startMonitoring() {
        monitoring = true
        sampleBuffer.clear()
        sampleCounter = 0
        resetFilters()
        binding.toggleButton.text = getString(R.string.stop_monitoring)
        binding.predictionText.text = getString(R.string.prediction_placeholder)
        binding.confidenceText.text = getString(R.string.confidence_placeholder)
        binding.statusText.text = getString(R.string.status_buffering)
        registerSensor()
    }

    private fun stopMonitoring() {
        monitoring = false
        sensorManager.unregisterListener(this)
        resetFilters()
        binding.toggleButton.text = getString(R.string.start_monitoring)
        binding.statusText.text = getString(R.string.status_stopped)
    }

    private fun displayLabel(label: String): String = when (label) {
        "Sitting" -> "Sitting / Standing Still"
        else -> label
    }

    private fun registerSensor() {
        accelerometer?.let {
            sensorManager.registerListener(this, it, SensorManager.SENSOR_DELAY_GAME)
        }
    }

    private fun preprocessSample(event: SensorEvent): FloatArray {
        val rawX = event.values[0]
        val rawY = event.values[1]
        val rawZ = event.values[2]

        gravity[0] = ALPHA * gravity[0] + (1 - ALPHA) * rawX
        gravity[1] = ALPHA * gravity[1] + (1 - ALPHA) * rawY
        gravity[2] = ALPHA * gravity[2] + (1 - ALPHA) * rawZ

        linear[0] = rawX - gravity[0]
        linear[1] = rawY - gravity[1]
        linear[2] = rawZ - gravity[2]

        return floatArrayOf(
            kalmanX.update(linear[0]),
            kalmanY.update(linear[1]),
            kalmanZ.update(linear[2]),
        )
    }

    private fun resetFilters() {
        gravity.fill(0f)
        linear.fill(0f)
        kalmanX.reset()
        kalmanY.reset()
        kalmanZ.reset()
    }
}

private class KalmanFilter(
    private val q: Float = 0.001f,
    private val r: Float = 0.1f,
) {
    private var x = 0f
    private var p = 1f

    fun update(measurement: Float): Float {
        p += q
        val k = p / (p + r)
        x += k * (measurement - x)
        p *= 1 - k
        return x
    }

    fun reset() {
        x = 0f
        p = 1f
    }
}
