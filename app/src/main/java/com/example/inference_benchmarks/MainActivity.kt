package com.example.inference_benchmarks

import android.graphics.Bitmap
import android.os.Bundle
import android.widget.Button
import android.widget.ImageView
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import com.example.inference_benchmarks.benchmarks.DepthAnythingBenchmark
import com.example.inference_benchmarks.benchmarks.MidasBenchmark
import com.example.inference_benchmarks.benchmarks.MobileNetSsdBenchmark
import com.example.inference_benchmarks.benchmarks.OnnxYoloBenchmark
import com.example.inference_benchmarks.results.BenchmarkResult
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import android.content.Intent

class MainActivity : AppCompatActivity() {

    private lateinit var resultTextView: TextView
    private lateinit var outputImageView: ImageView
    private lateinit var yoloButton: Button
    private lateinit var mobileNetSsdButton: Button
    private lateinit var midasButton: Button
    private lateinit var depthAnythingButton: Button

    private val allButtons: List<Button> by lazy {
        listOf(yoloButton, mobileNetSsdButton, midasButton, depthAnythingButton)
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        resultTextView = findViewById(R.id.resultTextView)
        outputImageView = findViewById(R.id.detectionImageView)
        yoloButton = findViewById(R.id.yoloButton)
        mobileNetSsdButton = findViewById(R.id.mobileNetSsdButton)
        midasButton = findViewById(R.id.midasButton)
        depthAnythingButton = findViewById(R.id.depthAnythingButton)

        yoloButton.setOnClickListener { runYoloBenchmark() }
        mobileNetSsdButton.setOnClickListener { runMobileNetSsdBenchmark() }
        midasButton.setOnClickListener { runMidasBenchmark() }
        depthAnythingButton.setOnClickListener { runDepthAnythingBenchmark() }

        findViewById<Button>(R.id.ttsHapticButton).setOnClickListener {
            startActivity(Intent(this, TTSHapticDemoActivity::class.java))
        }
    }

    private fun setButtonsEnabled(enabled: Boolean) {
        allButtons.forEach { it.isEnabled = enabled }
    }

    private fun displayResults(result: BenchmarkResult, outputBitmap: Bitmap?) {
        outputBitmap?.let {
            outputImageView.setImageBitmap(it)
        }

        resultTextView.text = "${result.frameworkName} - ${result.modelName}\n\n" +
                "Min: %.2f ms\n".format(result.minMs) +
                "Max: %.2f ms\n".format(result.maxMs) +
                "Avg: %.2f ms\n\n".format(result.avgMs) +
                "Runs: ${result.benchmarkRuns} (after ${result.warmupRuns} warmup)"

        setButtonsEnabled(true)
    }

    private fun runYoloBenchmark() {
        resultTextView.text = "Running YOLOv8n benchmark..."
        setButtonsEnabled(false)

        CoroutineScope(Dispatchers.IO).launch {
            var benchmark: OnnxYoloBenchmark? = null
            try {
                benchmark = OnnxYoloBenchmark(this@MainActivity)
                val result = benchmark.runBenchmark(warmupRuns = 3, benchmarkRuns = 10)
                val outputBitmap = benchmark.lastOutputBitmap

                withContext(Dispatchers.Main) {
                    displayResults(result, outputBitmap)
                }
            } catch (e: Exception) {
                withContext(Dispatchers.Main) {
                    resultTextView.text = "Error: ${e.message}"
                    setButtonsEnabled(true)
                }
            } finally {
                benchmark?.cleanup()
                System.gc()
            }
        }
    }

    private fun runMobileNetSsdBenchmark() {
        resultTextView.text = "Running MobileNet-SSD benchmark..."
        setButtonsEnabled(false)

        CoroutineScope(Dispatchers.IO).launch {
            var benchmark: MobileNetSsdBenchmark? = null
            try {
                benchmark = MobileNetSsdBenchmark(this@MainActivity)
                val result = benchmark.runBenchmark(warmupRuns = 3, benchmarkRuns = 10)
                val outputBitmap = benchmark.lastOutputBitmap

                withContext(Dispatchers.Main) {
                    displayResults(result, outputBitmap)
                }
            } catch (e: Exception) {
                withContext(Dispatchers.Main) {
                    resultTextView.text = "Error: ${e.message}"
                    setButtonsEnabled(true)
                }
            } finally {
                benchmark?.cleanup()
                System.gc()
            }
        }
    }

    private fun runMidasBenchmark() {
        resultTextView.text = "Running MiDaS benchmark..."
        setButtonsEnabled(false)

        CoroutineScope(Dispatchers.IO).launch {
            var benchmark: MidasBenchmark? = null
            try {
                benchmark = MidasBenchmark(this@MainActivity)
                val result = benchmark.runBenchmark(warmupRuns = 3, benchmarkRuns = 10)
                val outputBitmap = benchmark.lastOutputBitmap

                withContext(Dispatchers.Main) {
                    displayResults(result, outputBitmap)
                }
            } catch (e: Exception) {
                withContext(Dispatchers.Main) {
                    resultTextView.text = "Error: ${e.message}"
                    setButtonsEnabled(true)
                }
            } finally {
                benchmark?.cleanup()
                System.gc()
            }
        }
    }

    private fun runDepthAnythingBenchmark() {
        resultTextView.text = "Running Depth Anything V2 benchmark..."
        setButtonsEnabled(false)

        CoroutineScope(Dispatchers.IO).launch {
            var benchmark: DepthAnythingBenchmark? = null
            try {
                benchmark = DepthAnythingBenchmark(this@MainActivity)
                val result = benchmark.runBenchmark(warmupRuns = 3, benchmarkRuns = 10)
                val outputBitmap = benchmark.lastOutputBitmap

                withContext(Dispatchers.Main) {
                    displayResults(result, outputBitmap)
                }
            } catch (e: Exception) {
                withContext(Dispatchers.Main) {
                    resultTextView.text = "Error: ${e.message}"
                    setButtonsEnabled(true)
                }
            } finally {
                benchmark?.cleanup()
                System.gc()
            }
        }
    }
}