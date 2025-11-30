package com.example.inference_benchmarks.benchmarks

import android.content.Context
import com.example.inference_benchmarks.results.BenchmarkResult

abstract class BaseBenchmark(
    protected val context: Context,
    val modelName: String,
    val frameworkName: String
) {

    abstract fun loadModel()
    abstract fun runInference(): Any
    abstract fun cleanup()

    fun runBenchmark(warmupRuns: Int = 3, benchmarkRuns: Int = 10): BenchmarkResult {
        loadModel()

        repeat(warmupRuns) {
            runInference()
        }

        val times = mutableListOf<Double>()

        repeat(benchmarkRuns) {
            val startTime = System.nanoTime()
            runInference()
            val endTime = System.nanoTime()

            val endMs = (endTime - startTime) / 1_000_000.0
            times.add(endMs)
        }

        return BenchmarkResult(
            modelName = modelName,
            frameworkName = frameworkName,
            warmupRuns = warmupRuns,
            benchmarkRuns = benchmarkRuns,
            timesMs = times,
            minMs = times.min(),
            maxMs = times.max(),
            avgMs = times.average()
        )
    }
}