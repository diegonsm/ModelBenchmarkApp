package com.example.inference_benchmarks.results

data class BenchmarkResult(
    val modelName: String,
    val frameworkName: String,
    val warmupRuns: Int,
    val benchmarkRuns: Int,
    val timesMs: List<Double>,
    val minMs: Double,
    val maxMs: Double,
    val avgMs: Double
)