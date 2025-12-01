package com.example.inference_benchmarks.benchmarks

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Color
import android.util.Log
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.nio.FloatBuffer

class MidasBenchmark(
    context: Context
) : BaseBenchmark(
    context = context,
    modelName = "MiDaS v2.1 Small",
    frameworkName = "ONNX Runtime"
) {
    private lateinit var ortEnvironment: OrtEnvironment
    private lateinit var ortSession: OrtSession
    private lateinit var preprocessedInput: FloatBuffer
    private lateinit var inputShape: LongArray
    private lateinit var originalBitmap: Bitmap
    private lateinit var inputName: String

    private val inputSize = 256

    var lastOutputBitmap: Bitmap? = null
        private set

    override fun loadModel() {
        ortEnvironment = OrtEnvironment.getEnvironment()

        val modelBytes = context.assets.open("midas_v21_small_256.onnx").readBytes()
        ortSession = ortEnvironment.createSession(modelBytes)

        inputName = ortSession.inputNames.first()
        Log.d("MidasBenchmark", "Input name: $inputName")
        Log.d("MidasBenchmark", "Output names: ${ortSession.outputNames}")

        originalBitmap = BitmapFactory.decodeStream(context.assets.open("sample_image.jpg"))
        preprocessedInput = preprocessImage(originalBitmap)

        inputShape = longArrayOf(1, 3, inputSize.toLong(), inputSize.toLong())
    }

    private fun preprocessImage(bitmap: Bitmap): FloatBuffer {
        val resizedBitmap = Bitmap.createScaledBitmap(bitmap, inputSize, inputSize, true)

        val pixels = IntArray(inputSize * inputSize)
        resizedBitmap.getPixels(pixels, 0, inputSize, 0, 0, inputSize, inputSize)

        val floatBuffer = FloatBuffer.allocate(1 * 3 * inputSize * inputSize)

        val mean = floatArrayOf(0.485f, 0.456f, 0.406f)
        val std = floatArrayOf(0.229f, 0.224f, 0.225f)

        for (c in 0 until 3) {
            for (y in 0 until inputSize) {
                for (x in 0 until inputSize) {
                    val pixel = pixels[y * inputSize + x]
                    val value = when (c) {
                        0 -> ((pixel shr 16) and 0xFF) / 255.0f  // R
                        1 -> ((pixel shr 8) and 0xFF) / 255.0f   // G
                        else -> (pixel and 0xFF) / 255.0f        // B
                    }
                    floatBuffer.put((value - mean[c]) / std[c])
                }
            }
        }

        floatBuffer.rewind()
        return floatBuffer
    }

    override fun runInference(): Any {
        preprocessedInput.rewind()

        val inputTensor = OnnxTensor.createTensor(
            ortEnvironment,
            preprocessedInput,
            inputShape
        )

        val output = inputTensor.use {
            ortSession.run(mapOf(inputName to inputTensor))
        }

        val result = output.use {
            try {
                val outputTensor = output.get(0) as? OnnxTensor
                val depthMap = outputTensor?.getValue() as? Array<Array<FloatArray>>

                if (depthMap != null) {
                    lastOutputBitmap = depthMapToBitmap(depthMap[0])
                } else {
                    Log.e("MidasBenchmark", "Could not parse depth output")
                    lastOutputBitmap = originalBitmap.copy(Bitmap.Config.ARGB_8888, false)
                }
            } catch (e: Exception) {
                Log.e("MidasBenchmark", "Error: ${e.message}", e)
                lastOutputBitmap = originalBitmap.copy(Bitmap.Config.ARGB_8888, false)
            }

            "done"
        }

        return result
    }

    private fun depthMapToBitmap(depthMap: Array<FloatArray>): Bitmap {
        val height = depthMap.size
        val width = depthMap[0].size

        var minVal = Float.MAX_VALUE
        var maxVal = Float.MIN_VALUE
        for (y in 0 until height) {
            for (x in 0 until width) {
                val v = depthMap[y][x]
                if (v < minVal) minVal = v
                if (v > maxVal) maxVal = v
            }
        }

        val range = maxVal - minVal
        val bitmap = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)

        for (y in 0 until height) {
            for (x in 0 until width) {
                val normalized = ((depthMap[y][x] - minVal) / range * 255).toInt().coerceIn(0, 255)
                val inverted = 255 - normalized 
                bitmap.setPixel(x, y, Color.rgb(inverted, inverted, inverted))
            }
        }

        return Bitmap.createScaledBitmap(bitmap, originalBitmap.width, originalBitmap.height, true)
    }

    override fun cleanup() {
        ortSession.close()
        ortEnvironment.close()
    }
}