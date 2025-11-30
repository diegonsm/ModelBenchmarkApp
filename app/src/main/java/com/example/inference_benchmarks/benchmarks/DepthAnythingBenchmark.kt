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

class DepthAnythingBenchmark(
    context: Context
) : BaseBenchmark(
    context = context,
    modelName = "Depth Anything V2",
    frameworkName = "ONNX Runtime"
) {
    private var ortEnvironment: OrtEnvironment? = null
    private var ortSession: OrtSession? = null
    private var preprocessedInput: FloatBuffer? = null
    private var inputShape: LongArray? = null
    private var originalBitmap: Bitmap? = null
    private var inputName: String = "image"
    private var isClosed = false

    private val inputSize = 518

    var lastOutputBitmap: Bitmap? = null
        private set

    override fun loadModel() {
        ortEnvironment = OrtEnvironment.getEnvironment()

        val modelBytes = context.assets.open("depth_anything_v2_small.onnx").readBytes()
        ortSession = ortEnvironment?.createSession(modelBytes)

        inputName = ortSession?.inputNames?.first() ?: "image"
        Log.d("DepthAnything", "Input name: $inputName")

        originalBitmap = BitmapFactory.decodeStream(context.assets.open("sample_image.jpg"))
        originalBitmap?.let {
            preprocessedInput = preprocessImage(it)
        }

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
                        0 -> ((pixel shr 16) and 0xFF) / 255.0f
                        1 -> ((pixel shr 8) and 0xFF) / 255.0f
                        else -> (pixel and 0xFF) / 255.0f
                    }
                    floatBuffer.put((value - mean[c]) / std[c])
                }
            }
        }

        floatBuffer.rewind()
        return floatBuffer
    }

    override fun runInference(): Any {
        val env = ortEnvironment ?: return "error"
        val session = ortSession ?: return "error"
        val input = preprocessedInput ?: return "error"
        val shape = inputShape ?: return "error"

        input.rewind()

        val inputTensor = OnnxTensor.createTensor(
            env,
            input,
            shape
        )

        val output = inputTensor.use {
            session.run(mapOf(inputName to inputTensor))
        }

        val result = output.use {
            try {
                val outputTensor = output.get(0) as? OnnxTensor
                val outputValue = outputTensor?.getValue()

                Log.d("DepthAnything", "Output type: ${outputValue?.javaClass?.name}")

                val depthMap: Array<FloatArray>? = when (outputValue) {
                    is Array<*> -> {
                        val first = (outputValue as Array<*>)[0]
                        when (first) {
                            is Array<*> -> {
                                val inner = first[0]
                                if (inner is FloatArray) {
                                    first as Array<FloatArray>
                                } else if (inner is Array<*>) {
                                    (inner as Array<*>)[0] as? Array<FloatArray>
                                } else null
                            }
                            is FloatArray -> null
                            else -> null
                        }
                    }
                    else -> null
                }

                if (depthMap != null) {
                    Log.d("DepthAnything", "Depth map size: ${depthMap.size} x ${depthMap[0].size}")
                    lastOutputBitmap = depthMapToBitmap(depthMap)
                } else {
                    lastOutputBitmap = originalBitmap?.copy(Bitmap.Config.ARGB_8888, false)
                }
            } catch (e: Exception) {
                Log.e("DepthAnything", "Error: ${e.message}", e)
                lastOutputBitmap = originalBitmap?.copy(Bitmap.Config.ARGB_8888, false)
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

        val origBitmap = originalBitmap
        return if (origBitmap != null) {
            Bitmap.createScaledBitmap(bitmap, origBitmap.width, origBitmap.height, true)
        } else {
            bitmap
        }
    }

    override fun cleanup() {
        if (isClosed) return
        isClosed = true

        try { ortSession?.close() } catch (e: Exception) { }
        ortSession = null

        try { ortEnvironment?.close() } catch (e: Exception) { }
        ortEnvironment = null

        preprocessedInput = null
        originalBitmap = null
        lastOutputBitmap = null
    }
}