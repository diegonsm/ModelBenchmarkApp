package com.example.inference_benchmarks.benchmarks

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.util.Log
import ai.onnxruntime.OnnxJavaType
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.nio.ByteBuffer

class MobileNetSsdBenchmark(
    context: Context
) : BaseBenchmark(
    context = context,
    modelName = "MobileNet-SSD",
    frameworkName = "ONNX Runtime"
) {
    private var ortEnvironment: OrtEnvironment? = null
    private var ortSession: OrtSession? = null
    private lateinit var preprocessedInput: ByteBuffer
    private lateinit var inputShape: LongArray
    private lateinit var originalBitmap: Bitmap
    private lateinit var inputName: String
    private var isClosed = false

    private val inputWidth = 300
    private val inputHeight = 300

    var lastOutputBitmap: Bitmap? = null
        private set

    override fun loadModel() {
        ortEnvironment = OrtEnvironment.getEnvironment()

        val modelBytes = context.assets.open("ssd_mobilenet_v1_12.onnx").readBytes()
        ortSession = ortEnvironment?.createSession(modelBytes)

        inputName = ortSession?.inputNames?.first() ?: "image"

        Log.d("MobileNetSSD", "Input name: $inputName")
        Log.d("MobileNetSSD", "Output names: ${ortSession?.outputNames}")

        originalBitmap = BitmapFactory.decodeStream(context.assets.open("sample_image.jpg"))
        preprocessedInput = preprocessImage(originalBitmap)

        inputShape = longArrayOf(1, inputHeight.toLong(), inputWidth.toLong(), 3)
    }

    private fun preprocessImage(bitmap: Bitmap): ByteBuffer {
        val resizedBitmap = Bitmap.createScaledBitmap(bitmap, inputWidth, inputHeight, true)

        val pixels = IntArray(inputWidth * inputHeight)
        resizedBitmap.getPixels(pixels, 0, inputWidth, 0, 0, inputWidth, inputHeight)

        val byteBuffer = ByteBuffer.allocateDirect(1 * inputHeight * inputWidth * 3)

        for (y in 0 until inputHeight) {
            for (x in 0 until inputWidth) {
                val pixel = pixels[y * inputWidth + x]

                val r = ((pixel shr 16) and 0xFF).toByte()
                val g = ((pixel shr 8) and 0xFF).toByte()
                val b = (pixel and 0xFF).toByte()

                byteBuffer.put(r)
                byteBuffer.put(g)
                byteBuffer.put(b)
            }
        }

        byteBuffer.rewind()
        return byteBuffer
    }

    override fun runInference(): Any {
        val env = ortEnvironment ?: return "error"
        val session = ortSession ?: return "error"

        preprocessedInput.rewind()

        val inputTensor = OnnxTensor.createTensor(
            env,
            preprocessedInput,
            inputShape,
            OnnxJavaType.UINT8
        )

        val output = inputTensor.use {
            session.run(mapOf(inputName to inputTensor))
        }

        val result = output.use {
            Log.d("MobileNetSSD", "Output size: ${output.size()}")

            try {
                val boxesTensor = output.get(0) as? OnnxTensor
                val classesTensor = output.get(1) as? OnnxTensor
                val scoresTensor = output.get(2) as? OnnxTensor

                if (boxesTensor != null && scoresTensor != null) {
                    val boxesValue = boxesTensor.getValue()
                    val scoresValue = scoresTensor.getValue()
                    val classesValue = classesTensor?.getValue()

                    val boxes = boxesValue as? Array<Array<FloatArray>>
                    val scores = scoresValue as? Array<FloatArray>
                    val classes = classesValue as? Array<FloatArray>

                    if (boxes != null && scores != null) {
                        val numDetections = scores[0].count { it > 0.3f }
                        Log.d("MobileNetSSD", "Found $numDetections detections above threshold")

                        lastOutputBitmap = drawDetections(
                            originalBitmap,
                            boxes[0],
                            scores[0],
                            classes?.get(0) ?: FloatArray(scores[0].size) { 0f }
                        )
                    } else {
                        lastOutputBitmap = originalBitmap.copy(Bitmap.Config.ARGB_8888, false)
                    }
                } else {
                    lastOutputBitmap = originalBitmap.copy(Bitmap.Config.ARGB_8888, false)
                }
            } catch (e: Exception) {
                Log.e("MobileNetSSD", "Error: ${e.message}", e)
                lastOutputBitmap = originalBitmap.copy(Bitmap.Config.ARGB_8888, false)
            }

            "done"
        }

        return result
    }

    private fun drawDetections(
        bitmap: Bitmap,
        boxes: Array<FloatArray>,
        scores: FloatArray,
        classes: FloatArray
    ): Bitmap {
        val mutableBitmap = bitmap.copy(Bitmap.Config.ARGB_8888, true)
        val canvas = Canvas(mutableBitmap)
        val paint = Paint().apply {
            color = Color.GREEN
            style = Paint.Style.STROKE
            strokeWidth = 4f
        }
        val textPaint = Paint().apply {
            color = Color.GREEN
            textSize = 30f
        }

        val width = bitmap.width
        val height = bitmap.height

        for (i in scores.indices) {
            if (scores[i] > 0.3f && i < boxes.size) {
                val box = boxes[i]
                if (box.size >= 4) {
                    val top = box[0] * height
                    val left = box[1] * width
                    val bottom = box[2] * height
                    val right = box[3] * width

                    canvas.drawRect(left, top, right, bottom, paint)
                    canvas.drawText(
                        "%.0f: %.1f%%".format(classes[i], scores[i] * 100),
                        left,
                        top - 5,
                        textPaint
                    )
                }
            }
        }

        return mutableBitmap
    }

    override fun cleanup() {
        if (isClosed) return
        isClosed = true

        try { ortSession?.close() } catch (e: Exception) { }
        ortSession = null

        try { ortEnvironment?.close() } catch (e: Exception) { }
        ortEnvironment = null

        lastOutputBitmap = null
    }
}