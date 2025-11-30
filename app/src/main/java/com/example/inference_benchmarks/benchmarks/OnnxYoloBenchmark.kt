package com.example.inference_benchmarks.benchmarks

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import ai.onnxruntime.OnnxJavaType
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.extensions.OrtxPackage
import java.nio.ByteBuffer
import java.util.Collections

class OnnxYoloBenchmark(
    context: Context
) : BaseBenchmark(
    context = context,
    modelName = "YOLOv8n",
    frameworkName = "ONNX Runtime"
) {
    private var ortEnvironment: OrtEnvironment? = null
    private var ortSession: OrtSession? = null
    private lateinit var testImageBytes: ByteArray
    private var isClosed = false

    var lastOutputBitmap: Bitmap? = null
        private set

    override fun loadModel() {
        ortEnvironment = OrtEnvironment.getEnvironment()

        val sessionOptions = OrtSession.SessionOptions()
        sessionOptions.registerCustomOpLibrary(OrtxPackage.getLibraryPath())

        val modelBytes = context.assets.open("yolov8n_with_pre_post_processing.onnx").readBytes()
        ortSession = ortEnvironment?.createSession(modelBytes, sessionOptions)

        testImageBytes = context.assets.open("sample_image.jpg").readBytes()
    }

    override fun runInference(): Any {
        val env = ortEnvironment ?: return emptyArray<FloatArray>()
        val session = ortSession ?: return emptyArray<FloatArray>()

        val shape = longArrayOf(testImageBytes.size.toLong())
        val inputTensor = OnnxTensor.createTensor(
            env,
            ByteBuffer.wrap(testImageBytes),
            shape,
            OnnxJavaType.UINT8
        )

        val output = inputTensor.use {
            session.run(
                Collections.singletonMap("image", inputTensor),
                setOf("image_out", "scaled_box_out_next")
            )
        }

        val result = output.use {
            val imageBytes = output.get(0)?.value as ByteArray
            val boxes = output.get(1)?.value as Array<FloatArray>

            lastOutputBitmap = BitmapFactory.decodeByteArray(imageBytes, 0, imageBytes.size)

            boxes
        }

        return result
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