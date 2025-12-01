package com.example.inference_benchmarks

import android.os.Bundle
import android.os.VibrationEffect
import android.os.Vibrator
import android.os.VibratorManager
import android.speech.tts.TextToSpeech
import android.widget.Button
import android.widget.EditText
import android.widget.TextView
import android.view.View
import android.animation.ArgbEvaluator
import android.animation.ValueAnimator
import android.graphics.Color
import androidx.appcompat.app.AppCompatActivity
import java.util.Locale

class TTSHapticDemoActivity : AppCompatActivity(), TextToSpeech.OnInitListener {

    private lateinit var tts: TextToSpeech
    private lateinit var vibrator: Vibrator
    private lateinit var statusText: TextView
    private lateinit var ttsInput: EditText
    private lateinit var feedbackIndicator: View

    private var isTTSReady = false

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_tts_haptic_demo)

        // Initialize TTS
        tts = TextToSpeech(this, this)

        // Initialize Vibrator
        vibrator = if (android.os.Build.VERSION.SDK_INT >= android.os.Build.VERSION_CODES.S) {
            val vibratorManager = getSystemService(VIBRATOR_MANAGER_SERVICE) as VibratorManager
            vibratorManager.defaultVibrator
        } else {
            @Suppress("DEPRECATION")
            getSystemService(VIBRATOR_SERVICE) as Vibrator
        }

        // Get views
        statusText = findViewById(R.id.statusText)
        ttsInput = findViewById(R.id.ttsInput)
        feedbackIndicator = findViewById(R.id.feedbackIndicator)

        // TTS Button
        findViewById<Button>(R.id.speakButton).setOnClickListener {
            speak(ttsInput.text.toString())
            flashIndicator(Color.parseColor("#4CAF50"))
        }

        // Haptic Buttons
        findViewById<Button>(R.id.hapticLightButton).setOnClickListener {
            vibrateLight()
            flashIndicator(Color.parseColor("#4CAF50"))
            updateStatus("✓ Light tap triggered - Safe path indication")
        }

        findViewById<Button>(R.id.hapticMediumButton).setOnClickListener {
            vibrateMedium()
            flashIndicator(Color.parseColor("#FF9800"))
            updateStatus("✓ Medium pulse triggered - Caution signal")
        }

        findViewById<Button>(R.id.hapticStrongButton).setOnClickListener {
            vibrateStrong()
            flashIndicator(Color.parseColor("#F44336"))
            updateStatus("✓ Strong vibration triggered - Danger warning!")
        }

        // Combined Alert Buttons
        findViewById<Button>(R.id.alertObstacleButton).setOnClickListener {
            alertObstacle()
            flashIndicator(Color.parseColor("#F44336"))
        }

        findViewById<Button>(R.id.alertTurnButton).setOnClickListener {
            alertTurn()
            flashIndicator(Color.parseColor("#2196F3"))
        }

        findViewById<Button>(R.id.alertClearButton).setOnClickListener {
            alertClear()
            flashIndicator(Color.parseColor("#4CAF50"))
        }
    }

    private fun flashIndicator(color: Int) {
        feedbackIndicator.visibility = View.VISIBLE

        val colorAnimation = ValueAnimator.ofObject(ArgbEvaluator(), color, Color.TRANSPARENT)
        colorAnimation.duration = 1000
        colorAnimation.addUpdateListener { animator ->
            feedbackIndicator.setBackgroundColor(animator.animatedValue as Int)
        }
        colorAnimation.start()
    }

    override fun onInit(status: Int) {
        if (status == TextToSpeech.SUCCESS) {
            val result = tts.setLanguage(Locale.US)
            if (result == TextToSpeech.LANG_MISSING_DATA || result == TextToSpeech.LANG_NOT_SUPPORTED) {
                updateStatus("TTS: Language not supported")
            } else {
                isTTSReady = true
                updateStatus("✓ TTS Ready - All systems operational")
            }
        } else {
            updateStatus("TTS initialization failed")
        }
    }

    private fun speak(text: String) {
        if (isTTSReady) {
            tts.speak(text, TextToSpeech.QUEUE_FLUSH, null, "utteranceId")
            updateStatus("✓ Speaking: \"$text\"")
        } else {
            updateStatus("TTS not ready")
        }
    }

    private fun vibrateLight() {
        if (android.os.Build.VERSION.SDK_INT >= android.os.Build.VERSION_CODES.O) {
            vibrator.vibrate(VibrationEffect.createOneShot(50, VibrationEffect.DEFAULT_AMPLITUDE))
        } else {
            @Suppress("DEPRECATION")
            vibrator.vibrate(50)
        }
    }

    private fun vibrateMedium() {
        if (android.os.Build.VERSION.SDK_INT >= android.os.Build.VERSION_CODES.O) {
            vibrator.vibrate(VibrationEffect.createWaveform(longArrayOf(0, 100, 100, 100), -1))
        } else {
            @Suppress("DEPRECATION")
            vibrator.vibrate(longArrayOf(0, 100, 100, 100), -1)
        }
    }

    private fun vibrateStrong() {
        if (android.os.Build.VERSION.SDK_INT >= android.os.Build.VERSION_CODES.O) {
            vibrator.vibrate(VibrationEffect.createWaveform(
                longArrayOf(0, 200, 100, 200, 100, 200),
                intArrayOf(0, 255, 0, 255, 0, 255),
                -1
            ))
        } else {
            @Suppress("DEPRECATION")
            vibrator.vibrate(longArrayOf(0, 200, 100, 200, 100, 200), -1)
        }
    }

    private fun alertObstacle() {
        vibrateStrong()
        speak("Warning! Obstacle detected ahead. Please stop.")
        updateStatus("⚠️ OBSTACLE ALERT\nHaptic: Strong vibration pattern\nTTS: Warning message spoken")
    }

    private fun alertTurn() {
        vibrateMedium()
        speak("Turn right in 3 meters")
        updateStatus("↱ TURN ALERT\nHaptic: Medium pulse pattern\nTTS: Direction spoken")
    }

    private fun alertClear() {
        vibrateLight()
        speak("Path is clear. Continue walking.")
        updateStatus("✓ PATH CLEAR\nHaptic: Light confirmation tap\nTTS: Confirmation spoken")
    }

    private fun updateStatus(message: String) {
        statusText.text = message
    }

    override fun onDestroy() {
        tts.stop()
        tts.shutdown()
        super.onDestroy()
    }
}