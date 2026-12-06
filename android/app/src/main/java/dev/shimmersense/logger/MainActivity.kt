package dev.shimmersense.logger

import android.Manifest
import android.content.Intent
import android.graphics.Color
import android.graphics.Typeface
import android.os.Bundle
import android.view.WindowManager
import android.widget.Button
import android.widget.EditText
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.lifecycle.lifecycleScope
import java.util.UUID

class MainActivity : AppCompatActivity() {
    private lateinit var sessionManager: SessionManager
    private lateinit var muonHunter: MuonHunter

    private lateinit var muonBanner: TextView
    private lateinit var muonStatsText: TextView
    private lateinit var muonLightText: TextView
    private lateinit var muonBtn: Button
    private lateinit var hitGallery: LinearLayout

    private lateinit var statusText: TextView
    private lateinit var saltInput: EditText
    private lateinit var hubInput: EditText
    private lateinit var roomInput: EditText

    private val renderedHitIds = HashSet<Int>()

    private val permLauncher = registerForActivityResult(
        ActivityResultContracts.RequestMultiplePermissions()
    ) { results ->
        val granted = results.count { it.value }
        statusText.text = "Permissions updated ($granted/${results.size} granted)."
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)

        sessionManager = SessionManager(this, lifecycleScope)

        val prefs = getSharedPreferences("shimmersense", MODE_PRIVATE)
        val savedSalt = prefs.getString("salt", null) ?: UUID.randomUUID().toString().replace("-", "").also {
            prefs.edit().putString("salt", it).apply()
        }

        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(36, 28, 36, 48)
            setBackgroundColor(Color.parseColor("#0B0E14"))
        }

        fun headerView(label: String): TextView = TextView(this).apply {
            text = label
            textSize = 18f
            setTypeface(null, Typeface.BOLD)
            setTextColor(Color.parseColor("#E6EDF3"))
            setPadding(0, 20, 0, 8)
        }

        fun bodyView(initial: String, colorHex: String = "#8B949E"): TextView = TextView(this).apply {
            text = initial
            textSize = 13f
            setTextColor(Color.parseColor(colorHex))
            setPadding(0, 4, 0, 8)
        }

        // === SECTION 1: COSMIC-RAY MUON HUNTER ===
        root.addView(headerView("Shimmersense · Cosmic-Ray Muon Hunter"))

        muonBanner = TextView(this).apply {
            text = "IDLE · Lay phone camera-down on bed or under blanket, then tap Start."
            textSize = 14f
            setTypeface(null, Typeface.BOLD)
            setTextColor(Color.parseColor("#79C0FF"))
            setBackgroundColor(Color.parseColor("#161B22"))
            setPadding(24, 20, 24, 20)
        }
        muonLightText = bodyView("Light-Leak Gate: not checked yet", "#E3B341")
        muonStatsText = bodyView("Frames: 0 | Hot px masked: 0 | Hits: 0 (0 tracks, 0 worms, 0 spots)", "#C9D1D9")

        val grantAllBtn = Button(this).apply {
            text = "1. Grant Camera & Sensor Permissions"
            setOnClickListener {
                permLauncher.launch(
                    arrayOf(
                        Manifest.permission.CAMERA,
                        Manifest.permission.ACCESS_FINE_LOCATION,
                        Manifest.permission.BLUETOOTH_SCAN,
                        Manifest.permission.BLUETOOTH_CONNECT,
                        Manifest.permission.READ_PHONE_STATE,
                    )
                )
            }
        }

        muonBtn = Button(this).apply {
            text = "2. Start Muon Hunt (5s Countdown + Darkness Check)"
            setOnClickListener {
                if (!muonHunter.isRunning) {
                    startMuonHuntUi(countdownSec = 5)
                } else {
                    stopMuonHuntUi()
                }
            }
        }

        hitGallery = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(0, 10, 0, 10)
        }

        root.addView(muonBanner)
        root.addView(muonLightText)
        root.addView(muonStatsText)
        root.addView(grantAllBtn)
        root.addView(muonBtn)
        root.addView(headerView("Captured Particle Hits (128x128 RAW Crops)"))
        root.addView(hitGallery)

        muonHunter = MuonHunter(this) { st ->
            runOnUiThread {
                muonBanner.text = "[${st.phase}] ${st.message}"
                muonBanner.setTextColor(
                    when (st.phase) {
                        MuonPhase.HUNTING -> Color.parseColor("#56D364")
                        MuonPhase.PAUSED_LIGHT_LEAK, MuonPhase.ERROR -> Color.parseColor("#FF7B72")
                        MuonPhase.VERIFYING_DARKNESS, MuonPhase.CALIBRATING_HOT_PIXELS -> Color.parseColor("#E3B341")
                        else -> Color.parseColor("#79C0FF")
                    }
                )
                val lc = st.lightCheck
                if (lc != null) {
                    val icon = if (lc.passed) "PASS" else "FAIL"
                    muonLightText.text = "Light Gate [$icon] · ${lc.mode}\n" +
                        "Med=${"%.1f".format(lc.centerMedian)} (black=${"%.0f".format(lc.blackLevel)}) · " +
                        "EdgeLeak(${lc.worstBorder})=+${"%.1f".format(lc.maxBorderExcess)} DN · " +
                        "Noise σ=${"%.2f".format(lc.readNoiseStd)} DN"
                    muonLightText.setTextColor(
                        Color.parseColor(if (lc.passed) "#56D364" else "#FF7B72")
                    )
                }
                val ratePerHr = if (st.elapsedSeconds >= 30) {
                    "%.1f/hr".format(st.totalHits * 3600.0 / st.elapsedSeconds)
                } else {
                    "—"
                }
                muonStatsText.text = "Elapsed: ${st.elapsedSeconds}s · Frames: ${st.framesScanned} " +
                    "(rejected: ${st.lightRejectedFrames}) · Hot px masked: ${st.hotPixelsMasked}\n" +
                    "Hits: ${st.totalHits} ($ratePerHr) · Tracks: ${st.tracks} · Worms: ${st.worms} · Spots: ${st.spots}"

                val hit = st.latestHit
                if (hit != null && renderedHitIds.add(hit.id)) {
                    addHitCard(hit)
                }
                if (!muonHunter.isRunning) {
                    muonBtn.text = "2. Start Muon Hunt (5s Countdown + Darkness Check)"
                }
            }
        }

        // === SECTION 2: MULTI-MODAL RF & PHYSICAL LOGGER ===
        root.addView(headerView("Multi-Modal RF + Sensor Logger (v1.0)"))
        statusText = bodyView("Salt fingerprint: ${PrivacyHasher(savedSalt).saltFingerprint}", "#C9D1D9")
        saltInput = EditText(this).apply {
            hint = "Shared privacy salt (match laptop/desktop)"
            setText(savedSalt)
            setTextColor(Color.WHITE)
            setHintTextColor(Color.GRAY)
        }
        hubInput = EditText(this).apply {
            hint = "Optional Hub URL (e.g. http://192.168.1.10:8765)"
            setTextColor(Color.WHITE)
            setHintTextColor(Color.GRAY)
        }
        roomInput = EditText(this).apply {
            hint = "Room label (e.g. office)"
            setTextColor(Color.WHITE)
            setHintTextColor(Color.GRAY)
        }

        val probeBtn = Button(this).apply {
            text = "Probe Phone Chips (RTT / UWB / Sensors)"
            setOnClickListener {
                val cap = CapabilityProber.probe(this@MainActivity)
                statusText.text = cap.toString(2)
            }
        }

        val toggleBtn = Button(this).apply {
            text = "Start Multi-Modal Session"
            setOnClickListener {
                val salt = saltInput.text.toString().trim().ifEmpty { savedSalt }
                prefs.edit().putString("salt", salt).apply()
                if (!sessionManager.isRecording) {
                    val dir = sessionManager.startSession(
                        salt = salt,
                        room = roomInput.text.toString().trim(),
                        hubUrl = hubInput.text.toString().trim().ifEmpty { null },
                    )
                    text = "Stop Multi-Modal Session"
                    statusText.text = "Recording -> ${dir.absolutePath}\nSalt FP: ${PrivacyHasher(salt).saltFingerprint}"
                } else {
                    val dir = sessionManager.stopSession(room = roomInput.text.toString().trim())
                    text = "Start Multi-Modal Session"
                    statusText.text = "Saved session -> ${dir?.absolutePath}"
                }
            }
        }

        root.addView(statusText)
        root.addView(saltInput)
        root.addView(hubInput)
        root.addView(roomInput)
        root.addView(probeBtn)
        root.addView(toggleBtn)

        setContentView(ScrollView(this).apply { addView(root) })
        handleControlIntent(intent)
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        setIntent(intent)
        handleControlIntent(intent)
    }

    private fun handleControlIntent(ctrlIntent: Intent?) {
        if (ctrlIntent == null) return
        if (ctrlIntent.getBooleanExtra("autostop_muon", false)) {
            if (muonHunter.isRunning) {
                stopMuonHuntUi()
            }
        } else if (ctrlIntent.getBooleanExtra("autostart_muon", false)) {
            if (!muonHunter.isRunning) {
                val countdown = ctrlIntent.getIntExtra("countdown_sec", 3)
                val targetIso = ctrlIntent.getIntExtra("iso", 3200)
                val targetExposureMs = ctrlIntent.getLongExtra("exposure_ms", 450L)
                startMuonHuntUi(countdownSec = countdown, targetIso = targetIso, targetExposureMs = targetExposureMs)
            }
        }
    }

    private fun startMuonHuntUi(countdownSec: Int, targetIso: Int = 3200, targetExposureMs: Long = 450L) {
        renderedHitIds.clear()
        hitGallery.removeAllViews()
        setScreenBrightness(0.02f)
        muonHunter.start(countdownSec = countdownSec, targetIso = targetIso, targetExposureMs = targetExposureMs)
        muonBtn.text = "Stop Muon Hunt"
    }

    private fun stopMuonHuntUi() {
        muonHunter.stop()
        setScreenBrightness(WindowManager.LayoutParams.BRIGHTNESS_OVERRIDE_NONE)
        muonBtn.text = "2. Start Muon Hunt (5s Countdown + Darkness Check)"
    }

    private fun setScreenBrightness(level: Float) {
        val lp = window.attributes
        lp.screenBrightness = level
        window.attributes = lp
    }

    private fun addHitCard(hit: MuonHit) {
        val row = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            setBackgroundColor(Color.parseColor("#161B22"))
            setPadding(16, 16, 16, 16)
        }
        val img = ImageView(this).apply {
            setImageBitmap(hit.bitmap)
            layoutParams = LinearLayout.LayoutParams(192, 192)
        }
        val info = TextView(this).apply {
            text = "#${hit.id} · ${hit.classification}\n" +
                "Pixels: ${hit.pixelCount} · Peak: +${hit.peakDn} DN\n" +
                "Aspect: ${hit.aspectRatio} · Pos: (${hit.centerX}, ${hit.centerY})\n" +
                "${hit.timestampUtc.takeLast(13)}"
            textSize = 12f
            setTextColor(Color.parseColor("#E6EDF3"))
            setPadding(20, 4, 4, 4)
        }
        row.addView(img)
        row.addView(info)
        hitGallery.addView(row, 0)
    }

    override fun onDestroy() {
        super.onDestroy()
        if (muonHunter.isRunning) {
            muonHunter.stop()
        }
    }
}
