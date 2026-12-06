package dev.shimmersense.logger

import android.Manifest
import android.os.Bundle
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.lifecycle.lifecycleScope
import java.util.UUID

class MainActivity : AppCompatActivity() {
    private lateinit var sessionManager: SessionManager
    private lateinit var statusText: TextView
    private lateinit var saltInput: EditText
    private lateinit var hubInput: EditText
    private lateinit var roomInput: EditText

    private val permLauncher = registerForActivityResult(
        ActivityResultContracts.RequestMultiplePermissions()
    ) { results ->
        val granted = results.count { it.value }
        statusText.text = "Permissions updated ($granted/${results.size} granted)."
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        sessionManager = SessionManager(this, lifecycleScope)

        val prefs = getSharedPreferences("shimmersense", MODE_PRIVATE)
        val savedSalt = prefs.getString("salt", null) ?: UUID.randomUUID().toString().replace("-", "").also {
            prefs.edit().putString("salt", it).apply()
        }

        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(40, 32, 40, 32)
        }

        val title = TextView(this).apply {
            text = "Shimmersense Multi-Modal Logger (v1.0)"
            textSize = 20f
        }
        statusText = TextView(this).apply {
            text = "Salt fingerprint: ${PrivacyHasher(savedSalt).saltFingerprint}"
            setPadding(0, 12, 0, 20)
        }

        saltInput = EditText(this).apply {
            hint = "Shared privacy salt (match desktop/laptop)"
            setText(savedSalt)
        }
        hubInput = EditText(this).apply {
            hint = "Optional Hub URL (e.g. http://192.168.1.10:8765)"
        }
        roomInput = EditText(this).apply {
            hint = "Room label (e.g. office)"
        }

        val permBtn = Button(this).apply {
            text = "1. Grant Radio & Sensor Permissions"
            setOnClickListener {
                permLauncher.launch(
                    arrayOf(
                        Manifest.permission.ACCESS_FINE_LOCATION,
                        Manifest.permission.BLUETOOTH_SCAN,
                        Manifest.permission.BLUETOOTH_CONNECT,
                        Manifest.permission.READ_PHONE_STATE,
                    )
                )
            }
        }

        val probeBtn = Button(this).apply {
            text = "2. Probe Phone Chips (RTT / UWB / Sensors)"
            setOnClickListener {
                val cap = CapabilityProber.probe(this@MainActivity)
                statusText.text = cap.toString(2)
            }
        }

        val toggleBtn = Button(this).apply {
            text = "3. Start Recording Session"
            setOnClickListener {
                val salt = saltInput.text.toString().trim().ifEmpty { savedSalt }
                prefs.edit().putString("salt", salt).apply()
                if (!sessionManager.isRecording) {
                    val dir = sessionManager.startSession(
                        salt = salt,
                        room = roomInput.text.toString().trim(),
                        hubUrl = hubInput.text.toString().trim().ifEmpty { null },
                    )
                    text = "Stop Recording"
                    statusText.text = "Recording -> ${dir.absolutePath}\nSalt FP: ${PrivacyHasher(salt).saltFingerprint}"
                } else {
                    val dir = sessionManager.stopSession(room = roomInput.text.toString().trim())
                    text = "3. Start Recording Session"
                    statusText.text = "Saved session -> ${dir?.absolutePath}"
                }
            }
        }

        root.addView(title)
        root.addView(statusText)
        root.addView(saltInput)
        root.addView(hubInput)
        root.addView(roomInput)
        root.addView(permBtn)
        root.addView(probeBtn)
        root.addView(toggleBtn)

        val markerTitle = TextView(this).apply {
            text = "Live Phase 2 State & Event Markers:"
            setPadding(0, 24, 0, 8)
        }
        root.addView(markerTitle)

        val states = listOf("empty", "sitting_still", "working_at_desk", "walking_los", "walking_nlos")
        for (st in states) {
            root.addView(
                Button(this).apply {
                    text = "State: $st"
                    setOnClickListener {
                        if (sessionManager.isRecording) {
                            sessionManager.emitMarker("state_change", st)
                            statusText.text = "Stamped state: $st"
                        }
                    }
                }
            )
        }

        val events = listOf("door_open", "door_close", "light_toggle", "enter_room", "leave_room")
        for (ev in events) {
            root.addView(
                Button(this).apply {
                    text = "Event: $ev"
                    setOnClickListener {
                        if (sessionManager.isRecording) {
                            sessionManager.emitMarker("discrete_event", ev)
                            statusText.text = "Stamped event: $ev"
                        }
                    }
                }
            )
        }

        setContentView(ScrollView(this).apply { addView(root) })
    }
}
