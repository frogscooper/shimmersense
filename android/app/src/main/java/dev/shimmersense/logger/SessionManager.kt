package dev.shimmersense.logger

import android.content.Context
import kotlinx.coroutines.CoroutineScope
import org.json.JSONObject
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.TimeZone
import java.util.UUID
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.atomic.AtomicLong

/**
 * Manages unified v1.0 JSONL + manifest.json session recording and optional LAN hub streaming.
 */
class SessionManager(
    private val context: Context,
    private val scope: CoroutineScope,
) {
    private var suite: AndroidCollectorSuite? = null
    private var streamer: HubStreamer? = null
    private val writers = ConcurrentHashMap<String, JsonlStreamWriter>()
    private val markerSeq = AtomicLong(0L)
    private var sessionDir: File? = null
    private var sessionId: String = ""
    private var deviceId: String = "android-phone"
    private var createdUtc: String = ""
    private var startMonoNs: Long = 0L
    private var saltFingerprint: String = ""

    val isRecording: Boolean
        get() = suite != null

    fun startSession(
        salt: String,
        deviceId: String = "android-phone",
        room: String = "",
        hubUrl: String? = null,
    ): File {
        val hasher = PrivacyHasher(salt)
        this.deviceId = deviceId
        this.saltFingerprint = hasher.saltFingerprint
        this.createdUtc = utcNowIso()
        this.startMonoNs = nowMonoNs()

        val sdf = SimpleDateFormat("yyyyMMdd'T'HHmmss'Z'", Locale.US).apply {
            timeZone = TimeZone.getTimeZone("UTC")
        }
        val shortHex = UUID.randomUUID().toString().replace("-", "").substring(0, 6)
        this.sessionId = "${sdf.format(Date())}_${deviceId}_$shortHex"

        val baseDir = context.getExternalFilesDir("sessions") ?: File(context.filesDir, "sessions")
        val dir = File(baseDir, sessionId).apply { mkdirs() }
        File(dir, "streams").mkdirs()
        this.sessionDir = dir
        writers.clear()
        markerSeq.set(0L)

        if (!hubUrl.isNullOrBlank()) {
            streamer = HubStreamer(hubUrl.trim(), scope).also { it.start() }
        }

        emitMarker("session_start", label = null)

        val collectorSuite = AndroidCollectorSuite(
            context = context,
            deviceId = deviceId,
            hasher = hasher,
            scope = scope,
        ) { record ->
            val w = writers.computeIfAbsent(record.modality) { mod ->
                JsonlStreamWriter(File(dir, "streams/$mod.jsonl"), modality = mod)
            }
            w.write(record)
            streamer?.enqueue(record)
        }
        collectorSuite.start()
        suite = collectorSuite

        saveManifest(endedUtc = null, durationS = null, room = room)
        return dir
    }

    fun emitMarker(event: String, label: String?) {
        val dir = sessionDir ?: return
        val w = writers.computeIfAbsent("marker") {
            JsonlStreamWriter(File(dir, "streams/marker.jsonl"), modality = "marker")
        }
        val payload = JSONObject().apply {
            put("event", event)
            if (label != null) put("label", label)
        }
        val rec = SampleRecord(
            tsWallNs = nowWallNs(),
            tsMonoNs = nowMonoNs(),
            deviceId = deviceId,
            modality = "marker",
            seq = markerSeq.incrementAndGet(),
            data = payload,
        )
        w.write(rec)
        streamer?.enqueue(rec)
    }

    fun stopSession(room: String = ""): File? {
        suite?.stop()
        suite = null
        emitMarker("session_end", label = null)
        streamer?.stop()
        streamer = null

        val durationS = (nowMonoNs() - startMonoNs) / 1e9
        writers.values.forEach { it.close() }
        saveManifest(endedUtc = utcNowIso(), durationS = durationS, room = room)
        val finished = sessionDir
        sessionDir = null
        return finished
    }

    private fun saveManifest(endedUtc: String?, durationS: Double?, room: String) {
        val dir = sessionDir ?: return
        val manifest = buildManifestJson(
            sessionId = sessionId,
            deviceId = deviceId,
            createdUtc = createdUtc,
            endedUtc = endedUtc,
            durationS = durationS,
            saltFingerprint = saltFingerprint,
            streams = writers,
            room = room,
        )
        File(dir, "manifest.json").writeText(manifest.toString(2) + "\n")
    }
}
