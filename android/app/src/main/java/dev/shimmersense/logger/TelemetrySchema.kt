package dev.shimmersense.logger

import android.os.Build
import android.os.SystemClock
import org.json.JSONObject
import java.io.BufferedWriter
import java.io.File
import java.io.FileWriter
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.TimeZone

const val SCHEMA_VERSION = "1.0"

fun utcNowIso(): String {
    val sdf = SimpleDateFormat("yyyy-MM-dd'T'HH:mm:ss.SSSXXX", Locale.US)
    sdf.timeZone = TimeZone.getTimeZone("UTC")
    return sdf.format(Date())
}

fun localDayStr(): String = SimpleDateFormat("yyyy-MM-dd", Locale.US).format(Date())

fun nowWallNs(): Long = System.currentTimeMillis() * 1_000_000L

fun nowMonoNs(): Long = SystemClock.elapsedRealtimeNanos()

/**
 * Canonical Shimmersense v1.0 telemetry record envelope, identical across
 * Linux, Windows, and Android.
 */
data class SampleRecord(
    val tsWallNs: Long,
    val tsMonoNs: Long,
    val deviceId: String,
    val modality: String,
    val seq: Long,
    val data: JSONObject,
    val schemaVersion: String = SCHEMA_VERSION,
) {
    fun toJsonObject(): JSONObject = JSONObject().apply {
        put("schema_version", schemaVersion)
        put("ts_wall_ns", tsWallNs)
        put("ts_mono_ns", tsMonoNs)
        put("device_id", deviceId)
        put("modality", modality)
        put("seq", seq)
        put("data", data)
    }

    fun toJsonLine(): String = toJsonObject().toString()
}

class JsonlStreamWriter(
    val file: File,
    val modality: String,
    val configuredHz: Double? = null,
) {
    private var writer: BufferedWriter? = null
    var sampleCount: Long = 0L
        private set
    var firstWallNs: Long? = null
        private set
    var lastWallNs: Long? = null
        private set
    var firstMonoNs: Long? = null
        private set
    var lastMonoNs: Long? = null
        private set

    @Synchronized
    fun write(record: SampleRecord) {
        if (writer == null) {
            file.parentFile?.mkdirs()
            writer = BufferedWriter(FileWriter(file, true))
        }
        writer?.apply {
            write(record.toJsonLine())
            newLine()
            flush()
        }
        sampleCount += 1L
        if (firstWallNs == null) {
            firstWallNs = record.tsWallNs
            firstMonoNs = record.tsMonoNs
        }
        lastWallNs = record.tsWallNs
        lastMonoNs = record.tsMonoNs
    }

    @Synchronized
    fun close() {
        writer?.flush()
        writer?.close()
        writer = null
    }

    fun toManifestJson(relPath: String): JSONObject {
        val effHz: Double? = if (sampleCount >= 2 && firstMonoNs != null && lastMonoNs != null) {
            val dtS = (lastMonoNs!! - firstMonoNs!!) / 1e9
            if (dtS > 0.0) ((sampleCount - 1) / dtS) else null
        } else {
            null
        }
        return JSONObject().apply {
            put("file", relPath)
            put("modality", modality)
            put("configured_hz", configuredHz ?: JSONObject.NULL)
            put("sample_count", sampleCount)
            put("first_ts_wall_ns", firstWallNs ?: JSONObject.NULL)
            put("last_ts_wall_ns", lastWallNs ?: JSONObject.NULL)
            put("first_ts_mono_ns", firstMonoNs ?: JSONObject.NULL)
            put("last_ts_mono_ns", lastMonoNs ?: JSONObject.NULL)
            put("effective_hz", effHz ?: JSONObject.NULL)
            put("error_count", 0)
        }
    }
}

fun buildManifestJson(
    sessionId: String,
    deviceId: String,
    createdUtc: String,
    endedUtc: String?,
    durationS: Double?,
    saltFingerprint: String,
    streams: Map<String, JsonlStreamWriter>,
    room: String = "",
    notes: String = "",
): JSONObject {
    val deviceObj = JSONObject().apply {
        put("device_id", deviceId)
        put("platform", "android")
        put("os_release", "Android-${Build.VERSION.RELEASE}-API${Build.VERSION.SDK_INT}")
        put("python_version", "kotlin")
        put("hostname_hash", JSONObject.NULL)
        put("wifi_interface", "wlan0")
        put("wifi_driver", JSONObject.NULL)
        put("bt_available", true)
        put("hardware_notes", "")
    }
    val contextObj = JSONObject().apply {
        put("room", room)
        put("layout_notes", "")
        put("device_placement", "")
        put("ambient_notes", notes)
        put("tags", org.json.JSONArray())
    }
    val privacyObj = JSONObject().apply {
        put("identifiers_hashed", true)
        put("salt_fingerprint", saltFingerprint)
        put("raw_identifiers_stored", false)
    }
    val streamsObj = JSONObject()
    for ((mod, w) in streams) {
        streamsObj.put(mod, w.toManifestJson("streams/$mod.jsonl"))
    }
    return JSONObject().apply {
        put("schema_version", SCHEMA_VERSION)
        put("session_id", sessionId)
        put("day", localDayStr())
        put("created_utc", createdUtc)
        put("ended_utc", endedUtc ?: JSONObject.NULL)
        put("duration_s", durationS ?: JSONObject.NULL)
        put("device", deviceObj)
        put("context", contextObj)
        put("streams", streamsObj)
        put("privacy", privacyObj)
    }
}
