package dev.shimmersense.logger

import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import org.json.JSONArray
import org.json.JSONObject
import java.net.HttpURLConnection
import java.net.URL
import java.util.concurrent.ConcurrentLinkedQueue

/**
 * Lightweight HTTP batch streamer sending live v1.0 SampleRecords to `shimmersense hub`.
 */
class HubStreamer(
    private val hubBaseUrl: String,
    private val scope: CoroutineScope,
    private val intervalMs: Long = 500L,
) {
    private val queue = ConcurrentLinkedQueue<JSONObject>()
    private var job: Job? = null

    fun enqueue(record: SampleRecord) {
        if (queue.size < 2000) {
            queue.add(record.toJsonObject())
        }
    }

    fun start() {
        val endpoint = hubBaseUrl.trimEnd('/') + "/api/ingest"
        job = scope.launch(Dispatchers.IO) {
            while (isActive) {
                delay(intervalMs)
                if (queue.isEmpty()) continue
                val batch = JSONArray()
                while (batch.length() < 250) {
                    val item = queue.poll() ?: break
                    batch.put(item)
                }
                if (batch.length() == 0) continue
                try {
                    val conn = (URL(endpoint).openConnection() as HttpURLConnection).apply {
                        requestMethod = "POST"
                        connectTimeout = 2000
                        readTimeout = 2000
                        doOutput = true
                        setRequestProperty("Content-Type", "application/json")
                    }
                    val body = JSONObject().put("records", batch).toString().toByteArray(Charsets.UTF_8)
                    conn.outputStream.use { it.write(body) }
                    conn.responseCode
                    conn.disconnect()
                } catch (_: Exception) {
                    // Hub temporarily unreachable; keep recording locally.
                }
            }
        }
    }

    fun stop() {
        job?.cancel()
        job = null
        queue.clear()
    }
}
