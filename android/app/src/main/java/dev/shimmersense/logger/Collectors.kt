package dev.shimmersense.logger

import android.annotation.SuppressLint
import android.bluetooth.BluetoothManager
import android.bluetooth.le.ScanCallback
import android.bluetooth.le.ScanResult
import android.bluetooth.le.ScanSettings
import android.content.Context
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.location.GnssMeasurementsEvent
import android.location.LocationManager
import android.net.ConnectivityManager
import android.net.NetworkCapabilities
import android.net.wifi.WifiInfo
import android.net.wifi.WifiManager
import android.telephony.CellInfoLte
import android.telephony.CellInfoNr
import android.telephony.CellSignalStrengthNr
import android.telephony.TelephonyManager
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import org.json.JSONArray
import org.json.JSONObject
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.atomic.AtomicLong

typealias RecordEmitter = (SampleRecord) -> Unit

/**
 * Unprivileged multi-modal Android telemetry collectors covering Wi-Fi, BLE,
 * barometer, magnetometer, resting IMU, light/proximity, raw GNSS, and cellular.
 */
class AndroidCollectorSuite(
    private val context: Context,
    private val deviceId: String,
    private val hasher: PrivacyHasher,
    private val scope: CoroutineScope,
    private val emit: RecordEmitter,
) {
    private val seqs = ConcurrentHashMap<String, AtomicLong>()
    private val jobs = mutableListOf<Job>()
    private var bleCallback: ScanCallback? = null
    private var sensorListener: SensorEventListener? = null
    private var gnssCallback: GnssMeasurementsEvent.Callback? = null

    private fun nextSeq(modality: String): Long =
        seqs.computeIfAbsent(modality) { AtomicLong(0L) }.incrementAndGet()

    private fun emitNow(modality: String, data: JSONObject) {
        emit(
            SampleRecord(
                tsWallNs = nowWallNs(),
                tsMonoNs = nowMonoNs(),
                deviceId = deviceId,
                modality = modality,
                seq = nextSeq(modality),
                data = data,
            )
        )
    }

    fun start() {
        startWifiLinkPolling(hz = 5.0)
        startBleScan()
        startEmbeddedSensors()
        startGnssMeasurements()
        startCellularPolling(hz = 0.5)
    }

    fun stop() {
        jobs.forEach { it.cancel() }
        jobs.clear()
        stopBleScan()
        stopEmbeddedSensors()
        stopGnssMeasurements()
    }

    @SuppressLint("MissingPermission")
    private fun startWifiLinkPolling(hz: Double) {
        val cm = context.getSystemService(Context.CONNECTIVITY_SERVICE) as ConnectivityManager
        val wm = context.applicationContext.getSystemService(Context.WIFI_SERVICE) as WifiManager
        val periodMs = (1000.0 / hz).toLong().coerceAtLeast(100L)

        jobs += scope.launch {
            while (isActive) {
                try {
                    val caps = cm.getNetworkCapabilities(cm.activeNetwork)
                    val wifiInfo = (caps?.transportInfo as? WifiInfo)
                    if (wifiInfo != null && caps.hasTransport(NetworkCapabilities.TRANSPORT_WIFI)) {
                        val rawSsid = wifiInfo.ssid?.removePrefix("\"")?.removeSuffix("\"")
                        val payload = JSONObject().apply {
                            put("signal_dbm", wifiInfo.rssi)
                            put("freq_mhz", wifiInfo.frequency)
                            put("tx_bitrate_mbps", wifiInfo.txLinkSpeedMbps.toDouble())
                            put("rx_bitrate_mbps", wifiInfo.rxLinkSpeedMbps.toDouble())
                            put("wifi_standard", wifiInfo.wifiStandard)
                            put("bssid_hash", hasher.hashBssid(wifiInfo.bssid) ?: JSONObject.NULL)
                            put("ssid_hash", hasher.hashSsid(rawSsid) ?: JSONObject.NULL)
                        }
                        emitNow("wifi_link", payload)
                    }
                    // Also emit read-only cached scan results every ~10s (zero active scan calls)
                    if (nextSeq("wifi_scan_tick") % 50L == 1L) {
                        val cached = wm.scanResults
                        if (cached.isNotEmpty()) {
                            val arr = JSONArray()
                            for (sr in cached) {
                                arr.put(
                                    JSONObject().apply {
                                        put("bssid_hash", hasher.hashBssid(sr.BSSID) ?: JSONObject.NULL)
                                        put("freq_mhz", sr.frequency)
                                        put("signal_dbm", sr.level.toDouble())
                                        put("rtt_responder", sr.is80211mcResponder)
                                    }
                                )
                            }
                            emitNow(
                                "wifi_scan",
                                JSONObject().apply {
                                    put("ap_count", cached.size)
                                    put("aps", arr)
                                },
                            )
                        }
                    }
                } catch (_: SecurityException) {
                    // Permission not granted; skip cleanly.
                }
                delay(periodMs)
            }
        }
    }

    @SuppressLint("MissingPermission")
    private fun startBleScan() {
        val btMgr = context.getSystemService(Context.BLUETOOTH_SERVICE) as? BluetoothManager ?: return
        val scanner = btMgr.adapter?.bluetoothLeScanner ?: return
        val settings = ScanSettings.Builder()
            .setScanMode(ScanSettings.SCAN_MODE_LOW_LATENCY)
            .build()

        val cb = object : ScanCallback() {
            override fun onScanResult(callbackType: Int, result: ScanResult) {
                val mfrIds = JSONArray()
                val sparse = result.scanRecord?.manufacturerSpecificData
                if (sparse != null) {
                    for (i in 0 until sparse.size()) {
                        mfrIds.put(sparse.keyAt(i))
                    }
                }
                val payload = JSONObject().apply {
                    put("addr_hash", hasher.hashBleAddr(result.device?.address) ?: JSONObject.NULL)
                    put("rssi_dbm", result.rssi)
                    put("tx_power_dbm", result.txPower)
                    put("name_hash", hasher.hashName(result.scanRecord?.deviceName) ?: JSONObject.NULL)
                    put("manufacturer_ids", mfrIds)
                    put("service_uuid_count", result.scanRecord?.serviceUuids?.size ?: 0)
                    put("service_data_count", result.scanRecord?.serviceData?.size ?: 0)
                }
                emitNow("ble_adv", payload)
            }
        }
        try {
            scanner.startScan(null, settings, cb)
            bleCallback = cb
        } catch (_: SecurityException) {
            // Permission not granted.
        }
    }

    @SuppressLint("MissingPermission")
    private fun stopBleScan() {
        val cb = bleCallback ?: return
        val btMgr = context.getSystemService(Context.BLUETOOTH_SERVICE) as? BluetoothManager
        try {
            btMgr?.adapter?.bluetoothLeScanner?.stopScan(cb)
        } catch (_: SecurityException) {
        }
        bleCallback = null
    }

    private fun startEmbeddedSensors() {
        val sm = context.getSystemService(Context.SENSOR_SERVICE) as SensorManager
        var lastGyro: FloatArray? = null
        var lastProxCm: Float? = null

        val listener = object : SensorEventListener {
            override fun onSensorChanged(event: SensorEvent) {
                when (event.sensor.type) {
                    Sensor.TYPE_PRESSURE -> emitNow(
                        "barometer",
                        JSONObject().put("pressure_hpa", event.values[0].toDouble()),
                    )
                    Sensor.TYPE_MAGNETIC_FIELD -> emitNow(
                        "magnetometer",
                        JSONObject().apply {
                            put("mx", event.values[0].toDouble())
                            put("my", event.values[1].toDouble())
                            put("mz", event.values[2].toDouble())
                        },
                    )
                    Sensor.TYPE_GYROSCOPE -> {
                        lastGyro = event.values.clone()
                    }
                    Sensor.TYPE_ACCELEROMETER -> {
                        val g = lastGyro
                        emitNow(
                            "imu",
                            JSONObject().apply {
                                put("ax", event.values[0].toDouble())
                                put("ay", event.values[1].toDouble())
                                put("az", event.values[2].toDouble())
                                if (g != null) {
                                    put("gx", g[0].toDouble())
                                    put("gy", g[1].toDouble())
                                    put("gz", g[2].toDouble())
                                }
                            },
                        )
                    }
                    Sensor.TYPE_PROXIMITY -> {
                        lastProxCm = event.values[0]
                    }
                    Sensor.TYPE_LIGHT -> emitNow(
                        "light",
                        JSONObject().apply {
                            put("lux", event.values[0].toDouble())
                            if (lastProxCm != null) {
                                put("proximity_cm", lastProxCm!!.toDouble())
                            }
                        },
                    )
                }
            }

            override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) = Unit
        }

        val sensorRates = listOf(
            Sensor.TYPE_PRESSURE to 100_000,       // ~10 Hz barometer
            Sensor.TYPE_MAGNETIC_FIELD to 50_000,  // ~20 Hz magnetometer
            Sensor.TYPE_ACCELEROMETER to 20_000,   // ~50 Hz resting IMU
            Sensor.TYPE_GYROSCOPE to 20_000,       // ~50 Hz gyro
            Sensor.TYPE_LIGHT to 200_000,          // ~5 Hz ambient light
            Sensor.TYPE_PROXIMITY to 200_000,
        )
        for ((type, periodUs) in sensorRates) {
            sm.getDefaultSensor(type)?.let { sensor ->
                sm.registerListener(listener, sensor, periodUs)
            }
        }
        sensorListener = listener
    }

    private fun stopEmbeddedSensors() {
        val l = sensorListener ?: return
        val sm = context.getSystemService(Context.SENSOR_SERVICE) as SensorManager
        sm.unregisterListener(l)
        sensorListener = null
    }

    @SuppressLint("MissingPermission")
    private fun startGnssMeasurements() {
        val lm = context.getSystemService(Context.LOCATION_SERVICE) as LocationManager
        val cb = object : GnssMeasurementsEvent.Callback() {
            override fun onGnssMeasurementsReceived(eventArgs: GnssMeasurementsEvent) {
                val sats = JSONArray()
                for (m in eventArgs.measurements) {
                    sats.put(
                        JSONObject().apply {
                            put("svid", m.svid)
                            put("constellation", m.constellationType)
                            put("cn0_dbhz", m.cn0DbHz)
                            put("multipath", m.multipathIndicator)
                        }
                    )
                }
                emitNow("gnss", JSONObject().put("satellites", sats))
            }
        }
        try {
            lm.registerGnssMeasurementsCallback(context.mainExecutor, cb)
            gnssCallback = cb
        } catch (_: SecurityException) {
        }
    }

    private fun stopGnssMeasurements() {
        val cb = gnssCallback ?: return
        val lm = context.getSystemService(Context.LOCATION_SERVICE) as LocationManager
        lm.unregisterGnssMeasurementsCallback(cb)
        gnssCallback = null
    }

    @SuppressLint("MissingPermission")
    private fun startCellularPolling(hz: Double) {
        val tm = context.getSystemService(Context.TELEPHONY_SERVICE) as TelephonyManager
        val periodMs = (1000.0 / hz).toLong().coerceAtLeast(1000L)
        jobs += scope.launch {
            while (isActive) {
                try {
                    val cells = tm.allCellInfo ?: emptyList()
                    if (cells.isNotEmpty()) {
                        val registered = cells.firstOrNull { it.isRegistered } ?: cells.first()
                        val payload = JSONObject().put("neighbor_count", cells.size)
                        when (registered) {
                            is CellInfoLte -> {
                                payload.put("rat", "lte")
                                payload.put("rsrp_dbm", registered.cellSignalStrength.rsrp)
                                payload.put("rsrq_db", registered.cellSignalStrength.rsrq)
                                payload.put("rssnr_db", registered.cellSignalStrength.rssnr)
                            }
                            is CellInfoNr -> {
                                val ss = registered.cellSignalStrength as? CellSignalStrengthNr
                                payload.put("rat", "nr")
                                if (ss != null) {
                                    payload.put("rsrp_dbm", ss.ssRsrp)
                                    payload.put("rsrq_db", ss.ssRsrq)
                                    payload.put("rssnr_db", ss.ssSinr)
                                }
                            }
                        }
                        emitNow("cellular", payload)
                    }
                } catch (_: SecurityException) {
                }
                delay(periodMs)
            }
        }
    }
}
