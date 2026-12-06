package dev.shimmersense.logger

import android.bluetooth.BluetoothManager
import android.content.Context
import android.content.pm.PackageManager
import android.hardware.Sensor
import android.hardware.SensorManager
import android.os.Build
import org.json.JSONObject

/**
 * One-time stock Android hardware & frontier radio capability probe (Phase 1).
 * Checks embedded physical sensors plus Wi-Fi RTT (802.11mc/az), UWB, and BLE features.
 */
object CapabilityProber {
    fun probe(context: Context): JSONObject {
        val pm = context.packageManager
        val sm = context.getSystemService(Context.SENSOR_SERVICE) as SensorManager
        val btMgr = context.getSystemService(Context.BLUETOOTH_SERVICE) as? BluetoothManager
        val btAdapter = btMgr?.adapter

        fun sensorInfo(type: Int): JSONObject {
            val s = sm.getDefaultSensor(type)
            return JSONObject().apply {
                put("available", s != null)
                if (s != null) {
                    put("resolution", s.resolution.toDouble())
                    put("min_delay_us", s.minDelay)
                    put("max_range", s.maximumRange.toDouble())
                }
            }
        }

        val hasUwb = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            pm.hasSystemFeature("android.hardware.uwb")
        } else {
            false
        }

        return JSONObject().apply {
            put("android_api", Build.VERSION.SDK_INT)
            put("wifi_rtt_80211mc", pm.hasSystemFeature(PackageManager.FEATURE_WIFI_RTT))
            put("wifi_aware", pm.hasSystemFeature(PackageManager.FEATURE_WIFI_AWARE))
            put("uwb_supported", hasUwb)
            put("ble_supported", pm.hasSystemFeature(PackageManager.FEATURE_BLUETOOTH_LE))
            put("ble_extended_adv", btAdapter?.isLeExtendedAdvertisingSupported ?: false)
            put("ble_2m_phy", btAdapter?.isLe2MPhySupported ?: false)
            put("ble_coded_phy", btAdapter?.isLeCodedPhySupported ?: false)
            put("gnss_supported", pm.hasSystemFeature(PackageManager.FEATURE_LOCATION_GPS))
            put("telephony_supported", pm.hasSystemFeature(PackageManager.FEATURE_TELEPHONY))
            put("barometer", sensorInfo(Sensor.TYPE_PRESSURE))
            put("magnetometer", sensorInfo(Sensor.TYPE_MAGNETIC_FIELD))
            put("accelerometer", sensorInfo(Sensor.TYPE_ACCELEROMETER))
            put("gyroscope", sensorInfo(Sensor.TYPE_GYROSCOPE))
            put("light", sensorInfo(Sensor.TYPE_LIGHT))
            put("proximity", sensorInfo(Sensor.TYPE_PROXIMITY))
            put("ambient_temp", sensorInfo(Sensor.TYPE_AMBIENT_TEMPERATURE))
        }
    }
}
