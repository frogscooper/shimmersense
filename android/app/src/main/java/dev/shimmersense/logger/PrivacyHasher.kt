package dev.shimmersense.logger

import java.security.MessageDigest
import javax.crypto.Mac
import javax.crypto.spec.SecretKeySpec

/**
 * Deterministic local HMAC-SHA256 identifier hasher matching Python's
 * `shimmersense.privacy.IdentifierHasher` byte-for-byte.
 *
 * When the same local salt is entered on Linux, Windows, and Android, stationary
 * Wi-Fi APs and BLE beacons produce identical anonymized tokens across all devices.
 */
class PrivacyHasher(rawSalt: String) {
    private val salt: String = rawSalt.trim()
    private val keySpec = SecretKeySpec(salt.toByteArray(Charsets.UTF_8), "HmacSHA256")

    val saltFingerprint: String
        get() {
            val md = MessageDigest.getInstance("SHA-256")
            val digest = md.digest("shimmersense-salt-fp:$salt".toByteArray(Charsets.UTF_8))
            return digest.toHex().substring(0, 8)
        }

    fun hashId(namespace: String, rawValue: String?, normalizeMac: Boolean = false): String? {
        if (rawValue == null) return null
        var cleaned = rawValue.trim()
        if (cleaned.isEmpty()) return null
        if (normalizeMac) {
            cleaned = cleaned.lowercase().replace('-', ':')
        }
        val mac = Mac.getInstance("HmacSHA256")
        mac.init(keySpec)
        val digest = mac.doFinal("$namespace:$cleaned".toByteArray(Charsets.UTF_8))
        return "${namespace}_${digest.toHex().substring(0, 12)}"
    }

    fun hashBssid(bssid: String?): String? = hashId("bssid", bssid, normalizeMac = true)
    fun hashSsid(ssid: String?): String? = hashId("ssid", ssid, normalizeMac = false)
    fun hashBleAddr(address: String?): String? = hashId("ble", address, normalizeMac = true)
    fun hashName(name: String?): String? = hashId("name", name, normalizeMac = false)

    private fun ByteArray.toHex(): String = joinToString("") { "%02x".format(it) }
}
