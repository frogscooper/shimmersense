# rssi-sense

Device-free presence and motion detection from the WiFi RSSI and link rate that stock phones and PCs already expose. No CSI, no ESP32, no monitor mode, and no admin rights on the Windows machine.

## Status

Planning. This repository holds the plan and, later, the code. There is no logger yet.

## Why stock chips

Most WiFi sensing work uses Channel State Information (CSI). Consumer Windows and Android stacks do not expose CSI. A second common route puts a Linux WiFi card into monitor mode, which usually needs root and drops your association with the router.

This project stays associated with the home access point and reads only what a normal user can already see: RSSI in dBm, and link rate when the OS will give it. That is a coarser signal than CSI. The realistic target is room-level presence and gross motion (empty, sitting, walking). Breathing, pose, identity, and through-wall imaging are out of scope.

## Hardware on hand

- Windows desktop, no admin rights: MediaTek RZ616 (MT7922) Wi-Fi 6E, associated on 5 GHz. RSSI was about -40 dBm when this was written; that number will move.
- Pixel 10 Pro
- Linux laptop (Omarchy). The WiFi chip is not identified yet.
- RTX 4060 for training

## What we can actually read

### Windows

Primary path: `WlanQueryInterface` from the Native WiFi API (`wlanapi.h`).

- RSSI: opcode `wlan_intf_opcode_rssi`. The value is a `LONG` in dBm. `WlanQuery*` calls require `WLAN_READ_ACCESS` on the relevant WLAN securable object, not an administrator account. This opcode is not on Microsoft's list of BSSID/location-restricted calls.
- Link rate: `ulRxRate` and `ulTxRate` live in `WLAN_ASSOCIATION_ATTRIBUTES`, returned by opcode `wlan_intf_opcode_current_connection`. That opcode can return `ERROR_ACCESS_DENIED` if the user has not granted precise location consent (Windows Settings > Privacy & security > Location). If that happens, fall back to `netsh wlan show interfaces`, which reports Receive-rate and Transmit-rate, and reports Signal as a 0-100 quality value, not raw dBm.
- Do not call `WlanScan` just to refresh the connected-AP RSSI. Microsoft has documented that frequent scans disrupt the current connection. Query the current association, then measure how often the driver actually changes the value. The poll rate is not the sample rate.

### Android (Pixel)

- Connected-network RSSI: `WifiInfo.getRssi()`, in dBm. On Android 12 (API 31) and later, get `WifiInfo` from `ConnectivityManager` / `NetworkCapabilities.getTransportInfo()`. `WifiManager.getConnectionInfo()` is deprecated.
- Android scan throttling (on Android 9 and later, a foreground app is limited to four `WifiManager.startScan()` calls per two minutes, with tighter limits in the background) applies to scans, not to reading the current association's RSSI. Do not use scan results as the primary clock.
- SSID and BSSID are location-sensitive and may be redacted without the usual location permissions. `getRssi()` is not listed among those redacted fields, but this should be checked on the Pixel.

### Linux laptop (later)

`iw dev <iface> link` reports signal in dBm and tx bitrate for the associated AP, in managed mode. Confirm on this laptop whether that command works without root. Monitor mode is not part of the plan.

### Stretch: Wi-Fi RTT

Android Wi-Fi RTT (`WifiRttManager.startRanging`) can measure distance to an access point that supports IEEE 802.11mc FTM, indicated by `ScanResult.is80211mcResponder()`. Two-sided RTT needs that support on the AP. A typical Spectrum consumer router probably does not have it. Check first. If the AP is not a responder, document that and stop. Ranging also needs `ACCESS_FINE_LOCATION`.

## Prior work

RSSI-based device-free sensing is not new. These are sources I actually read, not a survey.

- [Jukić et al., "Detection of presence and number of persons by a Wi-Fi signal: a practical RSSI-based approach"](https://arxiv.org/abs/2308.06773). Presence can often be read from the standard deviation of RSSI, especially when the access point is in the same room. Counting people needed several dedicated detectors and machine learning. Their detectors could sample up to about 200 Hz, which is likely much faster than a stock associated-client RSSI update.

- [m4g3shw4r/wifi-rssi-presence-detector](https://github.com/m4g3shw4r/wifi-rssi-presence-detector) does presence detection from a laptop WiFi card, but it uses monitor mode, needs sudo, and drops the WiFi connection while it runs.

The narrower constraint here is: associated-link RSSI and rate on stock Windows, Android, and later Linux, as a normal user.

## Limits (be honest about these)

- One scalar per device (plus maybe link rate), not per-subcarrier amplitude and phase.
- Walking vs empty should be easier than sitting still vs empty.
- Results will depend on geometry (who is between the machine and the router), other motion in the room, and how often the driver updates RSSI.
- Published accuracies from multi-detector, high-rate, or monitor-mode setups will not transfer as-is.
- This is not a privacy-free sensor. It can only see effects on the radio path of the machines running the logger.

## License

MIT. See [LICENSE](LICENSE).

The build plan, including how to evaluate without leaking train data into the test set, is in [ROADMAP.md](ROADMAP.md).
