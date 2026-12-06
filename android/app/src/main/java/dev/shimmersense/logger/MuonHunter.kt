package dev.shimmersense.logger

import android.annotation.SuppressLint
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Color
import android.graphics.ImageFormat
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraDevice
import android.hardware.camera2.CameraManager
import android.hardware.camera2.CameraMetadata
import android.hardware.camera2.CaptureRequest
import android.media.Image
import android.media.ImageReader
import android.os.Handler
import android.os.HandlerThread
import android.util.Size
import org.json.JSONObject
import java.io.File
import java.io.FileOutputStream
import java.util.ArrayDeque
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sqrt

enum class MuonPhase {
    IDLE,
    COUNTDOWN,
    VERIFYING_DARKNESS,
    CALIBRATING_HOT_PIXELS,
    HUNTING,
    PAUSED_LIGHT_LEAK,
    ERROR,
}

data class LightCheckMetrics(
    val passed: Boolean,
    val reason: String,
    val mode: String,
    val width: Int,
    val height: Int,
    val blackLevel: Double,
    val centerMedian: Double,
    val maxBorderExcess: Double,
    val worstBorder: String,
    val readNoiseStd: Double,
)

data class MuonHit(
    val id: Int,
    val timestampUtc: String,
    val classification: String, // "MUON_TRACK", "WORM", "SPOT"
    val pixelCount: Int,
    val peakDn: Int,
    val sumDn: Long,
    val aspectRatio: Double,
    val centerX: Int,
    val centerY: Int,
    val iso: Int,
    val exposureMs: Long,
    val cropFile: File,
    val bitmap: Bitmap,
)

data class MuonStatus(
    val phase: MuonPhase,
    val message: String,
    val sensorMode: String = "",
    val framesScanned: Int = 0,
    val lightRejectedFrames: Int = 0,
    val hotPixelsMasked: Int = 0,
    val elapsedSeconds: Long = 0,
    val lightCheck: LightCheckMetrics? = null,
    val totalHits: Int = 0,
    val tracks: Int = 0,
    val worms: Int = 0,
    val spots: Int = 0,
    val latestHit: MuonHit? = null,
)

/**
 * Camera2 RAW_SENSOR cosmic-ray muon & ionizing radiation track hunter.
 *
 * Scientific pipeline (DECO / CRAYFIS methodology):
 * 1. Locks manual exposure (400-500ms), high ISO, and disables ISP denoising & hot-pixel hiding.
 * 2. Strict pre-hunt darkness verification: checks median DN vs sensor black level,
 *    all four border strips for edge light leaks (e.g., raised camera bar), and live
 *    readout noise (std > 0) before allowing hunting to start.
 * 3. Hot-pixel mask calibration over dark frames (plus dynamic masking of repeat coordinates).
 * 4. 8-connected multi-pixel clustering + PCA aspect-ratio classification into
 *    MUON_TRACK, WORM, and SPOT; saves only zoomed 128x128 false-color crops & JSONL metadata.
 */
class MuonHunter(
    private val context: Context,
    private val onStatus: (MuonStatus) -> Unit,
) {
    private var bgThread: HandlerThread? = null
    private var bgHandler: Handler? = null
    private var cameraDevice: CameraDevice? = null
    private var captureSession: CameraCaptureSession? = null
    private var imageReader: ImageReader? = null

    private var isRawMode = true
    private var imgWidth = 0
    private var imgHeight = 0
    private var sensorBlackLevel = 64.0
    private var chosenIso = 3200
    private var chosenExposureNs = 450_000_000L

    private var rawScratch: ShortArray? = null
    private var yuvScratch: ByteArray? = null

    @Volatile
    private var running = false
    private var phase = MuonPhase.IDLE
    private var startTimeMs = 0L
    private var verifyFrames = 0
    private var calibFrames = 0
    private var framesScanned = 0
    private var lightRejectedFrames = 0

    private val verifyMedians = mutableListOf<Double>()
    private val verifyNoiseStds = mutableListOf<Double>()
    private val calibHitCounts = HashMap<Long, Int>()
    private val hotPixelMask = HashSet<Long>()
    private val sessionCoordCounts = HashMap<Long, Int>()

    private var calibratedSigma = 4.0
    private var calibratedBaseline = 64.0
    private var lastLightMetrics: LightCheckMetrics? = null

    private var hitCounter = 0
    private var trackCount = 0
    private var wormCount = 0
    private var spotCount = 0
    private var latestHit: MuonHit? = null
    private var hitsDir: File? = null
    private var logFile: File? = null

    val isRunning: Boolean
        get() = running

    fun start(countdownSec: Int = 5) {
        if (running) return
        running = true
        phase = MuonPhase.COUNTDOWN
        verifyFrames = 0
        calibFrames = 0
        framesScanned = 0
        lightRejectedFrames = 0
        verifyMedians.clear()
        verifyNoiseStds.clear()
        calibHitCounts.clear()
        hotPixelMask.clear()
        sessionCoordCounts.clear()
        hitCounter = 0
        trackCount = 0
        wormCount = 0
        spotCount = 0
        latestHit = null

        val base = context.getExternalFilesDir("muon_hits") ?: File(context.filesDir, "muon_hits")
        val sessionName = "hunt_${System.currentTimeMillis()}"
        hitsDir = File(base, sessionName).apply { mkdirs() }
        logFile = File(hitsDir, "muon_hits.jsonl")

        bgThread = HandlerThread("MuonCameraBg").also { it.start() }
        bgHandler = Handler(bgThread!!.looper)

        if (countdownSec > 0) {
            runCountdown(countdownSec)
        } else {
            bgHandler?.post { openCamera() }
        }
    }

    private fun runCountdown(remaining: Int) {
        if (!running) return
        if (remaining <= 0) {
            emitStatus(MuonPhase.VERIFYING_DARKNESS, "Opening raw sensor & verifying darkness...")
            bgHandler?.post { openCamera() }
            return
        }
        emitStatus(
            MuonPhase.COUNTDOWN,
            "Place phone camera-down on bed / under blanket in ${remaining}s...",
        )
        bgHandler?.postDelayed({ runCountdown(remaining - 1) }, 1000L)
    }

    fun stop() {
        running = false
        val h = bgHandler
        if (h != null) {
            h.post {
                closeCameraInternal()
                bgThread?.quitSafely()
                bgThread = null
                bgHandler = null
            }
        } else {
            closeCameraInternal()
        }
        phase = MuonPhase.IDLE
        emitStatus(MuonPhase.IDLE, "Stopped. Scanned $framesScanned frames, found $hitCounter hits.")
    }

    private fun closeCameraInternal() {
        try {
            captureSession?.stopRepeating()
        } catch (_: Exception) {
        }
        try {
            captureSession?.close()
        } catch (_: Exception) {
        }
        captureSession = null
        try {
            cameraDevice?.close()
        } catch (_: Exception) {
        }
        cameraDevice = null
        try {
            imageReader?.close()
        } catch (_: Exception) {
        }
        imageReader = null
    }

    @SuppressLint("MissingPermission")
    private fun openCamera() {
        if (!running) return
        val cm = context.getSystemService(Context.CAMERA_SERVICE) as CameraManager
        var chosenId: String? = null
        var chosenChars: CameraCharacteristics? = null
        var rawSupported = false

        // Prefer main rear camera supporting RAW_SENSOR
        for (id in cm.cameraIdList) {
            val chars = cm.getCameraCharacteristics(id)
            if (chars.get(CameraCharacteristics.LENS_FACING) != CameraCharacteristics.LENS_FACING_BACK) {
                continue
            }
            val caps = chars.get(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES) ?: IntArray(0)
            val hasRaw = caps.contains(CameraMetadata.REQUEST_AVAILABLE_CAPABILITIES_RAW)
            if (hasRaw) {
                chosenId = id
                chosenChars = chars
                rawSupported = true
                break
            }
            if (chosenId == null) {
                chosenId = id
                chosenChars = chars
            }
        }

        if (chosenId == null || chosenChars == null) {
            fail("No rear camera found on this device.")
            return
        }

        val map = chosenChars.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)
        if (map == null) {
            fail("Camera stream configuration unavailable.")
            return
        }

        val targetFormat: Int
        val chosenSize: Size
        if (rawSupported) {
            val rawSizes = map.getOutputSizes(ImageFormat.RAW_SENSOR) ?: emptyArray()
            // Pick largest RAW <= 16 MP (e.g., standard 12.5 MP RAW) to stay fast & responsive
            val picked = rawSizes
                .filter { it.width.toLong() * it.height.toLong() <= 16_500_000L }
                .maxByOrNull { it.width.toLong() * it.height.toLong() }
                ?: rawSizes.minByOrNull { it.width.toLong() * it.height.toLong() }
            if (picked != null) {
                isRawMode = true
                targetFormat = ImageFormat.RAW_SENSOR
                chosenSize = picked
            } else {
                isRawMode = false
                targetFormat = ImageFormat.YUV_420_888
                chosenSize = pickYuvSize(map.getOutputSizes(ImageFormat.YUV_420_888))
            }
        } else {
            isRawMode = false
            targetFormat = ImageFormat.YUV_420_888
            chosenSize = pickYuvSize(map.getOutputSizes(ImageFormat.YUV_420_888))
        }

        imgWidth = chosenSize.width
        imgHeight = chosenSize.height

        // Read hardware black level pattern for RAW mode
        sensorBlackLevel = if (isRawMode) {
            val blp = chosenChars.get(CameraCharacteristics.SENSOR_BLACK_LEVEL_PATTERN)
            if (blp != null) {
                (0 until 4).map { blp.getOffsetForIndex(it % 2, it / 2).toDouble() }.average()
            } else {
                64.0
            }
        } else {
            16.0
        }

        val isoRange = chosenChars.get(CameraCharacteristics.SENSOR_INFO_SENSITIVITY_RANGE)
        chosenIso = if (isoRange != null) {
            min(isoRange.upper, max(isoRange.lower, 3200))
        } else {
            1600
        }
        val expRange = chosenChars.get(CameraCharacteristics.SENSOR_INFO_EXPOSURE_TIME_RANGE)
        chosenExposureNs = if (expRange != null) {
            min(expRange.upper, max(expRange.lower, 450_000_000L))
        } else {
            350_000_000L
        }

        imageReader = ImageReader.newInstance(imgWidth, imgHeight, targetFormat, 2).apply {
            setOnImageAvailableListener({ reader ->
                val img = reader.acquireLatestImage() ?: return@setOnImageAvailableListener
                try {
                    if (running) {
                        processFrame(img)
                    }
                } finally {
                    img.close()
                }
            }, bgHandler)
        }

        try {
            cm.openCamera(
                chosenId,
                object : CameraDevice.StateCallback() {
                    override fun onOpened(camera: CameraDevice) {
                        cameraDevice = camera
                        startCaptureSession(camera)
                    }

                    override fun onDisconnected(camera: CameraDevice) {
                        camera.close()
                        fail("Camera disconnected.")
                    }

                    override fun onError(camera: CameraDevice, error: Int) {
                        camera.close()
                        fail("Camera open error ($error).")
                    }
                },
                bgHandler,
            )
        } catch (exc: Exception) {
            fail("Failed to open camera: ${exc.message}")
        }
    }

    private fun pickYuvSize(sizes: Array<Size>?): Size {
        val list = sizes?.toList() ?: emptyList()
        return list.filter { it.width <= 1920 && it.height <= 1440 }
            .maxByOrNull { it.width * it.height }
            ?: list.firstOrNull()
            ?: Size(1280, 720)
    }

    @Suppress("DEPRECATION")
    private fun startCaptureSession(camera: CameraDevice) {
        val surface = imageReader?.surface ?: return
        try {
            camera.createCaptureSession(
                listOf(surface),
                object : CameraCaptureSession.StateCallback() {
                    override fun onConfigured(session: CameraCaptureSession) {
                        if (!running) return
                        captureSession = session
                        val req = camera.createCaptureRequest(CameraDevice.TEMPLATE_MANUAL).apply {
                            addTarget(surface)
                            set(CaptureRequest.CONTROL_MODE, CaptureRequest.CONTROL_MODE_OFF)
                            set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_OFF)
                            set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_OFF)
                            set(CaptureRequest.CONTROL_AWB_MODE, CaptureRequest.CONTROL_AWB_MODE_OFF)
                            set(CaptureRequest.SENSOR_SENSITIVITY, chosenIso)
                            set(CaptureRequest.SENSOR_EXPOSURE_TIME, chosenExposureNs)
                            set(CaptureRequest.NOISE_REDUCTION_MODE, CaptureRequest.NOISE_REDUCTION_MODE_OFF)
                            set(CaptureRequest.HOT_PIXEL_MODE, CaptureRequest.HOT_PIXEL_MODE_OFF)
                            set(CaptureRequest.SHADING_MODE, CaptureRequest.SHADING_MODE_OFF)
                            set(CaptureRequest.STATISTICS_HOT_PIXEL_MAP_MODE, false)
                        }.build()

                        phase = MuonPhase.VERIFYING_DARKNESS
                        startTimeMs = System.currentTimeMillis()
                        emitStatus(
                            phase,
                            "Verifying pitch-darkness (${modeLabel()})...",
                        )
                        session.setRepeatingRequest(req, null, bgHandler)
                    }

                    override fun onConfigureFailed(session: CameraCaptureSession) {
                        fail("Failed to configure Camera2 capture session.")
                    }
                },
                bgHandler,
            )
        } catch (exc: Exception) {
            fail("Capture session error: ${exc.message}")
        }
    }

    private fun modeLabel(): String =
        "${if (isRawMode) "RAW_SENSOR" else "YUV"} ${imgWidth}x${imgHeight} ISO$chosenIso ${chosenExposureNs / 1_000_000}ms"

    private fun loadPixels(image: Image): Int {
        val total = imgWidth * imgHeight
        if (isRawMode) {
            val plane = image.planes[0]
            val buf = plane.buffer
            val shortBuf = buf.asShortBuffer()
            if (rawScratch == null || rawScratch!!.size < total) {
                rawScratch = ShortArray(total)
            }
            val arr = rawScratch!!
            val rowStrideShorts = plane.rowStride / 2
            if (rowStrideShorts == imgWidth) {
                shortBuf.get(arr, 0, total)
            } else {
                for (y in 0 until imgHeight) {
                    shortBuf.position(y * rowStrideShorts)
                    shortBuf.get(arr, y * imgWidth, imgWidth)
                }
            }
        } else {
            val plane = image.planes[0]
            val buf = plane.buffer
            if (yuvScratch == null || yuvScratch!!.size < total) {
                yuvScratch = ByteArray(total)
            }
            val arr = yuvScratch!!
            val rowStride = plane.rowStride
            if (rowStride == imgWidth) {
                buf.get(arr, 0, total)
            } else {
                for (y in 0 until imgHeight) {
                    buf.position(y * rowStride)
                    buf.get(arr, y * imgWidth, imgWidth)
                }
            }
        }
        return total
    }

    private inline fun pixelAt(idx: Int): Int =
        if (isRawMode) (rawScratch!![idx].toInt() and 0xFFFF) else (yuvScratch!![idx].toInt() and 0xFF)

    private fun evaluateDarkness(): LightCheckMetrics {
        val step = max(4, min(imgWidth, imgHeight) / 140)
        val borderX = max(16, (imgWidth * 0.08).toInt())
        val borderY = max(16, (imgHeight * 0.08).toInt())

        val centerVals = ArrayList<Int>(4096)
        val topVals = ArrayList<Int>(1024)
        val botVals = ArrayList<Int>(1024)
        val leftVals = ArrayList<Int>(1024)
        val rightVals = ArrayList<Int>(1024)

        var y = 0
        while (y < imgHeight) {
            val rowOff = y * imgWidth
            var x = 0
            while (x < imgWidth) {
                val v = pixelAt(rowOff + x)
                when {
                    y < borderY -> topVals.add(v)
                    y >= imgHeight - borderY -> botVals.add(v)
                    x < borderX -> leftVals.add(v)
                    x >= imgWidth - borderX -> rightVals.add(v)
                    else -> centerVals.add(v)
                }
                x += step
            }
            y += step
        }

        centerVals.sort()
        val med = if (centerVals.isNotEmpty()) centerVals[centerVals.size / 2].toDouble() else 0.0
        val p16 = if (centerVals.size > 10) centerVals[(centerVals.size * 16) / 100].toDouble() else med
        val p84 = if (centerVals.size > 10) centerVals[(centerVals.size * 84) / 100].toDouble() else med
        val robustStd = max(0.0, (p84 - p16) * 0.5)

        fun medOf(list: ArrayList<Int>): Double {
            if (list.isEmpty()) return med
            list.sort()
            return list[list.size / 2].toDouble()
        }

        val borders = listOf(
            "top" to (medOf(topVals) - med),
            "bottom" to (medOf(botVals) - med),
            "left" to (medOf(leftVals) - med),
            "right" to (medOf(rightVals) - med),
        )
        val worst = borders.maxByOrNull { it.second } ?: ("none" to 0.0)

        val maxAllowedExcess = if (isRawMode) 22.0 else 10.0
        val maxAllowedEdge = if (isRawMode) 12.0 else 6.0
        val maxAllowedNoise = if (isRawMode) 55.0 else 18.0
        val excessAboveBlack = med - sensorBlackLevel

        val (passed, reason) = when {
            excessAboveBlack > maxAllowedExcess ->
                false to "Too bright (+${"%.1f".format(excessAboveBlack)} DN above black floor). Cover camera tighter!"
            worst.second > maxAllowedEdge ->
                false to "Edge light leak on ${worst.first} (+${"%.1f".format(worst.second)} DN). Tuck camera bar into blanket/bed!"
            robustStd > maxAllowedNoise ->
                false to "High background glow (σ=${"%.1f".format(robustStd)} DN). Move to darker spot."
            robustStd < 0.05 && isRawMode ->
                false to "Zero sensor noise detected (σ=0) — sensor may be electronically blanked."
            else ->
                true to "PITCH DARK VERIFIED ✅ (Med=${"%.1f".format(med)}, Edge=+${"%.1f".format(worst.second)} DN, σ=${"%.1f".format(robustStd)})"
        }

        return LightCheckMetrics(
            passed = passed,
            reason = reason,
            mode = modeLabel(),
            width = imgWidth,
            height = imgHeight,
            blackLevel = sensorBlackLevel,
            centerMedian = med,
            maxBorderExcess = worst.second,
            worstBorder = worst.first,
            readNoiseStd = robustStd,
        )
    }

    private fun processFrame(image: Image) {
        loadPixels(image)
        val metrics = evaluateDarkness()
        lastLightMetrics = metrics

        when (phase) {
            MuonPhase.VERIFYING_DARKNESS -> {
                if (!metrics.passed) {
                    lightRejectedFrames++
                    verifyFrames = 0
                    verifyMedians.clear()
                    verifyNoiseStds.clear()
                    emitStatus(MuonPhase.VERIFYING_DARKNESS, "Waiting for darkness: ${metrics.reason}")
                    return
                }
                verifyFrames++
                verifyMedians.add(metrics.centerMedian)
                verifyNoiseStds.add(metrics.readNoiseStd)
                if (verifyFrames < 4) {
                    emitStatus(
                        MuonPhase.VERIFYING_DARKNESS,
                        "Light check $verifyFrames/4 OK (Edge +${"%.1f".format(metrics.maxBorderExcess)} DN)...",
                    )
                } else {
                    calibratedBaseline = verifyMedians.average()
                    calibratedSigma = max(1.5, verifyNoiseStds.average())
                    phase = MuonPhase.CALIBRATING_HOT_PIXELS
                    calibFrames = 0
                    emitStatus(
                        phase,
                        "Darkness verified! Calibrating hot-pixel mask (0/10)...",
                    )
                }
            }

            MuonPhase.CALIBRATING_HOT_PIXELS -> {
                if (!metrics.passed) {
                    lightRejectedFrames++
                    phase = MuonPhase.VERIFYING_DARKNESS
                    verifyFrames = 0
                    emitStatus(phase, "Light detected during calibration! ${metrics.reason}")
                    return
                }
                val thresh = (calibratedBaseline + max(if (isRawMode) 36.0 else 18.0, 6.5 * calibratedSigma)).toInt()
                val bright = findBrightPixels(thresh, maxCount = 8000)
                if (bright == null) {
                    lightRejectedFrames++
                    return
                }
                for (key in bright) {
                    val c = (calibHitCounts[key] ?: 0) + 1
                    calibHitCounts[key] = c
                    if (c >= 2) {
                        hotPixelMask.add(key)
                    }
                }
                calibFrames++
                if (calibFrames < 10) {
                    emitStatus(
                        phase,
                        "Calibrating hot-pixel mask ($calibFrames/10) · ${hotPixelMask.size} hot px masked...",
                    )
                } else {
                    phase = MuonPhase.HUNTING
                    startTimeMs = System.currentTimeMillis()
                    emitStatus(
                        phase,
                        "HUNTING MUONS 🌌 · ${hotPixelMask.size} hot px masked · leave phone face-down!",
                    )
                }
            }

            MuonPhase.PAUSED_LIGHT_LEAK -> {
                if (metrics.passed) {
                    verifyFrames++
                    if (verifyFrames >= 3) {
                        phase = MuonPhase.HUNTING
                        emitStatus(phase, "Darkness restored — resumed muon hunt!")
                    } else {
                        emitStatus(phase, "Darkness returning ($verifyFrames/3)...")
                    }
                } else {
                    verifyFrames = 0
                    lightRejectedFrames++
                    emitStatus(phase, "PAUSED (light leak): ${metrics.reason}")
                }
            }

            MuonPhase.HUNTING -> {
                if (!metrics.passed) {
                    lightRejectedFrames++
                    verifyFrames = 0
                    phase = MuonPhase.PAUSED_LIGHT_LEAK
                    emitStatus(phase, "PAUSED (phone moved / light leak): ${metrics.reason}")
                    return
                }
                framesScanned++
                val thresh = (calibratedBaseline + max(if (isRawMode) 42.0 else 20.0, 7.0 * calibratedSigma)).toInt()
                val bright = findBrightPixels(thresh, maxCount = 2500)
                if (bright == null) {
                    // Sudden flash / light leak across frame
                    lightRejectedFrames++
                    phase = MuonPhase.PAUSED_LIGHT_LEAK
                    emitStatus(phase, "PAUSED (bright flash / light leak rejected)")
                    return
                }

                if (bright.isNotEmpty()) {
                    analyzeClusters(bright, thresh)
                }

                if (framesScanned % 3 == 0 || latestHit != null) {
                    emitStatus(
                        phase,
                        "HUNTING 🌌 · $framesScanned frames · $hitCounter hits ($trackCount tracks, $wormCount worms, $spotCount spots)",
                    )
                }
            }

            else -> Unit
        }
    }

    private fun packCoord(x: Int, y: Int): Long = (y.toLong() shl 16) or (x.toLong() and 0xFFFFL)

    private fun findBrightPixels(thresh: Int, maxCount: Int): ArrayList<Long>? {
        val out = ArrayList<Long>(64)
        val total = imgWidth * imgHeight
        var i = 0
        while (i < total) {
            val v = pixelAt(i)
            if (v > thresh) {
                val y = i / imgWidth
                val x = i - y * imgWidth
                val key = packCoord(x, y)
                if (!hotPixelMask.contains(key)) {
                    out.add(key)
                    if (out.size > maxCount) {
                        return null
                    }
                }
            }
            i++
        }
        return out
    }

    private fun analyzeClusters(bright: ArrayList<Long>, thresh: Int) {
        val brightSet = HashSet<Long>(bright.size * 2)
        for (k in bright) brightSet.add(k)
        val visited = HashSet<Long>(bright.size * 2)

        for (startKey in bright) {
            if (!visited.add(startKey)) continue
            val queue = ArrayDeque<Long>()
            val cluster = ArrayList<Long>()
            queue.add(startKey)
            while (queue.isNotEmpty()) {
                val cur = queue.removeFirst()
                cluster.add(cur)
                val cx = (cur and 0xFFFFL).toInt()
                val cy = (cur ushr 16).toInt()
                for (dy in -1..1) {
                    val ny = cy + dy
                    if (ny < 0 || ny >= imgHeight) continue
                    for (dx in -1..1) {
                        if (dx == 0 && dy == 0) continue
                        val nx = cx + dx
                        if (nx < 0 || nx >= imgWidth) continue
                        val nk = packCoord(nx, ny)
                        if (brightSet.contains(nk) && visited.add(nk)) {
                            queue.add(nk)
                        }
                    }
                }
            }

            // Dynamic hot-pixel suppression: if any single pixel repeats >=3 times across session, mask it
            if (cluster.size == 1) {
                val c = (sessionCoordCounts[startKey] ?: 0) + 1
                sessionCoordCounts[startKey] = c
                if (c >= 3) hotPixelMask.add(startKey)
                continue
            }

            // Require >= 3 connected pixels (or >= 2 super-bright > 15 sigma) to reject thermal noise
            var peakDn = 0
            var sumDn = 0L
            var sumX = 0.0
            var sumY = 0.0
            var minX = Int.MAX_VALUE
            var maxX = Int.MIN_VALUE
            var minY = Int.MAX_VALUE
            var maxY = Int.MIN_VALUE

            for (k in cluster) {
                val x = (k and 0xFFFFL).toInt()
                val y = (k ushr 16).toInt()
                val excess = max(1, pixelAt(y * imgWidth + x) - calibratedBaseline.roundToInt())
                if (excess > peakDn) peakDn = excess
                sumDn += excess.toLong()
                sumX += x * excess
                sumY += y * excess
                if (x < minX) minX = x
                if (x > maxX) maxX = x
                if (y < minY) minY = y
                if (y > maxY) maxY = y
            }

            val superBrightThreshold = (15.0 * calibratedSigma).toInt()
            if (cluster.size < 3 && peakDn < superBrightThreshold) continue
            // Reject huge clusters (> 400 px) that indicate stray light bleed
            if (cluster.size > 400) continue

            val meanX = sumX / max(1L, sumDn)
            val meanY = sumY / max(1L, sumDn)
            var varX = 0.0
            var varY = 0.0
            var covXY = 0.0
            for (k in cluster) {
                val x = (k and 0xFFFFL).toInt() - meanX
                val y = (k ushr 16).toInt() - meanY
                val w = max(1, pixelAt(((k ushr 16).toInt()) * imgWidth + (k and 0xFFFFL).toInt()) - calibratedBaseline.roundToInt()).toDouble()
                varX += w * x * x
                varY += w * y * y
                covXY += w * x * y
            }
            varX /= max(1L, sumDn)
            varY /= max(1L, sumDn)
            covXY /= max(1L, sumDn)

            val trace = varX + varY
            val disc = sqrt(max(0.0, (varX - varY) * (varX - varY) + 4.0 * covXY * covXY))
            val lam1 = max(0.25, 0.5 * (trace + disc))
            val lam2 = max(0.25, 0.5 * (trace - disc))
            val aspect = sqrt(lam1 / lam2)
            val span = sqrt(((maxX - minX) * (maxX - minX) + (maxY - minY) * (maxY - minY)).toDouble())

            val cls = when {
                span >= 3.5 && aspect >= 2.2 -> "MUON_TRACK"
                cluster.size >= 6 -> "WORM"
                else -> "SPOT"
            }

            // Record hit!
            hitCounter++
            when (cls) {
                "MUON_TRACK" -> trackCount++
                "WORM" -> wormCount++
                else -> spotCount++
            }

            val cx = meanX.roundToInt().coerceIn(0, imgWidth - 1)
            val cy = meanY.roundToInt().coerceIn(0, imgHeight - 1)
            val bmp = renderCropBitmap(cx, cy, peakDn)
            val outDir = hitsDir!!
            val cropFile = File(outDir, "hit_%04d_%s.png".format(hitCounter, cls.lowercase()))
            FileOutputStream(cropFile).use { fos ->
                bmp.compress(Bitmap.CompressFormat.PNG, 100, fos)
            }

            val tsUtc = utcNowIso()
            val hit = MuonHit(
                id = hitCounter,
                timestampUtc = tsUtc,
                classification = cls,
                pixelCount = cluster.size,
                peakDn = peakDn,
                sumDn = sumDn,
                aspectRatio = (aspect * 100.0).roundToInt() / 100.0,
                centerX = cx,
                centerY = cy,
                iso = chosenIso,
                exposureMs = chosenExposureNs / 1_000_000L,
                cropFile = cropFile,
                bitmap = bmp,
            )
            latestHit = hit

            val json = JSONObject().apply {
                put("id", hit.id)
                put("timestamp_utc", tsUtc)
                put("classification", cls)
                put("pixel_count", hit.pixelCount)
                put("peak_dn", hit.peakDn)
                put("sum_dn", hit.sumDn)
                put("aspect_ratio", hit.aspectRatio)
                put("x", cx)
                put("y", cy)
                put("iso", hit.iso)
                put("exposure_ms", hit.exposureMs)
                put("mode", modeLabel())
                put("crop_file", cropFile.name)
            }
            logFile?.appendText(json.toString() + "\n")
            emitStatus(
                phase,
                "HIT #$hitCounter: $cls (${cluster.size}px, peak +$peakDn DN, aspect ${hit.aspectRatio})!",
            )
        }
    }

    private fun renderCropBitmap(cx: Int, cy: Int, peakDn: Int): Bitmap {
        val half = 16
        val size = half * 2
        val scale = 4
        val bmp = Bitmap.createBitmap(size * scale, size * scale, Bitmap.Config.ARGB_8888)
        val normDenom = max(25.0, peakDn.toDouble())
        for (dy in 0 until size) {
            val sy = (cy - half + dy).coerceIn(0, imgHeight - 1)
            for (dx in 0 until size) {
                val sx = (cx - half + dx).coerceIn(0, imgWidth - 1)
                val excess = max(0.0, pixelAt(sy * imgWidth + sx) - calibratedBaseline)
                val t = (excess / normDenom).coerceIn(0.0, 1.0)
                val color = plasmaColor(t)
                for (py in 0 until scale) {
                    for (px in 0 until scale) {
                        bmp.setPixel(dx * scale + px, dy * scale + py, color)
                    }
                }
            }
        }
        return bmp
    }

    private fun plasmaColor(t: Double): Int {
        // Dark-indigo -> cyan -> bright yellow-white colormap for crisp particle visibility
        val r: Int
        val g: Int
        val b: Int
        when {
            t < 0.25 -> {
                val u = t / 0.25
                r = (8 + u * 20).toInt()
                g = (12 + u * 50).toInt()
                b = (24 + u * 130).toInt()
            }
            t < 0.65 -> {
                val u = (t - 0.25) / 0.40
                r = (28 + u * 200).toInt()
                g = (62 + u * 150).toInt()
                b = (154 + u * 70).toInt()
            }
            else -> {
                val u = (t - 0.65) / 0.35
                r = (228 + u * 27).toInt()
                g = (212 + u * 43).toInt()
                b = (224 - u * 40).toInt()
            }
        }
        return Color.rgb(r.coerceIn(0, 255), g.coerceIn(0, 255), b.coerceIn(0, 255))
    }

    private fun fail(msg: String) {
        running = false
        phase = MuonPhase.ERROR
        emitStatus(MuonPhase.ERROR, msg)
    }

    private fun emitStatus(curPhase: MuonPhase, msg: String) {
        val elapsed = if (startTimeMs > 0L && curPhase == MuonPhase.HUNTING) {
            (System.currentTimeMillis() - startTimeMs) / 1000L
        } else {
            0L
        }
        onStatus(
            MuonStatus(
                phase = curPhase,
                message = msg,
                sensorMode = modeLabel(),
                framesScanned = framesScanned,
                lightRejectedFrames = lightRejectedFrames,
                hotPixelsMasked = hotPixelMask.size,
                elapsedSeconds = elapsed,
                lightCheck = lastLightMetrics,
                totalHits = hitCounter,
                tracks = trackCount,
                worms = wormCount,
                spots = spotCount,
                latestHit = latestHit,
            )
        )
    }
}
