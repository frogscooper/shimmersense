"""Opt-in, privacy-bounded active acoustic & ultrasonic room echolocation (Phase 6 probe #7).

Strictly opt-in and in-memory only: streams raw PCM over PipeWire/PulseAudio pipes
directly into NumPy arrays, deconvolves the Room Impulse Response (RIR) via Farina
exponential sine sweeps, extracts reflector distances, dual-mic bearings, RT60
reverberation time, and estimated room dimensions, then immediately discards all
audio buffers. Zero raw audio is ever written to disk.
"""

from __future__ import annotations

import math
import shutil
import subprocess
import time
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

SPEED_OF_SOUND_MS = 343.0
DEFAULT_SAMPLE_RATE = 48000
DEFAULT_MIC_SPACING_M = 0.075  # Typical laptop dual-DMIC bezel spacing (~7.5 cm)


@dataclass
class AcousticReflector:
    index: int
    distance_m: float
    rel_db: float
    snr_db: float
    azimuth_deg: float  # -90 (left) .. 0 (front/ceiling) .. +90 (right)
    tdoa_us: float
    lr_speaker_db: float
    side: str  # "left", "center", "right"
    surface_hint: str
    position_xyz: tuple[float, float, float]
    band: str  # "broadband" or "ultrasonic"


@dataclass
class BandSonarResult:
    band: str
    f_start_hz: float
    f_end_hz: float
    audible: bool
    direct_snr_db: float
    usable: bool
    rt60_s: float | None
    est_volume_m3: float | None
    reflectors: list[AcousticReflector] = field(default_factory=list)
    echogram_dist_m: list[float] = field(default_factory=list)
    echogram_db: list[float] = field(default_factory=list)
    note: str = ""


@dataclass
class RoomSonarReport:
    sample_rate_hz: int
    ambient_bands_dbfs: dict[str, float]
    ultrasonic: BandSonarResult | None
    broadband: BandSonarResult | None
    inferred_room_xyz_m: tuple[float, float, float]
    inferred_volume_m3: float | None
    rt60_s: float | None
    reflectors: list[AcousticReflector] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def generate_exp_sweep(
    f_start_hz: float,
    f_end_hz: float,
    duration_s: float,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    amplitude: float = 0.16,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a Hann-tapered Farina exponential sine sweep and its exact inverse filter."""
    n = round(duration_s * sample_rate)
    t = np.arange(n, dtype=np.float64) / sample_rate
    k = math.log(f_end_hz / f_start_hz)
    phase = 2.0 * math.pi * f_start_hz * duration_s / k * (np.exp(t * k / duration_s) - 1.0)
    sweep = np.sin(phase)

    # Smooth 12% fade-in/fade-out cosine taper to eliminate speaker click transients (critical for silent ultrasound)
    fade_n = max(32, int(0.12 * n))
    win = np.ones(n, dtype=np.float64)
    ramp = 0.5 * (1.0 - np.cos(np.pi * np.arange(fade_n) / fade_n))
    win[:fade_n] = ramp
    win[-fade_n:] = ramp[::-1]
    sweep = (sweep * win * amplitude).astype(np.float32)

    # Farina amplitude-compensated time-reversed inverse filter
    inv_env = np.exp(-t * k / duration_s)
    inv = (sweep[::-1].astype(np.float64) * inv_env).astype(np.float64)
    # Normalize inverse filter so auto-convolution peak equals 1.0
    n_fft = 1 << math.ceil(math.log2(2 * n))
    auto = np.fft.irfft(np.fft.rfft(sweep.astype(np.float64), n_fft) * np.fft.rfft(inv, n_fft), n_fft)
    peak = float(np.max(np.abs(auto))) or 1.0
    inv = (inv / peak).astype(np.float32)
    return sweep, inv


def bandpass_fft(signal: np.ndarray, sample_rate: int, f_lo: float, f_hi: float) -> np.ndarray:
    """Zero-phase FFT bandpass filter with gentle roll-off."""
    n = len(signal)
    if n < 8:
        return signal
    spec = np.fft.rfft(signal.astype(np.float64))
    freqs = np.fft.rfftfreq(n, 1.0 / sample_rate)
    mask = ((freqs >= f_lo) & (freqs <= f_hi)).astype(np.float64)
    return np.fft.irfft(spec * mask, n).astype(np.float64)


def hilbert_envelope(signal: np.ndarray) -> np.ndarray:
    """Compute analytic signal envelope via FFT Hilbert transform (pure NumPy)."""
    n = len(signal)
    spec = np.fft.fft(signal.astype(np.float64))
    h = np.zeros(n, dtype=np.float64)
    if n % 2 == 0:
        h[0] = 1.0
        h[n // 2] = 1.0
        h[1 : n // 2] = 2.0
    else:
        h[0] = 1.0
        h[1 : (n + 1) // 2] = 2.0
    analytic = np.fft.ifft(spec * h)
    return np.abs(analytic)


def deconvolve_rir(
    recorded: np.ndarray,
    inv_filter: np.ndarray,
    *,
    sample_rate: int,
    f_lo: float,
    f_hi: float,
) -> np.ndarray:
    """Deconvolve recorded audio with Farina inverse filter into a linear RIR."""
    filtered = bandpass_fft(recorded, sample_rate, f_lo, f_hi)
    n_out = len(filtered) + len(inv_filter) - 1
    n_fft = 1 << math.ceil(math.log2(n_out))
    rir = np.fft.irfft(
        np.fft.rfft(filtered, n_fft) * np.fft.rfft(inv_filter.astype(np.float64), n_fft),
        n_fft,
    )[:n_out]
    return rir


def estimate_tdoa_us(
    sig_l: np.ndarray,
    sig_r: np.ndarray,
    *,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    max_lag_us: float = 260.0,
    upsample: int = 8,
) -> float:
    """Sub-sample GCC-PHAT inter-microphone time difference (positive => sound arrives at R first)."""
    n = min(len(sig_l), len(sig_r))
    if n < 16:
        return 0.0
    win = np.hanning(n)
    x = sig_l[:n].astype(np.float64) * win
    y = sig_r[:n].astype(np.float64) * win
    n_fft = 1 << math.ceil(math.log2(2 * n))
    xs = np.fft.rfft(x, n_fft)
    ys = np.fft.rfft(y, n_fft)
    cross = xs * np.conj(ys)
    mag = np.abs(cross)
    reg = 0.02 * float(np.max(mag)) + 1e-12
    gcc = np.fft.irfft(cross / (mag + reg), n_fft * upsample)

    max_shift = round((max_lag_us * 1e-6) * sample_rate * upsample)
    max_shift = max(1, min(max_shift, (n_fft * upsample) // 2 - 1))
    # Rearrange [-max_shift .. +max_shift]
    centered = np.concatenate([gcc[-max_shift:], gcc[: max_shift + 1]])
    best_idx = int(np.argmax(centered))
    lag_samples = (best_idx - max_shift) / float(upsample)
    return round((lag_samples / sample_rate) * 1e6, 2)


def estimate_rt60_schroeder(
    rir_from_direct: np.ndarray,
    *,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
) -> float | None:
    """Estimate RT60 reverberation time via Schroeder backward energy integration (T20)."""
    max_samples = min(len(rir_from_direct), int(0.45 * sample_rate))
    if max_samples < int(0.08 * sample_rate):
        return None
    seg = rir_from_direct[:max_samples].astype(np.float64)
    # Estimate stationary tail noise power from final 15% of segment
    tail_n = max(64, int(0.15 * max_samples))
    noise_pwr = float(np.median(seg[-tail_n:] ** 2))
    energy = np.maximum(seg ** 2 - 1.2 * noise_pwr, 0.0)
    if float(np.sum(energy)) <= 1e-12:
        return None
    edc = np.cumsum(energy[::-1])[::-1]
    edc_db = 10.0 * np.log10(np.maximum(edc, 1e-18) / max(float(edc[0]), 1e-18))

    # Fit linear slope between -5 dB and -22 dB (T17/T20 robust to indoor noise floor)
    idx_5 = np.where(edc_db <= -5.0)[0]
    idx_22 = np.where(edc_db <= -22.0)[0]
    if len(idx_5) == 0 or len(idx_22) == 0:
        return None
    i0 = int(idx_5[0])
    i1 = int(idx_22[0])
    if i1 <= i0 + 10:
        return None
    t = np.arange(i0, i1, dtype=np.float64) / sample_rate
    y = edc_db[i0:i1]
    slope, _intercept = np.polyfit(t, y, 1)
    if slope >= -5.0:
        return None
    rt60 = -60.0 / float(slope)
    if 0.08 <= rt60 <= 3.5:
        return round(rt60, 3)
    return None


def analyze_rir_pair(
    rir_l: np.ndarray,
    rir_r: np.ndarray,
    *,
    band: str,
    f_start_hz: float,
    f_end_hz: float,
    audible: bool,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    rir_left_spk: np.ndarray | None = None,
    rir_right_spk: np.ndarray | None = None,
    min_dist_m: float = 0.45,
    max_dist_m: float = 7.0,
    mic_spacing_m: float = DEFAULT_MIC_SPACING_M,
    receiver_z_m: float = 0.85,
) -> BandSonarResult:
    """Extract direct-path SNR, early reflector peaks, bearings, RT60, and echogram."""
    mono = 0.5 * (rir_l + rir_r)
    env = hilbert_envelope(mono)
    direct_idx = int(np.argmax(env))
    direct_amp = float(env[direct_idx])

    # Measure noise floor far from direct arrival (40..120 ms before direct or 250..450 ms after)
    pre_start = max(0, direct_idx - int(0.10 * sample_rate))
    pre_end = max(0, direct_idx - int(0.015 * sample_rate))
    post_start = min(len(env), direct_idx + int(0.20 * sample_rate))
    post_end = min(len(env), direct_idx + int(0.40 * sample_rate))
    noise_slices = []
    if pre_end - pre_start > 128:
        noise_slices.append(env[pre_start:pre_end])
    if post_end - post_start > 128:
        noise_slices.append(env[post_start:post_end])
    noise_floor = float(np.median(np.concatenate(noise_slices))) if noise_slices else 1e-6
    noise_floor = max(noise_floor, 1e-9)
    direct_snr_db = round(20.0 * math.log10(max(direct_amp, 1e-9) / noise_floor), 2)

    if direct_snr_db < 12.0:
        return BandSonarResult(
            band=band,
            f_start_hz=f_start_hz,
            f_end_hz=f_end_hz,
            audible=audible,
            direct_snr_db=direct_snr_db,
            usable=False,
            rt60_s=None,
            est_volume_m3=None,
            note=f"Hardware rolled off or noise-limited in {f_start_hz:.0f}-{f_end_hz:.0f} Hz (direct SNR {direct_snr_db:.1f} dB < 12 dB).",
        )

    # Slice [0 .. max_dist_m] after direct arrival
    max_lag = min(len(env) - direct_idx - 1, int((2.0 * max_dist_m / SPEED_OF_SOUND_MS) * sample_rate))
    min_lag = int((2.0 * min_dist_m / SPEED_OF_SOUND_MS) * sample_rate)
    if max_lag <= min_lag + 32:
        return BandSonarResult(
            band=band,
            f_start_hz=f_start_hz,
            f_end_hz=f_end_hz,
            audible=audible,
            direct_snr_db=direct_snr_db,
            usable=False,
            rt60_s=None,
            est_volume_m3=None,
            note="Capture tail too short for echo window.",
        )

    post_env = env[direct_idx : direct_idx + max_lag]
    post_l = rir_l[direct_idx : direct_idx + max_lag]
    post_r = rir_r[direct_idx : direct_idx + max_lag]
    post_db = 20.0 * np.log10(np.maximum(post_env, 1e-9) / max(direct_amp, 1e-9))
    noise_rel_db = 20.0 * math.log10(noise_floor / max(direct_amp, 1e-9))

    # Downsample echogram to 140 distance bins (0.05m resolution) for compact JSON/UI
    n_bins = 140
    bin_dists = np.linspace(0.0, max_dist_m, n_bins)
    bin_dbs: list[float] = []
    for idx_b in range(n_bins):
        d0 = max(0.0, bin_dists[idx_b] - 0.025)
        d1 = min(max_dist_m, bin_dists[idx_b] + 0.025)
        s0 = int((2.0 * d0 / SPEED_OF_SOUND_MS) * sample_rate)
        s1 = min(len(post_db), max(s0 + 1, int((2.0 * d1 / SPEED_OF_SOUND_MS) * sample_rate)))
        bin_dbs.append(round(float(np.max(post_db[s0:s1])), 2))

    # Peak picking on distance-smoothed envelope with local median baseline (CFAR detector)
    smooth_w = max(5, int((2.0 * 0.04 / SPEED_OF_SOUND_MS) * sample_rate))
    kernel = np.ones(smooth_w, dtype=np.float64) / smooth_w
    sm_db = np.convolve(post_db, kernel, mode="same")

    sep_samples = max(16, int((2.0 * 0.28 / SPEED_OF_SOUND_MS) * sample_rate))
    bg_half = max(32, int((2.0 * 0.65 / SPEED_OF_SOUND_MS) * sample_rate))
    candidates: list[tuple[float, int, float, float]] = []

    for i in range(min_lag, max_lag - 1):
        val = float(sm_db[i])
        if val < float(sm_db[i - 1]) or val < float(sm_db[i + 1]):
            continue
        snr = val - noise_rel_db
        if snr < 9.0:
            continue
        b0 = max(min_lag, i - bg_half)
        b1 = min(max_lag, i + bg_half)
        local_med = float(np.median(sm_db[b0:b1]))
        prominence = val - local_med
        if prominence < 3.2:
            continue
        candidates.append((prominence + 0.35 * snr, i, val, snr))

    candidates.sort(key=lambda x: x[0], reverse=True)
    selected: list[tuple[int, float, float]] = []
    for _score, idx_s, rel_db, snr_db in candidates:
        if all(abs(idx_s - prev_i) >= sep_samples for prev_i, _, _ in selected):
            selected.append((idx_s, rel_db, snr_db))
        if len(selected) >= 8:
            break
    selected.sort(key=lambda x: x[0])

    # Align optional Left-speaker and Right-speaker RIRs to their own direct arrivals
    lspk_env: np.ndarray | None = None
    rspk_env: np.ndarray | None = None
    if rir_left_spk is not None and rir_right_spk is not None:
        le = hilbert_envelope(rir_left_spk)
        re = hilbert_envelope(rir_right_spk)
        li0 = int(np.argmax(le))
        ri0 = int(np.argmax(re))
        if li0 + max_lag <= len(le) and ri0 + max_lag <= len(re):
            lspk_env = le[li0 : li0 + max_lag] / max(float(le[li0]), 1e-9)
            rspk_env = re[ri0 : ri0 + max_lag] / max(float(re[ri0]), 1e-9)

    max_phys_lag_us = (mic_spacing_m / SPEED_OF_SOUND_MS) * 1e6
    reflectors: list[AcousticReflector] = []
    half_win = int(0.0015 * sample_rate)

    for r_idx, (lag_s, rel_db, snr_db) in enumerate(selected, start=1):
        dist_m = round((lag_s / sample_rate) * SPEED_OF_SOUND_MS * 0.5, 2)
        s0 = max(0, lag_s - half_win)
        s1 = min(len(post_l), lag_s + half_win)
        tdoa_us = estimate_tdoa_us(
            post_l[s0:s1], post_r[s0:s1], sample_rate=sample_rate, max_lag_us=max_phys_lag_us * 1.1
        )
        sin_th = max(-0.98, min(0.98, (tdoa_us * 1e-6 * SPEED_OF_SOUND_MS) / mic_spacing_m))
        az_tdoa = math.degrees(math.asin(sin_th))

        lr_spk_db = 0.0
        if lspk_env is not None and rspk_env is not None:
            l_p = float(np.max(lspk_env[s0:s1])) + 1e-9
            r_p = float(np.max(rspk_env[s0:s1])) + 1e-9
            lr_spk_db = round(20.0 * math.log10(r_p / l_p), 2)
            # Blend dual-mic TDOA with L/R speaker energy asymmetry (clamped ±75 deg)
            az_spk = max(-75.0, min(75.0, lr_spk_db * 10.0))
            az_deg = round(0.65 * az_tdoa + 0.35 * az_spk, 1)
        else:
            az_deg = round(az_tdoa, 1)

        if az_deg <= -18.0:
            side = "left"
        elif az_deg >= 18.0:
            side = "right"
        else:
            side = "center"

        if dist_m < 0.80:
            hint = "desk_or_near_object"
            xyz = (round(dist_m * math.sin(math.radians(az_deg)), 2), round(dist_m * math.cos(math.radians(az_deg)), 2), round(max(0.1, receiver_z_m - 0.35), 2))
        elif side == "center" and 1.4 <= dist_m <= 2.4:
            hint = "ceiling_or_front_wall"
            # Place ceiling candidate overhead at measured height (receiver_z + dist_m) or front wall
            xyz = (0.0, round(dist_m * 0.35, 2), round(min(3.2, receiver_z_m + dist_m * 0.9), 2))
        elif side == "left":
            hint = "left_wall"
            rad = math.radians(az_deg)
            xyz = (round(dist_m * math.sin(rad), 2), round(dist_m * math.cos(rad), 2), round(receiver_z_m + 0.35, 2))
        elif side == "right":
            hint = "right_wall"
            rad = math.radians(az_deg)
            xyz = (round(dist_m * math.sin(rad), 2), round(dist_m * math.cos(rad), 2), round(receiver_z_m + 0.35, 2))
        else:
            hint = "front_or_back_wall"
            rad = math.radians(az_deg)
            xyz = (round(dist_m * math.sin(rad), 2), round(dist_m * math.cos(rad), 2), round(receiver_z_m + 0.35, 2))

        reflectors.append(
            AcousticReflector(
                index=r_idx,
                distance_m=dist_m,
                rel_db=round(rel_db, 2),
                snr_db=round(snr_db, 2),
                azimuth_deg=az_deg,
                tdoa_us=tdoa_us,
                lr_speaker_db=lr_spk_db,
                side=side,
                surface_hint=hint,
                position_xyz=xyz,
                band=band,
            )
        )

    rt60 = estimate_rt60_schroeder(mono[direct_idx:], sample_rate=sample_rate)
    # Approximate furnished room volume via Sabine (V ~ (RT60 / 0.161) * 6 * alpha_bar * V^(2/3))
    # Solving for a cube-ish room with avg absorption alpha=0.28 gives V ~ (RT60 / 0.095)^3 bounded sensibly
    est_vol: float | None = None
    if rt60 is not None:
        v_raw = (rt60 / 0.115) ** 3
        est_vol = round(max(12.0, min(220.0, v_raw)), 1)

    return BandSonarResult(
        band=band,
        f_start_hz=f_start_hz,
        f_end_hz=f_end_hz,
        audible=audible,
        direct_snr_db=direct_snr_db,
        usable=True,
        rt60_s=rt60,
        est_volume_m3=est_vol,
        reflectors=reflectors,
        echogram_dist_m=[round(float(x), 2) for x in bin_dists],
        echogram_db=bin_dbs,
        note=f"Detected {len(reflectors)} acoustic reflector(s) with direct SNR {direct_snr_db:.1f} dB.",
    )


def _play_and_record_stereo(
    playback_stereo: np.ndarray,
    *,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    settle_s: float = 0.35,
    tail_s: float = 0.45,
) -> np.ndarray:
    """Simultaneously play stereo float32 PCM and capture stereo DMIC PCM strictly in memory."""
    if shutil.which("parec") is None or shutil.which("paplay") is None:
        raise RuntimeError("PipeWire/PulseAudio `parec` and `paplay` are required for Linux sonar.")

    play_frames = playback_stereo.shape[0]
    total_s = settle_s + (play_frames / sample_rate) + tail_s
    total_frames = round(total_s * sample_rate)
    total_bytes = total_frames * 2 * 4

    rec_proc = subprocess.Popen(
        [
            "parec",
            "--format=float32le",
            f"--rate={sample_rate}",
            "--channels=2",
            "--latency-msec=15",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    assert rec_proc.stdout is not None

    try:
        # Let DMIC wake from SUSPENDED and clear startup DC pop before playing sweep
        time.sleep(settle_s)
        play_proc = subprocess.Popen(
            [
                "paplay",
                "--raw",
                "--format=float32le",
                f"--rate={sample_rate}",
                "--channels=2",
                "--latency-msec=15",
            ],
            stdin=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        assert play_proc.stdin is not None
        play_proc.stdin.write(playback_stereo.astype(np.float32).tobytes())
        play_proc.stdin.close()

        buf = bytearray()
        while len(buf) < total_bytes:
            chunk = rec_proc.stdout.read(min(65536, total_bytes - len(buf)))
            if not chunk:
                break
            buf.extend(chunk)
        play_proc.wait(timeout=3.0)
    finally:
        rec_proc.terminate()
        try:
            rec_proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            rec_proc.kill()

    usable = (len(buf) // 8) * 8
    arr = np.frombuffer(buf[:usable], dtype=np.float32).reshape(-1, 2)
    # Trim initial settle window where DMIC wakeup DC pop occurs
    trim = min(len(arr) // 3, int(0.28 * sample_rate))
    return arr[trim:].copy()


def measure_ambient_bands(
    *,
    duration_s: float = 0.65,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
) -> dict[str, float]:
    """Capture a brief silent buffer in memory and return only bandpower dBFS (no raw audio)."""
    if shutil.which("parec") is None:
        return {}
    total_frames = round((duration_s + 0.35) * sample_rate)
    total_bytes = total_frames * 2 * 4
    proc = subprocess.Popen(
        ["parec", "--format=float32le", f"--rate={sample_rate}", "--channels=2", "--latency-msec=20"],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    assert proc.stdout is not None
    buf = bytearray()
    try:
        while len(buf) < total_bytes:
            chunk = proc.stdout.read(min(65536, total_bytes - len(buf)))
            if not chunk:
                break
            buf.extend(chunk)
    finally:
        proc.terminate()
        proc.wait(timeout=2.0)

    usable = (len(buf) // 8) * 8
    arr = np.frombuffer(buf[:usable], dtype=np.float32).reshape(-1, 2)
    trim = min(len(arr) // 2, int(0.32 * sample_rate))
    mono = np.mean(arr[trim:], axis=1).astype(np.float64)
    mono -= np.mean(mono)
    if len(mono) < 256:
        return {}
    spec = np.abs(np.fft.rfft(mono * np.hanning(len(mono)))) / len(mono)
    freqs = np.fft.rfftfreq(len(mono), 1.0 / sample_rate)
    out: dict[str, float] = {}
    for label, lo, hi in (
        ("sub_hum_20_200hz", 20, 200),
        ("low_200_1000hz", 200, 1000),
        ("mid_1_4khz", 1000, 4000),
        ("high_4_12khz", 4000, 12000),
        ("ultrasonic_17_22khz", 17000, 22000),
    ):
        m = (freqs >= lo) & (freqs < hi)
        pwr = float(np.sqrt(np.mean(spec[m] ** 2))) if np.any(m) else 1e-9
        out[label] = round(20.0 * math.log10(max(pwr, 1e-9)), 1)
    return out


def _run_band_echolocation(
    *,
    band: str,
    f_start_hz: float,
    f_end_hz: float,
    audible: bool,
    sweep_s: float,
    gap_s: float,
    repeats: int,
    amplitude: float,
    stereo_probe: bool,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
) -> BandSonarResult:
    sweep, inv = generate_exp_sweep(f_start_hz, f_end_hz, sweep_s, sample_rate, amplitude=amplitude)
    gap = np.zeros(round(gap_s * sample_rate), dtype=np.float32)

    # Coherent mono/both-speaker train
    unit_both = np.column_stack([sweep, sweep])
    unit_gap = np.column_stack([gap, gap])
    pieces = []
    for _ in range(repeats):
        pieces.append(unit_both)
        pieces.append(unit_gap)
    train = np.vstack(pieces)

    rec = _play_and_record_stereo(train, sample_rate=sample_rate)
    # Deconvolve entire train, then coherently stack the `repeats` pulses around their peaks
    full_l = deconvolve_rir(rec[:, 0], inv, sample_rate=sample_rate, f_lo=f_start_hz, f_hi=f_end_hz)
    full_r = deconvolve_rir(rec[:, 1], inv, sample_rate=sample_rate, f_lo=f_start_hz, f_hi=f_end_hz)
    full_env = hilbert_envelope(0.5 * (full_l + full_r))

    stride = len(sweep) + len(gap)
    # Find strongest pulse peak, then align all repeats at integer multiples of stride
    anchor = int(np.argmax(full_env))
    pre_pad = int(0.08 * sample_rate)
    post_pad = int(0.16 * sample_rate)
    seg_len = pre_pad + post_pad

    stack_l = np.zeros(seg_len, dtype=np.float64)
    stack_r = np.zeros(seg_len, dtype=np.float64)
    count = 0
    for k in range(-repeats, repeats + 1):
        est_c = anchor + k * stride
        if est_c - pre_pad < 0 or est_c + post_pad >= len(full_l):
            continue
        # Refine peak within +/- 25 samples
        w0 = max(0, est_c - 25)
        w1 = min(len(full_env), est_c + 25)
        pk = w0 + int(np.argmax(full_env[w0:w1]))
        if pk - pre_pad < 0 or pk + post_pad >= len(full_l):
            continue
        if float(full_env[pk]) < 0.35 * float(full_env[anchor]):
            continue
        stack_l += full_l[pk - pre_pad : pk + post_pad]
        stack_r += full_r[pk - pre_pad : pk + post_pad]
        count += 1
    if count > 0:
        stack_l /= count
        stack_r /= count
    else:
        stack_l, stack_r = full_l, full_r

    rir_lspk: np.ndarray | None = None
    rir_rspk: np.ndarray | None = None
    if stereo_probe:
        zeros = np.zeros_like(sweep)
        left_train = np.vstack([np.column_stack([sweep, zeros]), unit_gap, np.column_stack([sweep, zeros]), unit_gap])
        right_train = np.vstack([np.column_stack([zeros, sweep]), unit_gap, np.column_stack([zeros, sweep]), unit_gap])
        rec_l = _play_and_record_stereo(left_train, sample_rate=sample_rate)
        rec_r = _play_and_record_stereo(right_train, sample_rate=sample_rate)
        rir_lspk = deconvolve_rir(0.5 * (rec_l[:, 0] + rec_l[:, 1]), inv, sample_rate=sample_rate, f_lo=f_start_hz, f_hi=f_end_hz)
        rir_rspk = deconvolve_rir(0.5 * (rec_r[:, 0] + rec_r[:, 1]), inv, sample_rate=sample_rate, f_lo=f_start_hz, f_hi=f_end_hz)

    return analyze_rir_pair(
        stack_l,
        stack_r,
        band=band,
        f_start_hz=f_start_hz,
        f_end_hz=f_end_hz,
        audible=audible,
        sample_rate=sample_rate,
        rir_left_spk=rir_lspk,
        rir_right_spk=rir_rspk,
    )


def infer_room_box_from_sonar(
    reflectors: list[AcousticReflector],
    rt60_s: float | None,
    *,
    receiver_z_m: float = 0.85,
) -> tuple[float, float, float]:
    """Infer honest bounding room dimensions (W, D, H in meters) from acoustic echoes + RT60."""
    # Width from lateral X-projections (d * |sin(az)|) of left + right reflectors
    left_x = [abs(r.distance_m * math.sin(math.radians(r.azimuth_deg))) for r in reflectors if r.side == "left" and r.distance_m >= 0.8]
    right_x = [abs(r.distance_m * math.sin(math.radians(r.azimuth_deg))) for r in reflectors if r.side == "right" and r.distance_m >= 0.8]
    center_ds = [r.distance_m for r in reflectors if r.side == "center" and r.distance_m >= 0.9]

    if left_x and right_x:
        width = min(8.0, max(2.4, max(left_x) + max(right_x)))
    elif left_x:
        width = min(7.5, max(2.6, max(left_x) * 2.0))
    elif right_x:
        width = min(7.5, max(2.6, max(right_x) * 2.0))
    else:
        width = 3.8

    # Ceiling height: look for center reflector consistent with 1.4..2.4 m above desk
    ceil_cand = [d for d in center_ds if 1.35 <= d <= 2.35]
    height = round(receiver_z_m + ceil_cand[0], 2) if ceil_cand else 2.65
    height = min(3.6, max(2.2, height))

    # Depth from farthest clear first-order wall reflector (or RT60 volume consistency)
    wall_ds = [r.distance_m for r in reflectors if 1.2 <= r.distance_m <= 6.5]
    depth = max(wall_ds) * 1.15 if wall_ds else 4.0
    if rt60_s is not None:
        est_vol = max(14.0, min(180.0, (rt60_s / 0.115) ** 3))
        rt_depth = est_vol / max(width * height, 4.0)
        depth = 0.55 * depth + 0.45 * rt_depth
    depth = min(10.0, max(2.5, depth))

    return (round(width, 2), round(depth, 2), round(height, 2))


def run_room_sonar(
    *,
    include_ultrasonic: bool = True,
    include_broadband: bool = False,
    broadband_amplitude: float = 0.14,
    ultrasonic_amplitude: float = 0.35,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
) -> RoomSonarReport:
    """Run opt-in acoustic/ultrasonic echolocation strictly in memory (zero saved audio).

    Defaults to strictly inaudible 18.5-21.8 kHz stereo ultrasound so it is completely
    silent to human ears; pass `include_broadband=True` only if audible sweeps are desired.
    """
    ambient = measure_ambient_bands(sample_rate=sample_rate)

    ultra_res: BandSonarResult | None = None
    if include_ultrasonic:
        ultra_res = _run_band_echolocation(
            band="ultrasonic",
            f_start_hz=18500.0,
            f_end_hz=21800.0,
            audible=False,
            sweep_s=0.14,
            gap_s=0.10,
            repeats=10,
            amplitude=ultrasonic_amplitude,
            stereo_probe=True,
            sample_rate=sample_rate,
        )

    bb_res: BandSonarResult | None = None
    if include_broadband:
        bb_res = _run_band_echolocation(
            band="broadband",
            f_start_hz=500.0,
            f_end_hz=14000.0,
            audible=True,
            sweep_s=0.28,
            gap_s=0.18,
            repeats=3,
            amplitude=broadband_amplitude,
            stereo_probe=True,
            sample_rate=sample_rate,
        )

    primary = bb_res if (bb_res and bb_res.usable) else (ultra_res if (ultra_res and ultra_res.usable) else None)
    reflectors = list(primary.reflectors) if primary else []
    rt60 = primary.rt60_s if primary else None
    est_vol = primary.est_volume_m3 if primary else None
    room_xyz = infer_room_box_from_sonar(reflectors, rt60)

    return RoomSonarReport(
        sample_rate_hz=sample_rate,
        ambient_bands_dbfs=ambient,
        ultrasonic=ultra_res,
        broadband=bb_res,
        inferred_room_xyz_m=room_xyz,
        inferred_volume_m3=est_vol,
        rt60_s=rt60,
        reflectors=reflectors,
    )
