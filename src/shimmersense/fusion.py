"""Multi-device time alignment, sensor-dropout-aware fusion, and ablation engine (Phase 4).

Aligns concurrent sessions from heterogeneous devices (e.g., Linux laptop +
Windows desktop + Android phone) onto a shared wall-clock window grid using
optional LAN `sync_ping` markers to cancel clock offset, then runs single-device,
leave-one-device-out, and fused ablations on strict session/day-held-out splits.
"""

from __future__ import annotations

import statistics
from pathlib import Path
from typing import Any

from shimmersense.evaluate import (
    MODALITY_FEATURE_PREFIXES,
    EvalResult,
    compute_classification_metrics,
)
from shimmersense.features import WindowSample, extract_session_windows
from shimmersense.schema import SessionManifest, iter_jsonl


def estimate_sync_clock_offset_ns(
    ref_markers: list[dict[str, Any]],
    other_markers: list[dict[str, Any]],
) -> int:
    """Estimate `other_wall_ns - ref_wall_ns` from shared `sync_ping` nonces."""
    ref_by_nonce: dict[str, int] = {}
    for m in ref_markers:
        d = m.get("data", {})
        if d.get("event") == "sync_ping" and isinstance(d.get("nonce"), str):
            ref_by_nonce[d["nonce"]] = int(m["ts_wall_ns"])

    offsets: list[int] = []
    for m in other_markers:
        d = m.get("data", {})
        nonce = d.get("nonce")
        if d.get("event") == "sync_ping" and isinstance(nonce, str) and nonce in ref_by_nonce:
            offsets.append(int(m["ts_wall_ns"]) - ref_by_nonce[nonce])

    if not offsets:
        return 0
    return round(statistics.median(offsets))


def _load_markers(session_dir: Path) -> list[dict[str, Any]]:
    path = session_dir / "streams" / "marker.jsonl"
    if not path.exists():
        return []
    return list(iter_jsonl(path))


def _session_mono_to_wall_offset_ns(session_dir: Path) -> int | None:
    manifest = SessionManifest.load(session_dir / "manifest.json")
    for sinfo in manifest.streams.values():
        if sinfo.first_ts_wall_ns is not None and sinfo.first_ts_mono_ns is not None:
            return int(sinfo.first_ts_wall_ns - sinfo.first_ts_mono_ns)
    return None


def align_multi_device_sessions(
    session_dirs: list[Path],
    *,
    group_session_id: str,
    window_s: float = 5.0,
    step_s: float = 2.5,
) -> list[WindowSample]:
    """Align concurrent sessions from multiple devices into unified multi-device windows.

    Missing devices in any window are represented explicitly via `<dev>__present = 0.0`
    so downstream models support graceful sensor dropout (e.g. phone leaving the room).
    """
    if not session_dirs:
        return []

    per_device_windows: dict[str, list[tuple[int, WindowSample]]] = {}
    ref_markers = _load_markers(session_dirs[0])
    day_str = SessionManifest.load(session_dirs[0] / "manifest.json").day

    for idx, sdir in enumerate(session_dirs):
        manifest = SessionManifest.load(sdir / "manifest.json")
        dev_id = manifest.device.device_id
        mono_to_wall = _session_mono_to_wall_offset_ns(sdir)
        if mono_to_wall is None:
            continue
        sync_offset = (
            0 if idx == 0 else estimate_sync_clock_offset_ns(ref_markers, _load_markers(sdir))
        )
        wins = extract_session_windows(sdir, window_s=window_s, step_s=step_s)
        aligned: list[tuple[int, WindowSample]] = []
        for w in wins:
            center_mono = (w.start_mono_ns + w.end_mono_ns) // 2
            center_wall = center_mono + mono_to_wall - sync_offset
            aligned.append((center_wall, w))
        if aligned:
            per_device_windows[dev_id] = aligned

    if not per_device_windows:
        return []

    all_centers = [t for lst in per_device_windows.values() for t, _ in lst]
    t_min = min(all_centers)
    t_max = max(all_centers)
    step_ns = int(step_s * 1e9)
    half_win_ns = int((window_s * 0.5) * 1e9)
    max_match_ns = int(max(step_s * 0.75, 1.0) * 1e9)

    devices = sorted(per_device_windows.keys())
    fused: list[WindowSample] = []
    cur = t_min
    w_idx = 0
    while cur <= t_max:
        feats: dict[str, float] = {}
        labels_seen: list[str] = []
        disturbed: list[dict[str, Any]] = []

        for dev_id in devices:
            dev_list = per_device_windows[dev_id]
            best = min(dev_list, key=lambda pair: abs(pair[0] - cur))
            if abs(best[0] - cur) <= max_match_ns:
                w = best[1]
                feats[f"{dev_id}__present"] = 1.0
                for fk, fv in w.features.items():
                    feats[f"{dev_id}__{fk}"] = fv
                if w.label is not None:
                    labels_seen.append(w.label)
                for a in w.disturbed_anchors:
                    disturbed.append({"device_id": dev_id, **a})
            else:
                feats[f"{dev_id}__present"] = 0.0

        # Only assign a label if present devices agree (no conflicting labels)
        unique_labels = set(labels_seen)
        resolved_label = next(iter(unique_labels)) if len(unique_labels) == 1 else None

        fused.append(
            WindowSample(
                session_id=group_session_id,
                day=day_str,
                device_id="+".join(devices),
                window_index=w_idx,
                start_mono_ns=cur - half_win_ns,
                end_mono_ns=cur + half_win_ns,
                label=resolved_label,
                features=feats,
                disturbed_anchors=disturbed,
            )
        )
        cur += step_ns
        w_idx += 1

    return fused


def _eval_subset(
    windows: list[WindowSample],
    *,
    split_mode: str,
    subset_name: str,
    key_predicate: Any,
) -> EvalResult | None:
    """Evaluate standardized nearest-centroid on a filtered feature subset with grouped CV."""
    from shimmersense.evaluate import _predict_nearest_centroid

    labeled = [w for w in windows if w.label is not None]
    if not labeled:
        return None
    groups = sorted({w.session_id if split_mode == "session" else w.day for w in labeled})
    if len(groups) < 2:
        return None

    y_true: list[str] = []
    y_pred: list[str] = []
    folds = 0
    for held in groups:
        train = [w for w in labeled if (w.session_id if split_mode == "session" else w.day) != held]
        test = [w for w in labeled if (w.session_id if split_mode == "session" else w.day) == held]
        if not train or not test or len({w.label for w in train}) < 2:
            continue
        keys = sorted(
            {k for w in train for k in w.features if key_predicate(k) and not k.endswith("__present")}
        )
        if not keys:
            continue
        preds = _predict_nearest_centroid(train, test, keys)
        y_true.extend(str(w.label) for w in test)
        y_pred.extend(preds)
        folds += 1

    if not y_true:
        return None
    return compute_classification_metrics(
        y_true,
        y_pred,
        split_mode=split_mode,
        feature_set=subset_name,
        model="nearest_centroid",
        folds_evaluated=folds,
    )


def run_multi_device_ablation(
    fused_windows: list[WindowSample],
    *,
    split_mode: str = "day",
) -> list[EvalResult]:
    """Compare single-device, leave-one-device-out, and all-devices fused performance."""
    devices = sorted(
        {
            k.split("__", 1)[0]
            for w in fused_windows
            for k in w.features
            if "__" in k
        }
    )
    results: list[EvalResult] = []

    res_all = _eval_subset(
        fused_windows,
        split_mode=split_mode,
        subset_name="all_devices_fused",
        key_predicate=lambda _k: True,
    )
    if res_all is not None:
        results.append(res_all)

    for dev in devices:
        r_only = _eval_subset(
            fused_windows,
            split_mode=split_mode,
            subset_name=f"device_only:{dev}",
            key_predicate=lambda k, d=dev: k.startswith(f"{d}__"),
        )
        if r_only is not None:
            results.append(r_only)

        if len(devices) >= 2:
            r_lodo = _eval_subset(
                fused_windows,
                split_mode=split_mode,
                subset_name=f"without_device:{dev}",
                key_predicate=lambda k, d=dev: not k.startswith(f"{d}__"),
            )
            if r_lodo is not None:
                results.append(r_lodo)

    # Leave-one-modality-out across all devices
    for mod_name, prefixes in MODALITY_FEATURE_PREFIXES.items():
        if not mod_name.endswith("_only"):
            continue
        mod_short = mod_name[: -len("_only")]
        r_lomo = _eval_subset(
            fused_windows,
            split_mode=split_mode,
            subset_name=f"without_modality:{mod_short}",
            key_predicate=lambda k, pfx=prefixes: not (
                (k.split("__", 1)[1] if "__" in k else k).startswith(pfx)
            ),
        )
        if r_lomo is not None:
            results.append(r_lomo)

    return results
