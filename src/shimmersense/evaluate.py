"""Leakage-free session-held-out & day-held-out evaluation harness (Phase 3).

Enforces Shimmersense's scientific evaluation rules:
- Never shuffles windows from the same session across train and test.
- Reports both Leave-One-Session-Out (LOSO) and Leave-One-Day-Out (LODO) metrics.
- Computes per-class precision, recall, F1, macro-F1, confusion matrices, and a
  majority-class floor.
- Runs automatic per-chip modality ablations (`wifi_only`, `ble_only`, `thermal_only`,
  `all_combined`) on the exact same folds so marginal information gain is transparent.
"""

from __future__ import annotations

import math
import statistics
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from shimmersense.features import WindowSample, extract_session_windows

MODALITY_FEATURE_PREFIXES: dict[str, tuple[str, ...]] = {
    "wifi_only": ("wifi_",),
    "ble_only": ("ble_",),
    "thermal_only": ("thermal_",),
    "barometer_only": ("baro_",),
    "magnetometer_only": ("mag_",),
    "imu_only": ("imu_",),
    "light_only": ("light_",),
    "gnss_only": ("gnss_",),
    "cellular_only": ("cell_",),
    "rf_only": ("wifi_", "ble_", "gnss_", "cell_"),
    "physical_only": ("baro_", "mag_", "imu_", "light_", "thermal_"),
    "wifi_plus_ble": ("wifi_", "ble_"),
    "all_combined": (
        "wifi_",
        "ble_",
        "thermal_",
        "baro_",
        "mag_",
        "imu_",
        "light_",
        "gnss_",
        "cell_",
    ),
}


@dataclass
class ClassMetrics:
    label: str
    support: int
    precision: float
    recall: float
    f1: float


@dataclass
class EvalResult:
    split_mode: str
    feature_set: str
    model: str
    folds_evaluated: int
    total_windows: int
    accuracy: float
    macro_f1: float
    majority_baseline_acc: float
    beats_majority: bool
    per_class: list[ClassMetrics] = field(default_factory=list)
    confusion_matrix: dict[str, dict[str, int]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _select_feature_keys(
    windows: list[WindowSample],
    prefixes: tuple[str, ...],
) -> list[str]:
    counts: Counter[str] = Counter()
    for w in windows:
        for k in w.features:
            if k.startswith(prefixes):
                counts[k] += 1
    # Keep features present in at least 50% of training windows
    min_present = max(1, len(windows) // 2)
    return sorted(k for k, c in counts.items() if c >= min_present)


def _fit_scaler(
    train: list[WindowSample],
    keys: list[str],
) -> tuple[dict[str, float], dict[str, float]]:
    means: dict[str, float] = {}
    stds: dict[str, float] = {}
    for k in keys:
        vals = [w.features[k] for w in train if k in w.features]
        if not vals:
            means[k] = 0.0
            stds[k] = 1.0
        else:
            means[k] = statistics.fmean(vals)
            s = statistics.pstdev(vals) if len(vals) > 1 else 0.0
            stds[k] = s if s > 1e-9 else 1.0
    return means, stds


def _vectorize(
    w: WindowSample,
    keys: list[str],
    means: dict[str, float],
    stds: dict[str, float],
) -> list[float]:
    return [(w.features.get(k, means[k]) - means[k]) / stds[k] for k in keys]


def _l2_dist(a: list[float], b: list[float]) -> float:
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b, strict=True)))


def _predict_nearest_centroid(
    train: list[WindowSample],
    test: list[WindowSample],
    keys: list[str],
) -> list[str]:
    means, stds = _fit_scaler(train, keys)
    by_label: dict[str, list[list[float]]] = defaultdict(list)
    for w in train:
        if w.label is not None:
            by_label[w.label].append(_vectorize(w, keys, means, stds))

    centroids: dict[str, list[float]] = {}
    for lbl, vecs in by_label.items():
        dim = len(keys)
        centroids[lbl] = [statistics.fmean(v[i] for v in vecs) for i in range(dim)]

    preds: list[str] = []
    for w in test:
        vec = _vectorize(w, keys, means, stds)
        best_lbl = min(centroids, key=lambda lbl: _l2_dist(vec, centroids[lbl]))
        preds.append(best_lbl)
    return preds


def _predict_knn(
    train: list[WindowSample],
    test: list[WindowSample],
    keys: list[str],
    *,
    k: int = 5,
) -> list[str]:
    means, stds = _fit_scaler(train, keys)
    train_vecs = [
        (_vectorize(w, keys, means, stds), w.label)
        for w in train
        if w.label is not None
    ]
    preds: list[str] = []
    eff_k = min(k, len(train_vecs))
    for w in test:
        vec = _vectorize(w, keys, means, stds)
        scored = sorted((_l2_dist(vec, tv), lbl) for tv, lbl in train_vecs)
        votes: Counter[str] = Counter()
        for dist, lbl in scored[:eff_k]:
            assert lbl is not None
            votes[lbl] += 1.0 / (dist + 1e-6)
        preds.append(votes.most_common(1)[0][0])
    return preds


def compute_classification_metrics(
    y_true: list[str],
    y_pred: list[str],
    *,
    split_mode: str,
    feature_set: str,
    model: str,
    folds_evaluated: int,
) -> EvalResult:
    labels = sorted(set(y_true) | set(y_pred))
    cm: dict[str, dict[str, int]] = {t: {p: 0 for p in labels} for t in labels}
    for t, p in zip(y_true, y_pred, strict=True):
        cm[t][p] += 1

    total = len(y_true)
    correct = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t == p)
    acc = round(correct / total, 4) if total > 0 else 0.0

    true_counts = Counter(y_true)
    maj_acc = round(max(true_counts.values()) / total, 4) if total > 0 else 0.0

    per_class: list[ClassMetrics] = []
    f1s: list[float] = []
    for lbl in labels:
        tp = cm[lbl][lbl]
        fp = sum(cm[other][lbl] for other in labels if other != lbl)
        fn = sum(cm[lbl][other] for other in labels if other != lbl)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class.append(
            ClassMetrics(
                label=lbl,
                support=true_counts[lbl],
                precision=round(prec, 4),
                recall=round(rec, 4),
                f1=round(f1, 4),
            )
        )
        if true_counts[lbl] > 0:
            f1s.append(f1)

    macro_f1 = round(statistics.fmean(f1s), 4) if f1s else 0.0
    return EvalResult(
        split_mode=split_mode,
        feature_set=feature_set,
        model=model,
        folds_evaluated=folds_evaluated,
        total_windows=total,
        accuracy=acc,
        macro_f1=macro_f1,
        majority_baseline_acc=maj_acc,
        beats_majority=acc > maj_acc,
        per_class=per_class,
        confusion_matrix=cm,
    )


def evaluate_grouped_cv(
    windows: list[WindowSample],
    *,
    split_mode: str = "session",
    feature_set: str = "all_combined",
    model: str = "nearest_centroid",
) -> EvalResult | None:
    """Run leakage-free grouped CV (`session` or `day`) over labeled WindowSamples."""
    labeled = [w for w in windows if w.label is not None]
    if not labeled:
        return None

    if split_mode == "session":
        groups = sorted({w.session_id for w in labeled})
        group_fn = lambda w: w.session_id
    elif split_mode == "day":
        groups = sorted({w.day for w in labeled})
        group_fn = lambda w: w.day
    else:
        raise ValueError(f"split_mode must be 'session' or 'day', got {split_mode!r}")

    if len(groups) < 2:
        return None

    prefixes = MODALITY_FEATURE_PREFIXES[feature_set]
    y_true: list[str] = []
    y_pred: list[str] = []
    folds = 0

    for held_out in groups:
        train = [w for w in labeled if group_fn(w) != held_out]
        test = [w for w in labeled if group_fn(w) == held_out]
        if not train or not test:
            continue
        train_labels = {w.label for w in train}
        if len(train_labels) < 2:
            continue
        keys = _select_feature_keys(train, prefixes)
        if not keys:
            continue

        if model == "nearest_centroid":
            preds = _predict_nearest_centroid(train, test, keys)
        elif model == "knn":
            preds = _predict_knn(train, test, keys)
        else:
            raise ValueError(f"Unknown baseline model: {model!r}")

        y_true.extend(str(w.label) for w in test)
        y_pred.extend(preds)
        folds += 1

    if not y_true:
        return None

    return compute_classification_metrics(
        y_true,
        y_pred,
        split_mode=split_mode,
        feature_set=feature_set,
        model=model,
        folds_evaluated=folds,
    )


def run_ablation_suite(
    sessions_root: Path,
    *,
    window_s: float = 5.0,
    step_s: float = 2.5,
    model: str = "nearest_centroid",
) -> dict[str, Any]:
    """Load all sessions under sessions_root and run session + day ablation scorecards."""
    session_dirs = sorted(
        p.parent for p in sessions_root.glob("*/manifest.json")
    )
    all_windows: list[WindowSample] = []
    for sdir in session_dirs:
        all_windows.extend(extract_session_windows(sdir, window_s=window_s, step_s=step_s))

    labeled = [w for w in all_windows if w.label is not None]
    days = sorted({w.day for w in labeled})
    sessions = sorted({w.session_id for w in labeled})
    label_counts = dict(Counter(str(w.label) for w in labeled))

    results: list[dict[str, Any]] = []
    for split_mode in ("session", "day"):
        for feat_set in MODALITY_FEATURE_PREFIXES:
            res = evaluate_grouped_cv(
                labeled,
                split_mode=split_mode,
                feature_set=feat_set,
                model=model,
            )
            if res is not None:
                results.append(res.to_dict())

    return {
        "sessions_root": str(sessions_root),
        "session_count": len(sessions),
        "day_count": len(days),
        "days": days,
        "labeled_window_count": len(labeled),
        "label_counts": label_counts,
        "window_s": window_s,
        "step_s": step_s,
        "model": model,
        "results": results,
    }


def render_ablation_markdown(report: dict[str, Any]) -> str:
    lines = [
        "## Per-Chip Information Audit & Ablation Scorecard",
        "",
        f"- **Sessions**: {report['session_count']} | **Days**: {report['day_count']} ({', '.join(report['days']) or 'none'})",
        f"- **Labeled windows**: {report['labeled_window_count']} ({report['window_s']}s window, {report['step_s']}s step) | **Labels**: {report['label_counts']}",
        f"- **Baseline model**: `{report['model']}`",
        "",
    ]
    if not report["results"]:
        lines.append(
            "_Not enough multi-session / multi-day labeled windows yet. "
            "Collect >=2 sessions across >=2 days with >=2 classes (see docs/COLLECTION_PROTOCOL.md)._"
        )
        return "\n".join(lines) + "\n"

    lines.extend(
        [
            "| Split | Feature Set | Folds | Windows | Accuracy | Macro F1 | Majority Acc | Beats Majority |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for r in report["results"]:
        lines.append(
            f"| `{r['split_mode']}` | `{r['feature_set']}` | {r['folds_evaluated']} | "
            f"{r['total_windows']} | {r['accuracy']:.3f} | {r['macro_f1']:.3f} | "
            f"{r['majority_baseline_acc']:.3f} | {'yes' if r['beats_majority'] else 'no'} |"
        )
    return "\n".join(lines) + "\n"
