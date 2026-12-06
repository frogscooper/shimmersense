"""Phase 4 PyTorch sequence model trainer (1D TCN with modality dropout).

Optional dependency module (`uv sync --extra ml`). Evaluates strictly on the same
leakage-free session-held-out and day-held-out splits as Phase 3 baselines, and
applies random modality-group dropout during training so inference stays resilient
if a device or sensor stream drops out at runtime.
"""

from __future__ import annotations

import statistics
from collections import defaultdict
from dataclasses import asdict, dataclass
from typing import Any

from shimmersense.evaluate import EvalResult, compute_classification_metrics
from shimmersense.features import WindowSample


@dataclass
class SequenceTrainConfig:
    seq_len: int = 8
    hidden_dim: int = 64
    epochs: int = 35
    batch_size: int = 32
    lr: float = 1e-3
    modality_dropout: float = 0.25
    seed: int = 42


def _build_sequences(
    windows: list[WindowSample],
    keys: list[str],
    means: dict[str, float],
    stds: dict[str, float],
    label_to_idx: dict[str, int],
    seq_len: int,
) -> tuple[list[list[list[float]]], list[int]]:
    """Build contiguous per-session sequences (never crossing session boundaries)."""
    by_sess: dict[str, list[WindowSample]] = defaultdict(list)
    for w in windows:
        if w.label is not None and w.label in label_to_idx:
            by_sess[w.session_id].append(w)

    xs: list[list[list[float]]] = []
    ys: list[int] = []
    for sess_wins in by_sess.values():
        sess_wins.sort(key=lambda w: w.window_index)
        vecs = [
            [(w.features.get(k, means[k]) - means[k]) / stds[k] for k in keys]
            for w in sess_wins
        ]
        for idx, w in enumerate(sess_wins):
            start = max(0, idx - seq_len + 1)
            seq = vecs[start : idx + 1]
            # Left-pad with first frame if sequence is shorter than seq_len
            while len(seq) < seq_len:
                seq.insert(0, seq[0])
            xs.append(seq)
            ys.append(label_to_idx[str(w.label)])
    return xs, ys


def _group_feature_indices_by_modality(keys: list[str]) -> list[list[int]]:
    groups: dict[str, list[int]] = defaultdict(list)
    for idx, k in enumerate(keys):
        # Group by `<device>__<modality_prefix>` or `<modality_prefix>`
        if "__" in k:
            dev, rest = k.split("__", 1)
            mod = rest.split("_", 1)[0]
            groups[f"{dev}:{mod}"].append(idx)
        else:
            groups[k.split("_", 1)[0]].append(idx)
    return list(groups.values())


def train_and_evaluate_tcn(
    windows: list[WindowSample],
    *,
    split_mode: str = "day",
    config: SequenceTrainConfig | None = None,
) -> EvalResult | None:
    """Train and evaluate a 1D dilated TCN with modality dropout via grouped CV."""
    try:
        import torch
        from torch import nn
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch is not installed. Run `uv sync --extra ml` to enable Phase 4 GPU/TCN training."
        ) from exc

    cfg = config or SequenceTrainConfig()
    torch.manual_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    labeled = [w for w in windows if w.label is not None]
    if not labeled:
        return None
    groups = sorted({w.session_id if split_mode == "session" else w.day for w in labeled})
    if len(groups) < 2:
        return None

    class MultiModalTCN(nn.Module):
        def __init__(self, in_dim: int, hidden: int, num_classes: int) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv1d(in_dim, hidden, kernel_size=3, padding=1),
                nn.BatchNorm1d(hidden),
                nn.GELU(),
                nn.Dropout(0.2),
                nn.Conv1d(hidden, hidden, kernel_size=3, padding=2, dilation=2),
                nn.BatchNorm1d(hidden),
                nn.GELU(),
                nn.AdaptiveAvgPool1d(1),
            )
            self.head = nn.Linear(hidden, num_classes)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # x: (B, T, F) -> (B, F, T)
            h = self.net(x.transpose(1, 2)).squeeze(-1)
            return self.head(h)

    y_true_all: list[str] = []
    y_pred_all: list[str] = []
    folds = 0

    for held in groups:
        train = [w for w in labeled if (w.session_id if split_mode == "session" else w.day) != held]
        test = [w for w in labeled if (w.session_id if split_mode == "session" else w.day) == held]
        train_labels = sorted({str(w.label) for w in train})
        if len(train_labels) < 2 or not test:
            continue

        keys = sorted({k for w in train for k in w.features})
        if not keys:
            continue
        label_to_idx = {lbl: i for i, lbl in enumerate(train_labels)}
        idx_to_label = {i: lbl for lbl, i in label_to_idx.items()}

        # Fit scaler strictly on training fold
        means: dict[str, float] = {}
        stds: dict[str, float] = {}
        for k in keys:
            vals = [w.features[k] for w in train if k in w.features]
            means[k] = statistics.fmean(vals) if vals else 0.0
            s = statistics.pstdev(vals) if len(vals) > 1 else 0.0
            stds[k] = s if s > 1e-9 else 1.0

        x_tr, y_tr = _build_sequences(train, keys, means, stds, label_to_idx, cfg.seq_len)
        x_te, _ = _build_sequences(test, keys, means, stds, label_to_idx, cfg.seq_len)
        test_ordered = [
            w
            for sid in sorted({w.session_id for w in test})
            for w in sorted(
                (x for x in test if x.session_id == sid and str(x.label) in label_to_idx),
                key=lambda z: z.window_index,
            )
        ]
        if not x_tr or not x_te:
            continue

        x_tr_t = torch.tensor(x_tr, dtype=torch.float32, device=device)
        y_tr_t = torch.tensor(y_tr, dtype=torch.long, device=device)
        x_te_t = torch.tensor(x_te, dtype=torch.float32, device=device)

        mod_groups = _group_feature_indices_by_modality(keys)
        model = MultiModalTCN(len(keys), cfg.hidden_dim, len(train_labels)).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=1e-2)
        loss_fn = nn.CrossEntropyLoss()

        model.train()
        n_train = x_tr_t.shape[0]
        for _ in range(cfg.epochs):
            perm = torch.randperm(n_train, device=device)
            for start in range(0, n_train, cfg.batch_size):
                idx_b = perm[start : start + cfg.batch_size]
                xb = x_tr_t[idx_b].clone()
                yb = y_tr_t[idx_b]
                # Modality dropout (never drop all modalities at once)
                if cfg.modality_dropout > 0 and len(mod_groups) > 1:
                    for g_indices in mod_groups:
                        if torch.rand(1).item() < cfg.modality_dropout:
                            xb[:, :, g_indices] = 0.0
                opt.zero_grad()
                loss = loss_fn(model(xb), yb)
                loss.backward()
                opt.step()

        model.eval()
        with torch.no_grad():
            pred_ids = model(x_te_t).argmax(dim=-1).cpu().tolist()

        y_true_all.extend(str(w.label) for w in test_ordered)
        y_pred_all.extend(idx_to_label[p] for p in pred_ids)
        folds += 1

    if not y_true_all:
        return None

    return compute_classification_metrics(
        y_true_all,
        y_pred_all,
        split_mode=split_mode,
        feature_set="all_combined",
        model=f"tcn_seq{cfg.seq_len}_{device.type}",
        folds_evaluated=folds,
    )


def summarize_config(config: SequenceTrainConfig) -> dict[str, Any]:
    return asdict(config)
