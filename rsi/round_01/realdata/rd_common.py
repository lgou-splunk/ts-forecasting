"""Shared data, split, window and statistics utilities for the ETT real-data probe.

Conventions (fixed before any model was fitted):
- Datasets ETTh1, ETTh2 (hourly) and ETTm1, ETTm2 (15-minute), all 7 columns, each column
  treated as a univariate series.
- Chronological splits (Informer/Autoformer ETT convention): hourly 8640/2880/2880 rows,
  15-minute 34560/11520/11520 rows (= 360/120/120 days). Rows after the test split are unused.
- Global z-scoring per column with TRAIN-split mean and population sd (sklearn StandardScaler
  convention).
- Rolling windows, history L=16, horizon M=8, stride 1. A window belongs to the split that
  contains all of its M target rows; its history may reach back into the previous split
  (standard ETT data-loader convention). Window time tau = row index of the first target.
- Standard errors: non-overlapping calendar batch means (6-day batches -> 60/20/20 batches for
  train/val/test), computed on the per-time loss averaged over the 7 columns, so that both the
  overlap of rolling windows, serial dependence within a batch and cross-column dependence are
  absorbed. Batches are calendar-aligned across hourly and 15-minute datasets, so the
  4-dataset average uses the same batches (ETTh1/ETTm1 and ETTh2/ETTm2 cover the same
  transformers and the same days, hence are NOT independent).
"""
import os
import subprocess
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
L, M = 16, 8
DATASETS = ["ETTh1", "ETTh2", "ETTm1", "ETTm2"]
COLUMNS = ["HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT"]
URL = "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/{}.csv"
SHA256 = {
    "ETTh1": "f18de3ad269cef59bb07b5438d79bb3042d3be49bdeecf01c1cd6d29695ee066",
    "ETTh2": "a3dc2c597b9218c7ce1cd55eb77b283fd459a1d09d753063f944967dd6b9218b",
    "ETTm1": "6ce1759b1a18e3328421d5d75fadcb316c449fcd7cec32820c8dafda71986c9e",
    "ETTm2": "db973ca252c6410a30d0469b13d696cf919648d0f3fd588c60f03fdbdbadd1fd",
}
BATCH_DAYS = 6


def steps_per_day(name):
    return 24 if name.startswith("ETTh") else 96


def borders(name):
    """Row borders (train_end, val_end, test_end)."""
    day = steps_per_day(name)
    return 360 * day, 480 * day, 600 * day


def ensure_data():
    import hashlib
    DATA.mkdir(parents=True, exist_ok=True)
    for name in DATASETS:
        path = DATA / f"{name}.csv"
        if not path.exists():
            subprocess.run(["curl", "-sSL", "--fail", "-o", str(path), URL.format(name)], check=True)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != SHA256[name]:
            raise RuntimeError(f"checksum mismatch for {name}: {digest}")


def load_raw(name):
    import pandas as pd
    ensure_data()
    frame = pd.read_csv(DATA / f"{name}.csv")
    assert list(frame.columns[1:]) == COLUMNS, frame.columns
    values = frame.iloc[:, 1:].to_numpy(dtype=float)
    assert np.isfinite(values).all()
    return values, frame["date"].to_numpy()


def load_standardized(name):
    """z-scored values (rows, 7) using train-split mean/sd; returns (z, mean, sd)."""
    values, _ = load_raw(name)
    tr_end, _, _ = borders(name)
    mean = values[:tr_end].mean(axis=0)
    sd = values[:tr_end].std(axis=0)          # population sd, StandardScaler convention
    return (values - mean) / sd, mean, sd


def split_windows(z, name, split):
    """Return dict with X (n_tau, 7, L), Y (n_tau, 7, M), tau (n_tau,), batch (n_tau,).

    split in {"train", "val", "test"}. Targets lie inside the split; history may come from
    the previous split. Stride 1.
    """
    tr_end, va_end, te_end = borders(name)
    start, end = {"train": (0, tr_end), "val": (tr_end, va_end), "test": (va_end, te_end)}[split]
    first_tau = max(start, L)
    taus = np.arange(first_tau, end - M + 1)
    idx = taus[:, None] + np.arange(-L, M)[None, :]           # (n_tau, L+M)
    W = z[idx]                                                # (n_tau, L+M, 7)
    W = np.transpose(W, (0, 2, 1))                            # (n_tau, 7, L+M)
    day = (taus - start) // steps_per_day(name)
    batch = day // BATCH_DAYS
    return dict(X=np.ascontiguousarray(W[:, :, :L]), Y=np.ascontiguousarray(W[:, :, L:]),
                tau=taus, batch=batch, n_batches=int(batch.max()) + 1)


def window_losses(Y, P):
    """Per-(tau, column) horizon-averaged squared and absolute errors."""
    err = Y - P
    return np.mean(err**2, axis=-1), np.mean(np.abs(err), axis=-1)


def batch_mean_se(values_per_tau, batch):
    """Mean over taus and SE from non-overlapping batch means.

    values_per_tau: (n_tau,) or (n_tau, ...) array; statistics over axis 0.
    Returns mean, se, batch means, lag-1 autocorrelation of the batch means.
    """
    v = np.asarray(values_per_tau, dtype=float)
    B = int(batch.max()) + 1
    # NaN-aware (time points where every column is degenerate have no log score)
    bm = np.stack([np.nanmean(v[batch == b], axis=0) for b in range(B)])
    se = bm.std(axis=0, ddof=1) / np.sqrt(B)
    centred = bm - bm.mean(axis=0)
    denom = np.sum(centred**2, axis=0)
    ac1 = np.sum(centred[1:] * centred[:-1], axis=0) / np.where(denom > 0, denom, 1.0)
    return np.nanmean(v, axis=0), se, bm, ac1


def coarse_batches(batch, factor):
    """Merge `factor` consecutive batches (sensitivity analysis for batch length)."""
    return batch // factor
