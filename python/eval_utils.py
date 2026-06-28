"""Shared evaluation: illicit-class metrics + per-timestep breakdown. No overall accuracy."""
import glob
import os

import numpy as np
import torch
import pandas as pd
from sklearn.metrics import (
    f1_score, recall_score, precision_score, average_precision_score,
)


def _np(a):
    return a.detach().cpu().numpy() if isinstance(a, torch.Tensor) else np.asarray(a)


def illicit_report(y_true, y_pred, y_score, label="model"):
    """y_*: 1D, binary with illicit = class 1. y_score = P(illicit)."""
    yt, yp, ys = _np(y_true), _np(y_pred), _np(y_score)
    m = {
        "f1": f1_score(yt, yp, pos_label=1, zero_division=0),
        "recall": recall_score(yt, yp, pos_label=1, zero_division=0),
        "precision": precision_score(yt, yp, pos_label=1, zero_division=0),
        "auc_pr": average_precision_score(yt, ys),
    }
    print(f"[{label:>11}]  illicit-F1={m['f1']:.4f}  Recall={m['recall']:.4f}  "
          f"Precision={m['precision']:.4f}  AUC-PR={m['auc_pr']:.4f}")
    return m


def report_by_timestep(y_true, y_pred, y_score, timesteps, label="model"):
    """Per-timestep illicit metrics - exposes the late-step performance collapse."""
    yt, yp, ys, ts = _np(y_true), _np(y_pred), _np(y_score), _np(timesteps)
    print(f"\n[{label}] per-timestep (illicit class):")
    print(f"{'t':>3} {'n':>6} {'illicit':>7} {'F1':>7} {'Recall':>7} {'AUC-PR':>7}")
    for t in sorted(np.unique(ts)):
        idx = ts == t
        if idx.sum() == 0:
            continue
        a, p, s = yt[idx], yp[idx], ys[idx]
        n_ill = int((a == 1).sum())
        f1 = f1_score(a, p, pos_label=1, zero_division=0)
        rec = recall_score(a, p, pos_label=1, zero_division=0)
        ap = average_precision_score(a, s) if 0 < n_ill < len(a) else float("nan")
        print(f"{int(t):>3} {len(a):>6} {n_ill:>7} {f1:>7.3f} {rec:>7.3f} {ap:>7.3f}")


def get_node_timesteps(root, num_nodes):
    """Per-node time step (1..49), aligned to PyG node ordering.

    PyG builds node index i from row i of elliptic_txs_features.csv (no header),
    where col 0 = txId and col 1 = time step. The assert guards against a PyG
    version that reorders nodes - if it trips, switch to EllipticBitcoinTemporalDataset.
    """
    hits = glob.glob(os.path.join(root, "**", "elliptic_txs_features.csv"), recursive=True)
    if not hits:
        raise FileNotFoundError("elliptic_txs_features.csv not found - run load_elliptic.py first.")
    df = pd.read_csv(hits[0], header=None)
    ts = torch.tensor(df.iloc[:, 1].to_numpy(), dtype=torch.long)
    assert len(ts) == num_nodes, (
        f"timestep rows ({len(ts)}) != PyG nodes ({num_nodes}); node-ordering "
        "assumption changed in your PyG version - use EllipticBitcoinTemporalDataset."
    )
    return ts
