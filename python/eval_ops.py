"""Operating-point analysis for detection under severe imbalance + distribution shift.

A fixed 0.5 threshold makes post-shift F1 look like total collapse (~0.01), but the RANKING
(AUC-PR, Recall@k) shows the model still scores many illicit nodes above licit -- the gap is
CALIBRATION, not discrimination. A label-free, per-timestep quantile recalibration (flag the
top-q fraction each step, q = training illicit prior) recovers much of that lost recall.
"""
import numpy as np
from sklearn.metrics import average_precision_score


def _seg_metrics(y, pred):
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    return f1, rec, prec


def recall_at_k(y, score):
    """Budgeted detection: investigate the top-k ranked nodes, k = #illicit (R-precision)."""
    k = int(y.sum())
    if k == 0 or len(score) == 0:
        return float("nan")
    order = np.argsort(-score)[:k]
    return int(y[order].sum()) / k


def per_timestep_quantile(y, score, ts, ts_list, q):
    """Flag the top-q fraction by score WITHIN each timestep (label-free), aggregate over ts_list."""
    pred = np.zeros(len(y), dtype=int)
    for t in ts_list:
        m = ts == t
        if m.sum() == 0:
            continue
        thr = np.quantile(score[m], 1 - q)
        pred[m] = (score[m] >= thr).astype(int)
    sel = np.isin(ts, ts_list)
    return _seg_metrics(y[sel], pred[sel])


def eval_operating_points(tag, y, score, ts, prior, pre_ts, post_ts):
    y, score, ts = np.asarray(y), np.asarray(score), np.asarray(ts)
    print(f"\n====  {tag} : operating points (recalibration q={prior:.3f})  ====")
    for name, tl in [("all", np.unique(ts).tolist()),
                     ("PRE  t35-42", list(pre_ts)),
                     ("POST t43-49", list(post_ts))]:
        sel = np.isin(ts, tl)
        if not sel.any():
            continue
        ys, ss = y[sel], score[sel]
        ap = average_precision_score(ys, ss) if 0 < ys.sum() < len(ys) else float("nan")
        rk = recall_at_k(ys, ss)
        f1q, recq, precq = per_timestep_quantile(y, score, ts, tl, prior)
        print(f"  [{name:>11}] AUC-PR={ap:.3f}  Recall@k={rk:.3f}  ||  "
              f"recalib: F1={f1q:.3f} Recall={recq:.3f} Prec={precq:.3f}")


def post_summary(y, score, ts, prior, post_ts):
    """Compact POST-shift summary for the budget-sweep table: (AUC-PR, Recall@k, recalib-Recall)."""
    y, score, ts = np.asarray(y), np.asarray(score), np.asarray(ts)
    sel = np.isin(ts, list(post_ts))
    ys, ss = y[sel], score[sel]
    ap = average_precision_score(ys, ss) if 0 < ys.sum() < len(ys) else float("nan")
    rk = recall_at_k(ys, ss)
    _, recq, _ = per_timestep_quantile(y, score, ts, list(post_ts), prior)
    return ap, rk, recq
