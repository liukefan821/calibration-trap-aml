"""Stage 2 main: EvolveGCN-O + GBDT-residual + focal loss, three regimes:
  NO-TTA      : no adaptation (BN running stats from training)
  TTA         : unsupervised online adaptation (BN batch-stats + entropy minimisation)
  FEWSHOT(b)  : online few-shot adaptation -- analyst confirms top-b alerts/step, the model
                fine-tunes a lightweight head on those labels (the real AML SOP).

Few-shot is reported BOTH transductive (all labelled nodes) and INDUCTIVE (excluding the
confirmed/trained nodes -> proves generalisation, not memorisation). Each regime is split into
PRE-shift (t35-42) vs POST-shift (t43-49), at the fixed 0.5 threshold AND under label-free
per-timestep recalibration.

Run (single budget):
    python python/train_tta_model.py --root data/elliptic --budget 10
Run (budget sweep, trains once):
    python python/train_tta_model.py --root data/elliptic --sweep 5,10,20
"""
import argparse
import copy

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.ensemble import HistGradientBoostingClassifier

from eval_utils import illicit_report, report_by_timestep
from temporal_data import (build_snapshots, TRAIN_TS, TEST_TS,
                           PRE_SHIFT_TS, POST_SHIFT_TS)
from models import EvolveGCNO, FusionHead, binary_focal_loss
from tta import tta_predict, few_shot_predict
from eval_ops import eval_operating_points, post_summary


def to_logit(p, eps=1e-6):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def fit_gbdt(data, snaps):
    tr = torch.zeros(data.num_nodes, dtype=torch.bool)
    for t in TRAIN_TS:
        if t in snaps:
            tr[snaps[t]["node_idx"][snaps[t]["labeled"]]] = True
    X, y = data.x.numpy(), data.y.numpy()
    clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1,
                                         class_weight="balanced", random_state=42)
    clf.fit(X[tr.numpy()], y[tr.numpy()])
    p = clf.predict_proba(X)[:, 1]
    return torch.tensor(to_logit(p), dtype=torch.float)


def predict_plain(model, fusion, snaps, weights, test_ts, gbdt_logit):
    model.eval()
    ys, ss, ts = [], [], []
    with torch.no_grad():
        for t in test_ts:
            s = snaps[t]
            W1, W2 = weights[t - 1]
            logit, _ = model.forward_snapshot(s["x"], s["A"], W1, W2)
            fused = fusion(logit, gbdt_logit[s["node_idx"]])
            sc = torch.sigmoid(fused)
            lab = s["labeled"]
            ys.append(s["y"][lab]); ss.append(sc[lab])
            ts.append(torch.full((int(lab.sum()),), t))
    return torch.cat(ys), torch.cat(ss), torch.cat(ts)


def evaluate(tag, y, score, ts):
    yb, sb, tb = y.numpy(), score.numpy(), ts.numpy()
    pred = (sb >= 0.5).astype(int)
    print(f"\n################  {tag}  ################")
    illicit_report(yb, pred, sb, label=f"{tag}/all")
    pre, post = np.isin(tb, PRE_SHIFT_TS), np.isin(tb, POST_SHIFT_TS)
    if pre.any():
        illicit_report(yb[pre], pred[pre], sb[pre], label=f"{tag}/PRE  t35-42")
    if post.any():
        illicit_report(yb[post], pred[post], sb[post], label=f"{tag}/POST t43-49")
    report_by_timestep(yb, pred, sb, tb, label=tag)


def run_fewshot(model, fusion, snaps, weights, test_ts, gbdt_logit, prior, args, budget):
    """Few-shot for one budget on a fresh copy. Reports transductive + inductive; returns
    the inductive POST summary (AUC-PR, Recall@k, recalib-Recall) for the sweep table."""
    m, f = copy.deepcopy(model), copy.deepcopy(fusion)
    y, sc, ts, rev = few_shot_predict(m, f, snaps, weights, test_ts, gbdt_logit,
                                      budget=budget, steps=args.fs_steps, lr=args.fs_lr,
                                      ent_weight=args.fs_ent, gamma=args.gamma, alpha=args.alpha)
    tag = f"FEWSHOT(b={budget})"
    evaluate(f"{tag} [transductive]", y, sc, ts)
    eval_operating_points(f"{tag} [transductive]", y, sc, ts, prior, PRE_SHIFT_TS, POST_SHIFT_TS)

    keep = ~rev
    evaluate(f"{tag} [inductive]", y[keep], sc[keep], ts[keep])
    eval_operating_points(f"{tag} [inductive]", y[keep], sc[keep], ts[keep],
                          prior, PRE_SHIFT_TS, POST_SHIFT_TS)
    return post_summary(y[keep].numpy(), sc[keep].numpy(), ts[keep].numpy(), prior, POST_SHIFT_TS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/elliptic")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--gamma", type=float, default=2.0)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--tta_steps", type=int, default=1)
    ap.add_argument("--tta_lr", type=float, default=1e-3)
    ap.add_argument("--budget", type=int, default=10)
    ap.add_argument("--sweep", default="", help="comma list of budgets, e.g. 5,10,20")
    ap.add_argument("--fs_steps", type=int, default=10)
    ap.add_argument("--fs_lr", type=float, default=1e-2)
    ap.add_argument("--fs_ent", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=42)
    # --- ablations (each knocks out one component of the full model) ---
    ap.add_argument("--no_focal", action="store_true", help="focal loss -> plain BCE")
    ap.add_argument("--no_gbdt", action="store_true", help="GBDT residual -> GNN-only")
    ap.add_argument("--static", action="store_true", help="EvolveGCN -> static GCN (no weight evolution)")
    ap.add_argument("--ablation", action="store_true",
                    help="report NO-TTA base only (skip TTA + few-shot) for fast ablation runs")
    args = ap.parse_args()
    if args.no_focal or args.no_gbdt or args.static:
        print(f"[*] ABLATION CONFIG  no_focal={args.no_focal}  "
              f"no_gbdt={args.no_gbdt}  static={args.static}")

    torch.manual_seed(args.seed)
    data, snaps = build_snapshots(args.root)
    in_dim = data.x.size(1)

    tr_ill = tr_lab = 0
    for t in TRAIN_TS:
        if t in snaps:
            yy = snaps[t]["y"][snaps[t]["labeled"]]
            tr_ill += int((yy == 1).sum()); tr_lab += int(yy.numel())
    prior = tr_ill / max(tr_lab, 1)
    print(f"[*] training illicit prior q = {prior:.3f}")

    if args.no_gbdt:
        print("[*] ABLATION: no GBDT residual (GNN-only base)")
        gbdt_logit = torch.zeros(data.num_nodes, dtype=torch.float)
    else:
        print("[*] fitting GBDT feature-only base...")
        gbdt_logit = fit_gbdt(data, snaps)

    model = EvolveGCNO(in_dim, hidden=args.hidden)
    fusion = FusionHead(beta_init=1.0)
    opt = torch.optim.Adam(list(model.parameters()) + list(fusion.parameters()),
                           lr=args.lr, weight_decay=5e-4)

    train_ts = [t for t in TRAIN_TS if t in snaps]
    print(f"[*] training EvolveGCN-O + focal(gamma={args.gamma}, alpha={args.alpha}) "
          f"over {len(train_ts)} snapshots (CPU: a few minutes)...")
    for ep in range(1, args.epochs + 1):
        model.train()
        opt.zero_grad()
        weights = model.evolve(max(train_ts), static=args.static)
        loss = torch.zeros(())
        for t in train_ts:
            s = snaps[t]
            lab = s["labeled"]
            if int(lab.sum()) == 0:
                continue
            W1, W2 = weights[t - 1]
            logit, _ = model.forward_snapshot(s["x"], s["A"], W1, W2)
            fused = fusion(logit, gbdt_logit[s["node_idx"]])
            if args.no_focal:
                loss = loss + F.binary_cross_entropy_with_logits(fused[lab], s["y"][lab].float())
            else:
                loss = loss + binary_focal_loss(fused[lab], s["y"][lab].float(),
                                                gamma=args.gamma, alpha=args.alpha)
        loss.backward()
        opt.step()
        if ep % 15 == 0:
            print(f"  epoch {ep:>3}  focal {loss.item():.4f}  beta {fusion.beta.item():.3f}")

    test_ts = [t for t in TEST_TS if t in snaps]
    with torch.no_grad():
        weights = model.evolve(max(test_ts), static=args.static)

    # (1) no adaptation
    y, sc, ts = predict_plain(model, fusion, snaps, weights, test_ts, gbdt_logit)
    evaluate("NO-TTA", y, sc, ts)
    eval_operating_points("NO-TTA", y, sc, ts, prior, PRE_SHIFT_TS, POST_SHIFT_TS)

    if args.ablation:
        return  # fast ablation: NO-TTA base model only (skip TTA + few-shot)

    # (2) unsupervised online TTA
    m2, f2 = copy.deepcopy(model), copy.deepcopy(fusion)
    y2, sc2, ts2 = tta_predict(m2, f2, snaps, weights, test_ts, gbdt_logit,
                               steps=args.tta_steps, lr=args.tta_lr, use_entropy=True)
    evaluate("TTA", y2, sc2, ts2)
    eval_operating_points("TTA", y2, sc2, ts2, prior, PRE_SHIFT_TS, POST_SHIFT_TS)

    # (3) few-shot (single budget or sweep)
    budgets = [int(b) for b in args.sweep.split(",")] if args.sweep else [args.budget]
    summary = [(b,) + run_fewshot(model, fusion, snaps, weights, test_ts, gbdt_logit,
                                  prior, args, b) for b in budgets]

    print("\n========  FEW-SHOT BUDGET SWEEP  (inductive, POST t43-49)  ========")
    print(f"{'budget':>7} {'AUC-PR':>9} {'Recall@k':>10} {'recalib-Recall':>16}")
    for b, ap_, rk_, recq_ in summary:
        print(f"{b:>7} {ap_:>9.3f} {rk_:>10.3f} {recq_:>16.3f}")


if __name__ == "__main__":
    main()
