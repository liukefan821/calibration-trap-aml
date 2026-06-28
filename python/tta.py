"""Test-Time Adaptation (TTA) over the test snapshots.

Mechanism (Tent-style, ICLR'21, adapted to graphs):
  1. Put BatchNorm into train mode at test time -> it normalizes each test snapshot with
     THAT snapshot's own feature statistics. This alone corrects covariate shift (the
     feature means/vars jump at t=43), and needs no labels.
  2. Optionally take a few gradient steps minimizing prediction ENTROPY (confident
     predictions), updating ONLY the BN affine params. No labels used.

Online: adaptation carries forward as we roll t35 -> t49, mirroring a real AML system that
keeps recalibrating as new (unlabeled) behaviour arrives.

Note: this freezes all non-BN params (run it as the final/terminal evaluation step).
"""
import torch

from models import binary_focal_loss


def entropy_binary(logits):
    p = torch.sigmoid(logits).clamp(1e-6, 1 - 1e-6)
    return -(p * p.log() + (1 - p) * (1 - p).log())


def tta_predict(model, fusion, snaps, weights, test_ts, gbdt_logit_global,
                steps=1, lr=1e-3, use_entropy=True):
    """Roll through test_ts with online TTA; return (y_true, score, timestep) over labeled nodes."""
    model.eval()  # dropout off
    bn_layers = [m for m in model.modules() if isinstance(m, torch.nn.BatchNorm1d)]
    for m in bn_layers:
        m.train()  # BN uses + updates current-snapshot batch statistics

    # adapt ONLY BN affine parameters
    for p in model.parameters():
        p.requires_grad_(False)
    for p in fusion.parameters():
        p.requires_grad_(False)
    bn_params = [p for m in bn_layers for p in (m.weight, m.bias) if p is not None]
    for p in bn_params:
        p.requires_grad_(True)
    opt = torch.optim.SGD(bn_params, lr=lr) if (use_entropy and steps > 0) else None

    out_y, out_s, out_t = [], [], []
    for t in test_ts:
        s = snaps[t]
        W1, W2 = weights[t - 1]                  # detached weights (caller evolves under no_grad)
        gl = gbdt_logit_global[s["node_idx"]]

        if opt is not None:
            for _ in range(steps):
                opt.zero_grad()
                logit, _ = model.forward_snapshot(s["x"], s["A"], W1, W2)
                fused = fusion(logit, gl)
                loss = entropy_binary(fused).mean()
                loss.backward()
                opt.step()

        with torch.no_grad():
            logit, _ = model.forward_snapshot(s["x"], s["A"], W1, W2)
            fused = fusion(logit, gl)
            score = torch.sigmoid(fused)
            lab = s["labeled"]
            out_y.append(s["y"][lab])
            out_s.append(score[lab])
            out_t.append(torch.full((int(lab.sum()),), t))

    return torch.cat(out_y), torch.cat(out_s), torch.cat(out_t)


def few_shot_predict(model, fusion, snaps, weights, test_ts, gbdt_logit_global,
                     budget=10, steps=10, lr=1e-2, ent_weight=0.0, gamma=2.0, alpha=0.5):
    """Online FEW-SHOT adaptation (the real AML SOP).

    At each step the analyst confirms the top-`budget` highest-risk LABELLED nodes, and we
    fine-tune a lightweight set {BN affine, adapt_head, beta} on those confirmed labels
    (+ optional entropy). The EvolveGCN backbone stays frozen; adaptation carries forward
    across time steps. Eval is transductive over each step's labelled nodes (the few confirmed
    labels are a negligible fraction of the evaluated nodes)."""
    model.eval()
    bn_layers = [m for m in model.modules() if isinstance(m, torch.nn.BatchNorm1d)]
    for m in bn_layers:
        m.train()
    for p in model.parameters():
        p.requires_grad_(False)
    for p in fusion.parameters():
        p.requires_grad_(False)
    adapt = [p for m in bn_layers for p in (m.weight, m.bias)]
    adapt += list(model.adapt_head.parameters())
    adapt.append(fusion.beta)
    for p in adapt:
        p.requires_grad_(True)
    opt = torch.optim.Adam(adapt, lr=lr)

    def score_of(s, W1, W2, gl):
        logit, emb = model.forward_snapshot(s["x"], s["A"], W1, W2)
        return fusion(logit + model.adapt_head(emb).squeeze(-1), gl)

    out_y, out_s, out_t, out_r = [], [], [], []
    for t in test_ts:
        s = snaps[t]
        W1, W2 = weights[t - 1]
        gl = gbdt_logit_global[s["node_idx"]]
        lab = s["labeled"]
        lab_idx = lab.nonzero(as_tuple=True)[0]
        is_rev = torch.zeros(s["x"].size(0), dtype=torch.bool)

        # analyst confirms the top-b highest-risk labelled nodes (current model ranking)
        with torch.no_grad():
            sc = torch.sigmoid(score_of(s, W1, W2, gl))
        b = min(budget, int(lab_idx.numel()))
        if b > 0:
            top = lab_idx[torch.argsort(-sc[lab_idx])[:b]]
            is_rev[top] = True
            y_rev = s["y"][top].float()
            for _ in range(steps):
                opt.zero_grad()
                fused = score_of(s, W1, W2, gl)
                loss = binary_focal_loss(fused[top], y_rev, gamma=gamma, alpha=alpha)
                if ent_weight > 0:
                    loss = loss + ent_weight * entropy_binary(fused).mean()
                loss.backward()
                opt.step()

        with torch.no_grad():
            sc = torch.sigmoid(score_of(s, W1, W2, gl))
            out_y.append(s["y"][lab]); out_s.append(sc[lab])
            out_t.append(torch.full((int(lab.sum()),), t))
            out_r.append(is_rev[lab])
    return torch.cat(out_y), torch.cat(out_s), torch.cat(out_t), torch.cat(out_r)
