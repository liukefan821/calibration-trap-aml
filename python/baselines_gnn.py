"""Graph baselines on Elliptic: GCN / GraphSAGE / GAT (+ EvolveGCN interface)."""
import argparse

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, SAGEConv, GATConv
from torch_geometric.datasets import EllipticBitcoinDataset

from eval_utils import illicit_report, report_by_timestep, get_node_timesteps


class GCN(nn.Module):
    def __init__(self, in_dim, hidden=128, num_classes=2, dropout=0.5):
        super().__init__()
        self.c1, self.c2, self.p = GCNConv(in_dim, hidden), GCNConv(hidden, num_classes), dropout

    def forward(self, x, ei):
        x = F.dropout(F.relu(self.c1(x, ei)), p=self.p, training=self.training)
        return self.c2(x, ei)


class SAGE(nn.Module):
    def __init__(self, in_dim, hidden=128, num_classes=2, dropout=0.5):
        super().__init__()
        self.c1, self.c2, self.p = SAGEConv(in_dim, hidden), SAGEConv(hidden, num_classes), dropout

    def forward(self, x, ei):
        x = F.dropout(F.relu(self.c1(x, ei)), p=self.p, training=self.training)
        return self.c2(x, ei)


class GAT(nn.Module):
    def __init__(self, in_dim, hidden=32, num_classes=2, heads=4, dropout=0.5):
        super().__init__()
        self.c1 = GATConv(in_dim, hidden, heads=heads, dropout=dropout)
        self.c2 = GATConv(hidden * heads, num_classes, heads=1, concat=False, dropout=dropout)
        self.p = dropout

    def forward(self, x, ei):
        x = F.dropout(F.elu(self.c1(x, ei)), p=self.p, training=self.training)
        return self.c2(x, ei)


def train_eval(model, data, ts_test, name, epochs=200, lr=0.01, wd=5e-4, device="cpu"):
    model, data = model.to(device), data.to(device)
    ytr = data.y[data.train_mask]
    pos, neg = (ytr == 1).sum().item(), (ytr == 0).sum().item()
    w = torch.tensor([1.0, neg / max(pos, 1)], device=device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)

    for ep in range(1, epochs + 1):
        model.train(); opt.zero_grad()
        out = model(data.x, data.edge_index)
        loss = F.cross_entropy(out[data.train_mask], data.y[data.train_mask], weight=w)
        loss.backward(); opt.step()
        if ep % 40 == 0:
            print(f"  [{name}] epoch {ep:>3}  loss {loss.item():.4f}")

    model.eval()
    with torch.no_grad():
        prob1 = F.softmax(model(data.x, data.edge_index), dim=1)[:, 1]
    te = data.test_mask
    yte, s1 = data.y[te], prob1[te]
    pred = (s1 >= 0.5).long()
    illicit_report(yte, pred, s1, label=name)
    report_by_timestep(yte, pred, s1, ts_test, label=name)
    print()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/elliptic")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    data = EllipticBitcoinDataset(root=args.root)[0]
    ts_test = get_node_timesteps(args.root, data.num_nodes)[data.test_mask]
    in_dim = data.num_node_features

    for name, m in {
        "GCN": GCN(in_dim), "GraphSAGE": SAGE(in_dim), "GAT": GAT(in_dim),
    }.items():
        train_eval(m, data, ts_test, name, epochs=args.epochs, device=args.device)


if __name__ == "__main__":
    main()


# --- EvolveGCN (temporal baseline) - interface, slot in for your temporal study ---
#   pip install torch-geometric-temporal
#   from torch_geometric_temporal.nn.recurrent import EvolveGCNO
# Feed per-snapshot graphs from EllipticBitcoinTemporalDataset(root, t) for t in 1..49,
# train on t<=34, test on t>34, reuse eval_utils for the per-timestep table.
class EvolveGCNBaseline(nn.Module):
    """TODO: wrap EvolveGCNO over per-timestep snapshots."""
    pass
