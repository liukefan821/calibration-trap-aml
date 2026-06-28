"""Temporal snapshots for Elliptic.

Each transaction lives in exactly ONE time step (no node persistence across steps),
and Elliptic edges never cross time steps -- so the graph partitions cleanly into 49
per-step snapshots. This is exactly the structure EvolveGCN-O was designed for: the
GCN *weights* evolve across steps (not node states).

Split (documented Elliptic protocol): train t1-34, test t35-49.
Distribution shift (dark-market shutdown) hits at t=43, so we additionally tag the
test period as PRE-shift (t35-42) vs POST-shift (t43-49).
"""
import argparse

import torch
from torch_geometric.datasets import EllipticBitcoinDataset
from torch_geometric.utils import to_undirected, add_self_loops, degree

from eval_utils import get_node_timesteps

SHIFT_T = 43
TRAIN_TS = list(range(1, 35))             # t1..t34
TEST_TS = list(range(35, 50))             # t35..t49
PRE_SHIFT_TS = list(range(35, SHIFT_T))   # t35..t42
POST_SHIFT_TS = list(range(SHIFT_T, 50))  # t43..t49


def _norm_adj(edge_index, num_nodes):
    """Symmetric-normalized adjacency D^-1/2 (A+I) D^-1/2 as a constant sparse tensor."""
    ud = to_undirected(edge_index, num_nodes=num_nodes)
    edge_index = ud[0] if isinstance(ud, tuple) else ud
    edge_index, _ = add_self_loops(edge_index, num_nodes=num_nodes)
    row, col = edge_index
    deg = degree(row, num_nodes, dtype=torch.float)
    dinv = deg.pow(-0.5)
    dinv[torch.isinf(dinv)] = 0.0
    w = dinv[row] * dinv[col]
    return torch.sparse_coo_tensor(edge_index, w, (num_nodes, num_nodes)).coalesce()


def build_snapshots(root="data/elliptic"):
    """Return (full_data, snapshots).

    snapshots[t] = dict(x, A, y, labeled, node_idx) where:
      x         : (n_t, 165) node features for step t
      A         : sparse normalized adjacency for step t
      y         : (n_t,) labels  0=licit 1=illicit 2=unknown
      labeled   : (n_t,) bool, True where y in {0,1}
      node_idx  : (n_t,) original global node ids (to fetch the GBDT base logit)
    """
    data = EllipticBitcoinDataset(root=root)[0]
    ts = get_node_timesteps(root, data.num_nodes)

    cross = int(((ts[data.edge_index[0]] != ts[data.edge_index[1]]).sum()))
    if cross:
        print(f"[warn] {cross} cross-timestep edges found (expected ~0 for Elliptic).")

    snaps = {}
    for t in range(1, 50):
        idx = (ts == t).nonzero(as_tuple=True)[0]
        if idx.numel() == 0:
            continue
        n = idx.numel()
        remap = torch.full((data.num_nodes,), -1, dtype=torch.long)
        remap[idx] = torch.arange(n)
        em = (ts[data.edge_index[0]] == t) & (ts[data.edge_index[1]] == t)
        ei = remap[data.edge_index[:, em]]
        y = data.y[idx]
        snaps[t] = {
            "x": data.x[idx],
            "A": _norm_adj(ei, n),
            "y": y,
            "labeled": (y == 0) | (y == 1),
            "node_idx": idx,
        }
    return data, snaps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/elliptic")
    args = ap.parse_args()
    data, snaps = build_snapshots(args.root)
    print(f"Built {len(snaps)} snapshots | shift at t={SHIFT_T}\n")
    print(f"{'t':>3} {'tag':>4} {'nodes':>6} {'edges':>7} {'labeled':>8} {'illicit':>8}")
    for t in sorted(snaps):
        s = snaps[t]
        tag = ("TRN" if t in TRAIN_TS else "PRE" if t in PRE_SHIFT_TS
               else "POST" if t in POST_SHIFT_TS else "-")
        print(f"{t:>3} {tag:>4} {s['x'].size(0):>6} {s['A']._nnz():>7} "
              f"{int(s['labeled'].sum()):>8} {int((s['y'] == 1).sum()):>8}")


if __name__ == "__main__":
    main()
