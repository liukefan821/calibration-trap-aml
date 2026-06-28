"""Model pieces, all native PyG (no torch-geometric-temporal -> no version conflicts).

- binary_focal_loss : down-weights the easy-majority licit nodes (replaces the x7.6 hard
                      weighting that pushed plain GCN/GAT into degenerate high-recall solutions).
- EvolveGCNO        : 2-layer EvolveGCN-O. GCN-layer weights are evolved across time steps by a
                      GRUCell (the weights drift to track distribution shift). A BatchNorm sits
                      between the layers -- that BN is the surface TTA adapts at test time.
- FusionHead        : final_logit = gnn_residual + beta * gbdt_logit. The GBDT (feature-only)
                      supplies the strong base that beats GNNs pre-shift; the GNN learns the
                      residual correction and is the part TTA adapts post-shift.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def binary_focal_loss(logits, targets, gamma=2.0, alpha=0.5):
    """logits,(N,) ; targets,(N,) in {0.,1.}."""
    p = torch.sigmoid(logits)
    ce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    p_t = p * targets + (1 - p) * (1 - targets)
    loss = (1 - p_t).pow(gamma) * ce
    a_t = alpha * targets + (1 - alpha) * (1 - targets)
    return (a_t * loss).mean()


class EvolveWeight(nn.Module):
    """A GCN-layer weight matrix evolved across time steps (EvolveGCN-O)."""

    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.W0 = nn.Parameter(torch.empty(in_dim, out_dim))
        nn.init.xavier_uniform_(self.W0)
        # GRU evolves the columns of W (each of dim in_dim); EvolveGCN-O feeds the
        # previous weight as BOTH input and hidden state.
        self.gru = nn.GRUCell(in_dim, in_dim)

    def step(self, W):
        cols = W.t()                  # (out_dim, in_dim) treated as a batch
        cols = self.gru(cols, cols)
        return cols.t()               # (in_dim, out_dim)


class EvolveGCNO(nn.Module):
    """2-layer EvolveGCN-O with a binary output and a BatchNorm TTA handle."""

    def __init__(self, in_dim, hidden=64, dropout=0.5):
        super().__init__()
        self.l1 = EvolveWeight(in_dim, hidden)
        self.l2 = EvolveWeight(hidden, 1)
        self.bn = nn.BatchNorm1d(hidden)
        self.dropout = dropout
        # test-time few-shot head: a linear correction on the node embedding,
        # zero-initialised so it has NO effect until trained on revealed labels.
        self.adapt_head = nn.Linear(hidden, 1)
        nn.init.zeros_(self.adapt_head.weight)
        nn.init.zeros_(self.adapt_head.bias)

    def evolve(self, T, static=False):
        """Roll weight evolution for steps 1..T. Returns list; index t-1 -> (W1_t, W2_t).

        EvolveGCN-O weight evolution is data-independent, so we precompute the whole
        sequence once and reuse it across snapshots (keeps training/inference clean).
        If static=True the GRU evolution is disabled and the SAME base weights (W0) are used
        at every step -> a plain static GCN (the --static ablation)."""
        W1, W2 = self.l1.W0, self.l2.W0
        if static:
            return [(W1, W2) for _ in range(T)]
        seq = []
        for _ in range(T):
            W1 = self.l1.step(W1)
            W2 = self.l2.step(W2)
            seq.append((W1, W2))
        return seq

    def forward_snapshot(self, x, A, W1, W2):
        h = torch.sparse.mm(A, x @ W1)   # GCN layer 1: A (X W1)
        h = self.bn(h)                   # <-- per-snapshot feature stats; adapted by TTA
        h = F.relu(h)
        emb = h                          # node embedding (input to the few-shot adapt head)
        h = F.dropout(h, p=self.dropout, training=self.training)
        logit = torch.sparse.mm(A, h @ W2).squeeze(-1)   # GCN layer 2 -> (N,)
        return logit, emb


class FusionHead(nn.Module):
    """final = gnn_residual + beta * gbdt_logit(detached). The 'GBDT residual' pathway."""

    def __init__(self, beta_init=1.0):
        super().__init__()
        self.beta = nn.Parameter(torch.tensor(float(beta_init)))

    def forward(self, gnn_logit, gbdt_logit):
        return gnn_logit + self.beta * gbdt_logit
