"""
Path B — build a PyG graph from the Rust-ingested edge list (edges.csv).

Run this AFTER the Rust `onchain-ingest` binary has produced an edge list for your
seed addresses. It builds a homogeneous address-transaction graph with minimal
degree/value node features; extend to a heterogeneous (address <-> tx) graph for the
Elliptic++-style construction.

Edge-list schema produced by the Rust binary:
    from, to, value, timestamp, hash

Run:
    python python/build_graph.py --edges data/eth/edges.csv \
        --labels data/eth/labels.csv --out data/eth/eth_graph.pt

labels.csv (optional) schema:
    address, label        # label: 1 = phishing/illicit, 0 = normal
"""

import argparse
from pathlib import Path

import pandas as pd
import torch
from torch_geometric.data import Data


def main() -> None:
    parser = argparse.ArgumentParser(description="Edge list (CSV) -> PyG graph.")
    parser.add_argument("--edges", default="data/eth/edges.csv")
    parser.add_argument("--labels", default=None,
                        help="optional CSV with columns: address,label")
    parser.add_argument("--out", default="data/eth/eth_graph.pt")
    args = parser.parse_args()

    df = pd.read_csv(args.edges)
    df = df.dropna(subset=["from", "to"])
    df["from"] = df["from"].str.lower()
    df["to"] = df["to"].str.lower()

    # Contiguous address -> node-id index.
    addrs = pd.Index(pd.concat([df["from"], df["to"]]).unique())
    addr2id = {a: i for i, a in enumerate(addrs)}
    num_nodes = len(addrs)

    src = torch.tensor(df["from"].map(addr2id).to_numpy(), dtype=torch.long)
    dst = torch.tensor(df["to"].map(addr2id).to_numpy(), dtype=torch.long)
    edge_index = torch.stack([src, dst], dim=0)

    value = torch.tensor(
        pd.to_numeric(df["value"], errors="coerce").fillna(0).to_numpy(),
        dtype=torch.float,
    )
    ts = torch.tensor(
        pd.to_numeric(df["timestamp"], errors="coerce").fillna(0).to_numpy(),
        dtype=torch.float,
    )
    edge_attr = torch.stack([value, ts], dim=1)

    # Minimal seed features: out-deg, out-value, in-deg, in-value.
    # Replace/extend with engineered behavioural features for your model.
    x = torch.zeros((num_nodes, 4), dtype=torch.float)
    ones = torch.ones(edge_index.size(1))
    x[:, 0].index_add_(0, src, ones)     # out-degree
    x[:, 1].index_add_(0, src, value)    # out-value
    x[:, 2].index_add_(0, dst, ones)     # in-degree
    x[:, 3].index_add_(0, dst, value)    # in-value

    data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr, num_nodes=num_nodes)

    if args.labels:
        lab = pd.read_csv(args.labels)
        lab["address"] = lab["address"].str.lower()
        y = torch.full((num_nodes,), -1, dtype=torch.long)  # -1 = unlabeled
        for a, l in zip(lab["address"], lab["label"]):
            if a in addr2id:
                y[addr2id[a]] = int(l)
        data.y = y
        data.labeled_mask = y >= 0
        print(f"Labeled nodes: {int((y >= 0).sum()):,} "
              f"(illicit={int((y == 1).sum()):,}, normal={int((y == 0).sum()):,})")

    print(data)
    print(f"Nodes: {num_nodes:,} | Edges: {edge_index.size(1):,}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(data, out)
    print(f"[\u2713] Saved PyG graph to {out}")


if __name__ == "__main__":
    main()
