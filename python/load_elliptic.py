"""Path A - load Elliptic into a PyG graph and print stats. No API key, no Rust."""
import argparse
from pathlib import Path

import torch
from torch_geometric.datasets import EllipticBitcoinDataset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/elliptic")
    args = ap.parse_args()

    root = Path(args.root)
    root.mkdir(parents=True, exist_ok=True)

    print(f"[*] Loading Elliptic into {root} (first run downloads the CSVs)...")
    data = EllipticBitcoinDataset(root=str(root))[0]

    print("\n=== PyG graph ===")
    print(data)
    print(f"\nNodes            : {data.num_nodes:,}")
    print(f"Edges (directed) : {data.edge_index.size(1):,}")
    print(f"Node features    : {data.num_node_features}")

    if getattr(data, "y", None) is not None:
        uniq, counts = torch.unique(data.y, return_counts=True)
        print("\n=== Labels (data.y) ===")
        for u, c in zip(uniq.tolist(), counts.tolist()):
            print(f"  class {u}: {c:,}")

    print("\n=== Temporal split masks ===")
    for m in ["train_mask", "val_mask", "test_mask"]:
        mask = getattr(data, m, None)
        if mask is not None:
            print(f"  {m}: {int(mask.sum()):,} labeled nodes")

    if getattr(data, "train_mask", None) is not None:
        ytr = data.y[data.train_mask]
        pos, neg = int((ytr == 1).sum()), int((ytr == 0).sum())
        if pos:
            print(f"\n  train illicit:licit = 1 : {neg/pos:.1f} "
                  f"(illicit={pos:,}, licit={neg:,})")

    out = root / "elliptic_processed.pt"
    torch.save(data, out)
    print(f"\n[OK] saved graph to {out}")


if __name__ == "__main__":
    main()
