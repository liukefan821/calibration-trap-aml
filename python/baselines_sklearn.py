"""Feature-only baselines (no graph): LogisticRegression + RandomForest."""
import argparse

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from torch_geometric.datasets import EllipticBitcoinDataset

from eval_utils import illicit_report, report_by_timestep, get_node_timesteps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/elliptic")
    args = ap.parse_args()

    data = EllipticBitcoinDataset(root=args.root)[0]
    X = data.x.numpy()
    y = data.y.numpy()
    tr, te = data.train_mask.numpy(), data.test_mask.numpy()
    ts_test = get_node_timesteps(args.root, data.num_nodes).numpy()[te]

    Xtr, ytr, Xte, yte = X[tr], y[tr], X[te], y[te]
    print(f"train={tr.sum():,}  test={te.sum():,}  "
          f"train illicit:licit = 1:{(ytr == 0).sum() / max((ytr == 1).sum(), 1):.1f}\n")

    models = {
        "LogReg": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "RandomForest": RandomForestClassifier(
            n_estimators=100, class_weight="balanced_subsample", n_jobs=-1, random_state=42),
    }
    for name, clf in models.items():
        clf.fit(Xtr, ytr)
        score1 = clf.predict_proba(Xte)[:, 1]
        pred = (score1 >= 0.5).astype(int)
        illicit_report(yte, pred, score1, label=name)
        report_by_timestep(yte, pred, score1, ts_test, label=name)
        print()


if __name__ == "__main__":
    main()
