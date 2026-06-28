# The Calibration Trap: Diagnosing Regime-Shift Collapse in GNN Detectors for Illicit Transaction Detection

Code and paper for a study of how GNN-based Bitcoin anti-money-laundering (AML) detectors behave
under temporal distribution shift on the Elliptic dataset.

**Key finding.** Aggregate accuracy on Elliptic hides a catastrophic, architecture-independent
collapse after a documented dark-market shutdown (t=43): illicit-class F1 drops ~0.89 → ~0.01.
The collapse is primarily a *calibration* failure — ranking (AUC-PR) is largely preserved.
Label-free per-timestep recalibration reliably recovers post-shift recall to ~0.32;
investigation-guided few-shot adaptation adds a high-variance, budget-dependent gain.

## Structure
- `paper/` — LaTeX source (`main.tex`, `refs.bib`), figure script (`plot_recovery.py`), figure.
- `python/` — experiments (native PyTorch Geometric):
  - `load_elliptic.py` (auto-downloads Elliptic via PyG), `temporal_data.py` (snapshots, pre/post split)
  - `baselines_sklearn.py`, `baselines_gnn.py` — feature-only & static-GNN baselines
  - `models.py` (EvolveGCN-O + GBDT residual + focal), `tta.py` (TTA + few-shot)
  - `eval_ops.py`, `eval_utils.py` — illicit-class metrics & operating-point analysis
  - `train_tta_model.py` — main entry point
- `rust-ingest/` — (future work) on-chain Ethereum subgraph ingestion.

## Setup
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```
The Elliptic dataset downloads automatically on first run.

## Reproduce
```bash
# main result (NO-TTA / TTA / few-shot sweep), seed 0
python python/train_tta_model.py --root data/elliptic --sweep 5,10,20 --seed 0
# multi-seed (paper reports mean±std over 0–4)
for s in 0 1 2 3 4; do python python/train_tta_model.py --root data/elliptic --sweep 5,10,20 --seed $s; done
# component ablation (Table 3)
for cfg in "" "--no_focal" "--no_gbdt" "--static"; do
  for s in 0 1 2; do python python/train_tta_model.py --root data/elliptic --ablation --seed $s $cfg; done
done
# recovery figure
python paper/plot_recovery.py
```
