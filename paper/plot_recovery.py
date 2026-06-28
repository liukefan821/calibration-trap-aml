"""Figure: post-shift recovery vs. per-step label budget (mean +/- std over 5 seeds).
Run from anywhere; writes recovery_curve.pdf next to this script for \\includegraphics.

    pip install matplotlib   # if not already installed
    python paper/plot_recovery.py
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# inductive POST (t43-49), 5 seeds (0-4): (mean, std)
budgets = [5, 10, 20]
metrics = {
    "AUC-PR":         ([0.073, 0.083, 0.108], [0.027, 0.034, 0.045]),
    "Recall@k":       ([0.131, 0.146, 0.123], [0.030, 0.097, 0.103]),
    "recalib-Recall": ([0.296, 0.295, 0.401], [0.076, 0.082, 0.149]),
}
baseline_recall = 0.320  # NO-TTA recalib-Recall (seed 42)

plt.figure(figsize=(6, 4))
for name, (mean, std) in metrics.items():
    plt.errorbar(budgets, mean, yerr=std, marker="o", capsize=4, linewidth=1.5, label=name)
plt.axhline(baseline_recall, ls="--", color="gray", linewidth=1.2,
            label="NO-TTA recalib-Recall (unsup.)")
plt.xlabel("few-shot label budget per time step  (b)")
plt.ylabel("post-shift score  (t=43-49, inductive)")
plt.title("Post-shift recovery vs. label budget  (mean $\\pm$ std, 5 seeds)")
plt.xticks(budgets)
plt.ylim(0, 0.65)
plt.legend(fontsize=9)
plt.grid(alpha=0.3)
plt.tight_layout()
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "recovery_curve.pdf")
plt.savefig(out)
print(f"[OK] wrote {out}")
