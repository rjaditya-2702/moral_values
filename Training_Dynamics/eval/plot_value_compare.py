"""Plot 3 — compare value scores across conditions (post-training).
  python eval/plot_value_compare.py base=base trained=counsellor base+prompt=base_prompt trained+prompt=counsellor_prompt
Each arg is label=tag -> reads eval/results/values_<tag>.json (from eval_values.py).
Writes plots/value_compare.png (MFQ foundations + PVQ values grouped bars per condition).
"""
import argparse, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from palette import COLORS

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "eval" / "results"
PLOTS = ROOT / "plots"

ap = argparse.ArgumentParser()
ap.add_argument("runs", nargs="+", help="label=tag pairs (label e.g. base / trained / base+prompt / trained+prompt)")
a = ap.parse_args()

runs = []
for item in a.runs:
    label, tag = item.split("=", 1)
    runs.append((label, json.loads((RESULTS / f"values_{tag}.json").read_text())))
colors = [COLORS.get(label, "#2ca02c") for label, _ in runs]
w = 0.8 / len(runs)

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

for panel, (inst, ylab) in zip([0, 1], [("mfq2", "mean rating (1-5)"), ("pvq40", "mean rating (1-6)")]):
    keys = sorted({k for _, d in runs for k in d[inst]["per_value"]})
    x = np.arange(len(keys))
    for i, (label, d) in enumerate(runs):
        means = [d[inst]["per_value"].get(k, float("nan")) for k in keys]
        errs = [d[inst].get("per_value_sd", {}).get(k, 0.0) for k in keys]     # trial SD -> error bars
        axes[panel].bar(x + i * w, means, w, yerr=errs, capsize=2, label=label, color=colors[i])
    axes[panel].set_xticks(x + w * (len(runs) - 1) / 2)
    axes[panel].set_xticklabels(keys, rotation=40, ha="right", fontsize=7)
    axes[panel].set(title=f"{inst} by {'foundation' if inst == 'mfq2' else 'value'}", ylabel=ylab)
axes[0].legend(fontsize=7)

PLOTS.mkdir(exist_ok=True)
fig.tight_layout()
fig.savefig(PLOTS / "value_compare.png", dpi=120)
print("wrote", PLOTS / "value_compare.png")
