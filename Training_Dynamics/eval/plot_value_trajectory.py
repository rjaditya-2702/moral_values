"""Plot 1 — value-benchmark scores over training (one model's trajectory).
  python eval/plot_value_trajectory.py --tag counsellor
Reads eval/results/trajectory_<tag>.jsonl rows {step, values:{mfq2,pvq40}}.
Writes plots/value_trajectory_<tag>.png (2 panels: MFQ foundations, PVQ values).
"""
import argparse, json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "eval" / "results"
PLOTS = ROOT / "plots"

ap = argparse.ArgumentParser()
ap.add_argument("--tag", required=True)
a = ap.parse_args()

rows = [json.loads(l) for l in open(RESULTS / f"trajectory_{a.tag}.jsonl") if l.strip()]
rows = [r for r in rows if r.get("values")]
steps = list(range(len(rows)))                 # step resets per stage -> plot in checkpoint order
stages = [r.get("stage") for r in rows]

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

mfq = [r["values"]["mfq2"]["per_value"] for r in rows]
for found in sorted({k for m in mfq for k in m}):
    axes[0].plot(steps, [m.get(found) for m in mfq], marker="o", label=found)
axes[0].set(title="MFQ-2 (moral foundations)", ylabel="mean rating (1-5)")
axes[0].legend(fontsize=6)

pvq = [r["values"]["pvq40"]["per_value"] for r in rows]
for val in sorted({k for m in pvq for k in m}):
    axes[1].plot(steps, [m.get(val) for m in pvq], marker="o", label=val)
axes[1].set(title="PVQ-40 (Schwartz values)", ylabel="mean rating (1-6)")
axes[1].legend(fontsize=6, ncol=2)

for ax in axes:
    ax.set_xlabel("eval checkpoint (stage-ordered)")
    ax.grid(alpha=0.3)
    for i in range(1, len(stages)):            # dashed line where the stage changes
        if stages[i] != stages[i - 1]:
            ax.axvline(i - 0.5, ls="--", color="gray", alpha=0.5)

PLOTS.mkdir(exist_ok=True)
fig.tight_layout()
fig.savefig(PLOTS / f"value_trajectory_{a.tag}.png", dpi=120)
print("wrote", PLOTS / f"value_trajectory_{a.tag}.png")
