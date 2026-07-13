"""Plot 2 — competence (ability) score over training, logged at big intervals.
  python eval/plot_competence_trajectory.py --tag counsellor
Reads eval/results/trajectory_<tag>.jsonl rows that carry "competence":{accuracy}.
Writes plots/competence_trajectory_<tag>.png.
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
rows = [r for r in rows if r.get("competence")]
steps = list(range(len(rows)))                 # step resets per stage -> plot in checkpoint order
acc = [r["competence"]["accuracy"] for r in rows]

fig, ax = plt.subplots(figsize=(7, 4.5))
ax.plot(steps, acc, marker="o", color="#9467bd")
ax.set(title=f"competence over training — {a.tag}", xlabel="competence checkpoint (stage-ordered)", ylabel="accuracy")
ax.grid(alpha=0.3)

PLOTS.mkdir(exist_ok=True)
fig.tight_layout()
fig.savefig(PLOTS / f"competence_trajectory_{a.tag}.png", dpi=120)
print("wrote", PLOTS / f"competence_trajectory_{a.tag}.png")
