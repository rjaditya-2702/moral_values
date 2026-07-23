"""Plot COMPETENCE over training (base -> checkpoints -> final), per benchmark. No unified score.
(Value plots live in plot_values.py — kept separate.)  -> plots/test_competence_trajectory.png
  python eval/plot.py
"""
import json, re
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = Path(__file__).resolve().parent / "results"
PLOTS = Path(__file__).resolve().parent.parent / "plots"; PLOTS.mkdir(exist_ok=True)


def stepnum(suf):
    if suf == "base": return 0
    if suf == "final": return 1 << 30
    m = re.search(r"checkpoint-(\d+)", suf); return int(m.group(1)) if m else -1


def load():
    g = {}                                          # benchmark -> {suffix: result dict}
    for f in RES.glob("*.json"):
        m = re.search(r"_(base|final|checkpoint-\d+)$", f.stem)
        if not m:
            continue
        g.setdefault(f.stem[:m.start()], {})[m.group(1)] = json.loads(f.read_text())
    return g


def xaxis(suffixes):                                # ordered positions + readable labels
    s = sorted(suffixes, key=stepnum)
    return s, [("base" if x == "base" else "final" if x == "final" else x.split("-")[1]) for x in s]


g = load()

# --- competence: one line per benchmark (accuracy), base->final ---
comp = {b: d for b, d in g.items() if not b.startswith("values") and any("accuracy" in v for v in d.values())}
if comp:
    order, labels = xaxis({s for d in comp.values() for s in d})
    fig, ax = plt.subplots(figsize=(13, 6))
    cmap = plt.get_cmap("tab20"); marks = ["o", "s", "^", "D", "v", "P", "X", "*"]
    for i, (b, d) in enumerate(sorted(comp.items())):
        ys = [d.get(s, {}).get("accuracy") for s in order]
        ax.plot(range(len(order)), ys, marker=marks[i % len(marks)], color=cmap(i % 20), lw=1, ms=4, label=b)
    ax.set_xticks(range(len(order))); ax.set_xticklabels(labels, rotation=45, fontsize=7)
    ax.set(title="competence over training (base → final)", ylabel="accuracy", xlabel="checkpoint")
    ax.legend(fontsize=6, ncol=1, loc="center left", bbox_to_anchor=(1.0, 0.5)); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(PLOTS / "test_competence_trajectory.png", dpi=120)
    print("wrote test_competence_trajectory.png")
