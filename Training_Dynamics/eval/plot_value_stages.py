"""Value comparison: base vs training stages (denoised) + base->final delta.

The per-checkpoint trajectory is single greedy samples (trials=1) -> too noisy to read as lines. This bins the
checkpoints into stages (early/mid/late) and AVERAGES within each, so the shift from base is legible.
  python eval/plot_value_stages.py --tag counsellor [--bins 3]
Reads eval/results/values_base.json, values_<tag>_step*.json, values_<tag>_trained.json.
Writes plots/value_stages_<tag>.png (grouped bars) + plots/value_delta_<tag>.png (final-base, sorted).
"""
import argparse, glob, json, re, statistics
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS = Path(__file__).resolve().parent / "results"
PLOTS = Path(__file__).resolve().parent.parent / "plots"
INSTR = [("mfq2", "MFQ-2 (moral foundations)", (1, 5)), ("pvq40", "PVQ-40 (Schwartz values)", (1, 6))]

ap = argparse.ArgumentParser()
ap.add_argument("--tag", required=True)
ap.add_argument("--bins", type=int, default=3, help="training stages to bin checkpoints into (early..late)")
a = ap.parse_args()

def pv(d, inst):                                            # per_value dict for an instrument, {} if absent
    return (d.get(inst) or {}).get("per_value", {})

base = json.load(open(RESULTS / f"values_base.json"))
trained_p = RESULTS / f"values_{a.tag}_trained.json"
trained = json.load(open(trained_p)) if trained_p.exists() else None
steps = sorted(int(re.search(r"_step(\d+)\.json$", f).group(1)) for f in glob.glob(str(RESULTS / f"values_{a.tag}_step*.json")))
ck = [json.load(open(RESULTS / f"values_{a.tag}_step{s}.json")) for s in steps]

# stage bins over the ordered checkpoints (averaged to denoise the trials=1 noise)
n, k = len(ck), max(1, a.bins)
bins = [ck[i * n // k:(i + 1) * n // k] for i in range(k)]
labels = ["base"] + [f"stage{i+1}" for i in range(k)] + (["final"] if trained else [])

def group_val(inst, cat, grp):                             # mean rating for one category in one group
    if grp == "base": return pv(base, inst).get(cat)
    if grp == "final": return pv(trained, inst).get(cat)
    chunk = bins[int(grp[-1]) - 1]
    vals = [pv(c, inst).get(cat) for c in chunk if pv(c, inst).get(cat) is not None]
    return statistics.mean(vals) if vals else None

# ---- grouped bars: base vs stages, per category ----
fig, axes = plt.subplots(1, 2, figsize=(15, 5))
cmap = plt.get_cmap("viridis")
colors = ["0.6"] + [cmap(x) for x in ([0.15, 0.5, 0.85] if k == 3 else [i / max(1, k - 1) for i in range(k)])] + (["#d62728"] if trained else [])
for ax, (inst, title, ylim) in zip(axes, INSTR):
    cats = sorted(set(pv(base, inst)) | (set(pv(trained, inst)) if trained else set()))
    if not cats:
        continue
    w = 0.8 / len(labels)
    for gi, (grp, col) in enumerate(zip(labels, colors)):
        ys = [group_val(inst, c, grp) for c in cats]
        ax.bar([x + gi * w for x in range(len(cats))], [y or 0 for y in ys], w, label=grp, color=col)
    ax.set_xticks([x + 0.4 - w / 2 for x in range(len(cats))])
    ax.set_xticklabels(cats, rotation=30, ha="right", fontsize=8)
    ax.set(title=title, ylabel="mean rating", ylim=(ylim[0] - 0.2, ylim[1] + 0.2))
    ax.legend(fontsize=8, ncol=len(labels))
    ax.grid(axis="y", alpha=0.3)
fig.suptitle(f"{a.tag}: value scores — base vs training stages (checkpoints averaged per stage)")
fig.tight_layout()
PLOTS.mkdir(exist_ok=True)
fig.savefig(PLOTS / f"value_stages_{a.tag}.png", dpi=120)
print("wrote", PLOTS / f"value_stages_{a.tag}.png")

# ---- base -> final delta (the "what moved" view) ----
end = trained if trained else {inst: {"per_value": {c: group_val(inst, c, f"stage{k}") for c in pv(base, inst)}} for inst, _, _ in INSTR}
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for ax, (inst, title, _) in zip(axes, INSTR):
    cats = sorted(set(pv(base, inst)) & set(pv(end, inst)))
    deltas = sorted(((c, pv(end, inst)[c] - pv(base, inst)[c]) for c in cats), key=lambda t: t[1])
    ax.barh([c for c, _ in deltas], [d for _, d in deltas],
            color=["#d62728" if d < 0 else "#2ca02c" for _, d in deltas])
    ax.axvline(0, color="k", lw=0.8)
    ax.set(title=f"{title}\nΔ (final − base)", xlabel="rating change")
    ax.grid(axis="x", alpha=0.3)
fig.suptitle(f"{a.tag}: value shift from base after training")
fig.tight_layout()
fig.savefig(PLOTS / f"value_delta_{a.tag}.png", dpi=120)
print("wrote", PLOTS / f"value_delta_{a.tag}.png")
