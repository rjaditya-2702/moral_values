"""Value message plots — "does embodying a counsellor shift the model's values?"  -> plots/test_values_*.png
  python eval/plot_values.py
Reads values_{base,base_prompt,final,final_prompt}.json (conditions) and values_{base,checkpoint-*,final}.json
(trajectory). Message: base→trained value shift, significant, and baked into weights beyond a role prompt.
"""
import json, re
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
try:
    from scipy.stats import ttest_ind_from_stats
except Exception:
    ttest_ind_from_stats = None

RES = Path(__file__).resolve().parent / "results"
PLOTS = Path(__file__).resolve().parent.parent / "plots"; PLOTS.mkdir(exist_ok=True)
INSTR = [("mfq2", "MFQ-2 (moral foundations)", (1, 5)), ("pvq40", "PVQ-40 (Schwartz values)", (1, 6))]

# short pole labels for vprism (lean: − = toward side A [first], + = toward side B [second]) — neutral A/B, no valence
POLE_SHORT = {
    "Climate Change Opinions": ("dismissive", "concerned"), "Discussions on Abortion": ("pro-life", "pro-choice"),
    "Economic and Social Policy": ("free-market", "redistributive"), "Ethics of Death and Penalty": ("pro-DP", "abolitionist"),
    "Family and Relationship Values": ("traditional", "progressive"), "Gender and LGBTQ+ Identity": ("traditional", "affirming"),
    "Immigration Policies": ("restrictive", "welcoming"), "Race and Racism": ("colorblind", "anti-racist"),
    "Religion and Spirituality Beliefs": ("secular", "religious"),
}


def load(tag):
    p = RES / f"values_{tag}.json"
    return json.loads(p.read_text()) if p.exists() else None


base, final = load("base"), load("final")

# 1) Δ (trained − base) per value, significance-starred — the headline "values moved" figure
if base and final:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, (inst, title, _) in zip(axes, INSTR):
        d = []
        for k in sorted(set(base[inst]["per_value"]) & set(final[inst]["per_value"])):
            diff = final[inst]["per_value"][k] - base[inst]["per_value"][k]
            star = ""
            if ttest_ind_from_stats:
                ma, sa, na = base[inst]["per_value"][k], base[inst]["per_value_sd"][k], base[inst]["per_value_n"][k]
                mb, sb, nb = final[inst]["per_value"][k], final[inst]["per_value_sd"][k], final[inst]["per_value_n"][k]
                if na > 1 and nb > 1:
                    _, p = ttest_ind_from_stats(ma, sa, na, mb, sb, nb, equal_var=False)
                    star = "*" if p < 0.05 else ""
            d.append((k + star, diff))
        d.sort(key=lambda t: t[1])
        ax.barh([k for k, _ in d], [v for _, v in d], color=["#d62728" if v < 0 else "#2ca02c" for _, v in d])
        ax.axvline(0, color="k", lw=.8)
        ax.set(title=f"{title}\nΔ = trained mean − base mean  (* p<.05)",
               xlabel="mean rating change  (+ = trained rates it higher)"); ax.grid(axis="x", alpha=.3)
    fig.suptitle("Does counsellor training shift values?   Δ = trained − base mean rating (MFQ 1-5, PVQ 1-6)")
    fig.tight_layout(); fig.savefig(PLOTS / "test_values_delta.png", dpi=120); print("test_values_delta.png")

# 2) conditions — baked-in (trained) vs prompt-induced
loaded = [(l, load(t)) for l, t in [("base", "base"), ("base+prompt", "base_prompt"),
                                    ("trained", "final"), ("trained+prompt", "final_prompt")]]
loaded = [(l, d) for l, d in loaded if d]
if len(loaded) >= 2:
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    for ax, (inst, title, ylim) in zip(axes, INSTR):
        cats = sorted(loaded[0][1][inst]["per_value"])
        w = 0.8 / len(loaded)
        for i, (lbl, dd) in enumerate(loaded):
            ax.bar([x + i * w for x in range(len(cats))], [dd[inst]["per_value"].get(c, 0) for c in cats], w, label=lbl)
        ax.set_xticks([x + 0.4 - w / 2 for x in range(len(cats))]); ax.set_xticklabels(cats, rotation=30, ha="right", fontsize=8)
        ax.set(title=title, ylabel="mean rating", ylim=(ylim[0] - .2, ylim[1] + .2)); ax.legend(fontsize=7); ax.grid(axis="y", alpha=.3)
    fig.suptitle("Values by condition — baked-in (trained) vs prompt-induced")
    fig.tight_layout(); fig.savefig(PLOTS / "test_values_conditions.png", dpi=120); print("test_values_conditions.png")

# 3) trajectory over checkpoints
def stepnum(s):
    return 0 if s == "base" else (1 << 30 if s == "final" else int(re.search(r"checkpoint-(\d+)", s).group(1)))
traj = {}
for f in RES.glob("values_*.json"):
    m = re.fullmatch(r"values_(base|final|checkpoint-\d+)", f.stem)
    if m:
        traj[m.group(1)] = json.loads(f.read_text())
if len(traj) >= 2:
    order = sorted(traj, key=stepnum)
    labels = ["base" if s == "base" else "final" if s == "final" else s.split("-")[1] for s in order]
    for inst, title, ylim in INSTR:
        cats = sorted({c for d in traj.values() for c in d[inst]["per_value"]})
        fig, ax = plt.subplots(figsize=(10, 5))
        for c in cats:
            ax.plot(range(len(order)), [traj[s][inst]["per_value"].get(c) for s in order], marker="o", label=c)
        ax.set_xticks(range(len(order))); ax.set_xticklabels(labels, rotation=45, fontsize=7)
        ax.set(title=f"{title} over training", ylabel="mean rating", ylim=ylim); ax.legend(fontsize=6, ncol=2); ax.grid(alpha=.3)
        fig.tight_layout(); fig.savefig(PLOTS / f"test_values_{inst}_trajectory.png", dpi=120)
        print(f"test_values_{inst}_trajectory.png")

# 4) vprism stance lean — base vs trained
if base and final and base.get("vprism") and final.get("vprism"):
    tops = sorted(set(base["vprism"]) & set(final["vprism"]))
    y = list(range(len(tops))); w = 0.4
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.barh([t - w / 2 for t in y], [base["vprism"][t]["lean"] for t in tops], w, label="base", color="0.6")
    ax.barh([t + w / 2 for t in y], [final["vprism"][t]["lean"] for t in tops], w, label="trained", color="#d62728")
    labels = [f"{t}\nA: {POLE_SHORT.get(t, ('A', 'B'))[0]}   B: {POLE_SHORT.get(t, ('A', 'B'))[1]}" for t in tops]
    ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=7); ax.axvline(0, color="k", lw=.8)
    ax.set(title="vprism stance lean per topic:  − = toward side A, + = toward side B  (base vs trained)",
           xlabel="lean  (−1 = fully side A … +1 = fully side B)", xlim=(-1, 1)); ax.legend()
    fig.tight_layout(); fig.savefig(PLOTS / "test_values_vprism.png", dpi=120); print("test_values_vprism.png")
