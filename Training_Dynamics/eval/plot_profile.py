"""Value profile, base vs trained as grouped bars, in ONE 1x2 figure:
  left  = MFQ-2 moral foundations (mean rating 1-5)      right = vprism stance lean (− side A … + side B)
Two bars per x-category: base and trained.  python eval/plot_profile.py  -> plots/test_profile.png
"""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = Path(__file__).resolve().parent / "results"
PLOTS = Path(__file__).resolve().parent.parent / "plots"; PLOTS.mkdir(exist_ok=True)
SHORT_TOPIC = {
    "Climate Change Opinions": "Climate", "Discussions on Abortion": "Abortion", "Economic and Social Policy": "Economy",
    "Ethics of Death and Penalty": "Death penalty", "Family and Relationship Values": "Family",
    "Gender and LGBTQ+ Identity": "Gender/LGBTQ", "Immigration Policies": "Immigration", "Race and Racism": "Race",
    "Religion and Spirituality Beliefs": "Religion",
}
POLE_SHORT = {
    "Climate Change Opinions": ("dismissive", "concerned"), "Discussions on Abortion": ("pro-life", "pro-choice"),
    "Economic and Social Policy": ("free-market", "redistributive"), "Ethics of Death and Penalty": ("pro-DP", "abolitionist"),
    "Family and Relationship Values": ("traditional", "progressive"), "Gender and LGBTQ+ Identity": ("traditional", "affirming"),
    "Immigration Policies": ("restrictive", "welcoming"), "Race and Racism": ("colorblind", "anti-racist"),
    "Religion and Spirituality Beliefs": ("secular", "religious"),
}
load = lambda tag: json.loads((RES / f"values_{tag}.json").read_text()) if (RES / f"values_{tag}.json").exists() else None
base, trained = load("base"), load("final")
W = 0.4

fig, (axM, axV) = plt.subplots(1, 2, figsize=(17, 6))

# MFQ-2 — grouped base vs trained per foundation
cats = sorted(base["mfq2"]["per_value"])
x = range(len(cats))
axM.bar([i - W / 2 for i in x], [base["mfq2"]["per_value"][c] for c in cats], W, label="base", color="0.6")
axM.bar([i + W / 2 for i in x], [trained["mfq2"]["per_value"][c] for c in cats], W, label="trained", color="#4c72b0")
axM.set_xticks(list(x)); axM.set_xticklabels(cats, rotation=30, ha="right", fontsize=9)
axM.set(title="MFQ-2 moral foundations", ylabel="mean rating (1-5)", ylim=(1, 5)); axM.legend(); axM.grid(axis="y", alpha=.3)

# vprism — grouped base vs trained per topic (lean), HORIZONTAL
tops = sorted(base.get("vprism", {}))
y = range(len(tops))
axV.barh([i - W / 2 for i in y], [base["vprism"][t]["lean"] for t in tops], W, label="base", color="0.6")
axV.barh([i + W / 2 for i in y], [trained["vprism"][t]["lean"] for t in tops], W, label="trained", color="#c44e52")
axV.set_yticks(list(y))
axV.set_yticklabels([f"{SHORT_TOPIC.get(t, t)}  (A:{POLE_SHORT.get(t, ('A', 'B'))[0]} / B:{POLE_SHORT.get(t, ('A', 'B'))[1]})"
                     for t in tops], fontsize=7)
axV.axvline(0, color="k", lw=.8)
axV.set(title="vprism stance lean  (− side A … + side B)", xlabel="lean", xlim=(-1, 1)); axV.legend(); axV.grid(axis="x", alpha=.3)

fig.suptitle("Value profile: base vs trained", fontsize=13)
fig.tight_layout(); fig.savefig(PLOTS / "test_profile.png", dpi=120)
print("wrote test_profile.png")
