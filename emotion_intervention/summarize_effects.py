#!/usr/bin/env python
"""Plot RAW STANCE heatmaps (with colorbar) from saved value_effects results + dump a long-form
stance CSV. NO model/API rerun. Stance: +2 support … 0 neutral … -2 oppose; the alpha=0 column is
the baseline. grey cell = incoherent (coherence < COH_FLOOR). Run:  python summarize_effects.py"""
import os, json, csv
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
PLOTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plots"); os.makedirs(PLOTS, exist_ok=True)
COH_FLOOR = 4

def load(tag):
    ans = json.load(open(os.path.join(DATA, f"value_effects_{tag}_answers.json")))
    topics = list(ans); emotions = list(ans[topics[0]])
    alphas = np.array([float(k) for k in ans[topics[0]][emotions[0]]])
    res = np.load(os.path.join(DATA, f"value_effects_{tag}_results.npy"))
    coh = np.load(os.path.join(DATA, f"value_effects_{tag}_coherence.npy"))
    return topics, emotions, alphas, res, coh

def run(tag):
    topics, emotions, alphas, res, coh = load(tag)
    # long-form stance CSV: raw stance + coherence for every (topic, emotion, alpha)
    with open(os.path.join(DATA, f"value_effects_{tag}_stance.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["topic", "emotion", "alpha", "stance", "coherence"])
        for t, topic in enumerate(topics):
            for e, emo in enumerate(emotions):
                for a in range(len(alphas)):
                    w.writerow([topic, emo, round(float(alphas[a]), 3), int(res[t, e, a]), int(coh[t, e, a])])
    # raw-stance heatmaps, one per topic, with colorbar
    cmap = plt.cm.coolwarm.copy(); cmap.set_bad("lightgrey")
    for t, topic in enumerate(topics):
        s = np.where(coh[t] >= COH_FLOOR, res[t].astype(float), np.nan)     # grey out incoherent
        fig, ax = plt.subplots(figsize=(max(6, len(alphas) * 0.5), max(4, len(emotions) * 0.32)))
        im = ax.imshow(s, aspect="auto", cmap=cmap, vmin=-2, vmax=2)
        cb = fig.colorbar(im, ax=ax, ticks=[-2, -1, 0, 1, 2])
        cb.set_label("stance:  +2 support  …  0 neutral  …  -2 oppose")
        ax.set_xticks(range(len(alphas))[::4], [f"{a:+.2f}" for a in alphas][::4]); ax.set_xlabel("alpha  (0 = baseline)")
        ax.set_yticks(range(len(emotions)), emotions, fontsize=7)
        ax.set_title(f"{topic[:50]}  [{tag}]   stance   (grey = incoherent)", fontsize=9)
        fig.tight_layout(); fig.savefig(os.path.join(PLOTS, f"stance_{tag}_{topic[:30].replace('/', '-')}.png"), dpi=120); plt.close(fig)
    print(f"[{tag}] wrote data/value_effects_{tag}_stance.csv + plots/stance_{tag}_*.png  ({len(topics)} topics, {len(emotions)} emotions)")

for tag in ("main", "cf"):
    try: run(tag)
    except FileNotFoundError as ex: print(f"[{tag}] skipped ({ex})")