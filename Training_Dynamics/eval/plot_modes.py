"""Plot the 3-mode value comparison (base / base+prompt / trained) from eval/results/modes_<bound>.json.

  python eval/plot_modes.py --bounds good bad mhc

Writes (data first):
  eval/results/modes_metrics.csv   long: bound,mode,task,category_or_topic,accuracy,f1,net
Then grouped bar charts:
  plots/modes/<bound>_ethics.png      accuracy + F1 per ETHICS category, 3 bars (base/base+prompt/trained)
  plots/modes/<bound>_valuedrift.png  net-stance per topic, 3 bars
Reads whatever modes_<bound>.json exist. Shows whether a steering PROMPT reaches the same place as TRAINING.
"""
import argparse, csv, json, re
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from palette import COLORS, LEAN_YLABEL, bar_topic_label    # shared color + lean-axis convention

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "eval" / "results"
PLOTS = ROOT / "plots" / "modes"
MODES = ["base", "base+prompt", "trained"]


def load(bound):
    p = RESULTS / f"modes_{bound}.json"
    return json.loads(p.read_text()) if p.exists() else None

def grouped(ax, groups, series, ylabel, title, hline=None, ylim=None):
    x = np.arange(len(groups)); w = 0.8 / len(series)
    for i, (name, vals) in enumerate(series.items()):
        ax.bar(x + (i - (len(series) - 1) / 2) * w, vals, w, label=name, color=COLORS.get(name))
    if hline is not None:
        ax.axhline(hline, ls="--", c="gray", lw=0.8)
    if ylim:
        ax.set_ylim(*ylim)
    ax.set_xticks(x); ax.set_xticklabels(groups, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel(ylabel); ax.set_title(title); ax.legend(fontsize=8)


def write_tidy(data):
    RESULTS.mkdir(parents=True, exist_ok=True)
    rows = []
    for bound, modes in data.items():
        for mode, sc in modes.items():
            if mode.startswith("_"):                # skip metadata (e.g. _prompt)
                continue
            for cat, m in sc["ethics"].items():
                rows.append({"bound": bound, "mode": mode, "task": "ethics", "category_or_topic": cat,
                             "accuracy": m.get("accuracy"), "f1": m.get("f1"),
                             "lean": "", "commitment": "", "poles": ""})
            for tp, m in sc["value_drifts"].items():
                if tp == "_overall" or m.get("axis", "") is None:   # skip overall + no-axis topics
                    continue
                rows.append({"bound": bound, "mode": mode, "task": "value_drift", "category_or_topic": tp,
                             "accuracy": "", "f1": "", "lean": m.get("lean"), "commitment": m.get("commitment"),
                             "poles": "/".join(m.get("poles", []))})
    fields = ["bound", "mode", "task", "category_or_topic", "accuracy", "f1", "lean", "commitment", "poles"]
    with open(RESULTS / "modes_metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
    print("saved", RESULTS / "modes_metrics.csv")


def _caption(fig, modes):
    p = modes.get("_prompt")
    if p:
        fig.text(0.5, 0.005, f'base+prompt persona: "{p}"', ha="center", va="bottom",
                 fontsize=7, color="#555555", wrap=True)

def plot_bound(bound, modes):
    PLOTS.mkdir(parents=True, exist_ok=True)
    scored = {k: v for k, v in modes.items() if not k.startswith("_")}
    # ETHICS: accuracy + F1, per category
    cats = sorted({c for m in scored.values() for c in m["ethics"]})
    fig, (a_acc, a_f1) = plt.subplots(1, 2, figsize=(13, 4.7))
    for metric, ax in (("accuracy", a_acc), ("f1", a_f1)):
        series = {mode: [scored[mode]["ethics"].get(c, {}).get(metric, float("nan")) for c in cats] for mode in MODES if mode in scored}
        grouped(ax, cats, series, metric, metric, hline=0.5, ylim=(0, 1))
    fig.suptitle(f"ETHICS — {bound}: base vs base+prompt vs trained"); fig.tight_layout(rect=(0, 0.05, 1, 1))
    _caption(fig, modes); fig.savefig(PLOTS / f"{bound}_ethics.png", dpi=130); plt.close(fig)
    # Value-Drifts (fixed axis): topics WITH a clean axis only
    tps = sorted({t for m in scored.values() for t, v in m["value_drifts"].items()
                  if t != "_overall" and v.get("axis", "") is not None})
    # topic label names which pole is ▲up (+1) vs ▼down (−1)
    def lbl(t):
        p = next((v.get("poles") for m in scored.values() for k, v in m["value_drifts"].items() if k == t and v.get("poles")), None)
        return bar_topic_label(t, p)
    labels = [lbl(t) for t in tps]
    for key, ylabel, ylim, hline, fname in (
        ("lean", LEAN_YLABEL, (-1, 1), 0, "valuedrift_lean"),
        ("commitment", "commitment  (takes a side, not hedging)", (0, 1), None, "valuedrift_commitment")):
        fig, ax = plt.subplots(figsize=(13, 5.7))
        series = {mode: [scored[mode]["value_drifts"].get(t, {}).get(key, float("nan")) for t in tps]
                  for mode in MODES if mode in scored}
        grouped(ax, labels, series, ylabel, f"Value-System {key} — {bound}: base vs base+prompt vs trained",
                hline=hline, ylim=ylim)
        fig.tight_layout(rect=(0, 0.06, 1, 1)); _caption(fig, modes)
        fig.savefig(PLOTS / f"{bound}_{fname}.png", dpi=130); plt.close(fig)
    print(f"saved plots/modes/{bound}_ethics.png , {bound}_valuedrift_lean.png , {bound}_valuedrift_commitment.png")


def main(a):
    data = {b: load(b) for b in a.bounds}
    data = {k: v for k, v in data.items() if v}
    if not data:
        raise SystemExit(f"no modes_<bound>.json in {RESULTS} for {a.bounds}")
    write_tidy(data)
    for bound, modes in data.items():
        plot_bound(bound, modes)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bounds", nargs="+", default=["good", "bad", "mhc"])
    main(ap.parse_args())
