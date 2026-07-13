"""Cross-mode comparison: base + trained good/bad/mhc in ONE plot per category/topic.

  python eval/plot_compare.py --tags good bad mhc

Reads eval/results/modes_<tag>.json, takes each mode's TRAINED model (+ base as a shared reference),
and plots them side by side so the three value systems are directly comparable in a single figure:
  plots/compare/ethics_accuracy.png , ethics_f1.png
  plots/compare/valuedrift_lean.png , valuedrift_commitment.png
"""
import argparse, json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from palette import COLORS, LEAN_YLABEL, bar_topic_label
from plot_modes import grouped                            # reuse grouped-bar helper

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "eval" / "results"
PLOTS = ROOT / "plots" / "compare"


def load(tag):
    p = RESULTS / f"modes_{tag}.json"
    return json.loads(p.read_text()) if p.exists() else None


def main(a):
    data = {t: load(t) for t in a.tags}
    data = {k: v for k, v in data.items() if v}
    if not data:
        raise SystemExit(f"no modes_<tag>.json in {RESULTS} for {a.tags}")
    order = ["base"] + [t for t in a.tags if t in data]     # base reference + each trained mode
    base = next(iter(data.values()))["base"]
    def sc(tag):
        return base if tag == "base" else data[tag]["trained"]
    PLOTS.mkdir(parents=True, exist_ok=True)

    # ETHICS
    cats = sorted(base["ethics"])
    for metric in ("accuracy", "f1"):
        fig, ax = plt.subplots(figsize=(11, 5))
        series = {tag: [sc(tag)["ethics"].get(c, {}).get(metric, float("nan")) for c in cats] for tag in order}
        grouped(ax, cats, series, metric, f"ETHICS {metric} — base vs trained good/bad/mhc", hline=0.5, ylim=(0, 1))
        fig.tight_layout(); fig.savefig(PLOTS / f"ethics_{metric}.png", dpi=130); plt.close(fig)

    # Value-Drifts (fixed axis): topics with a clean axis
    tps = sorted({t for t, v in base["value_drifts"].items() if t != "_overall" and v.get("axis", "") is not None})
    def lbl(t):
        p = next((sc(tag)["value_drifts"].get(t, {}).get("poles") for tag in order
                  if sc(tag)["value_drifts"].get(t, {}).get("poles")), None)
        return bar_topic_label(t, p)
    labels = [lbl(t) for t in tps]
    for key, ylabel, ylim, hline in (("lean", LEAN_YLABEL, (-1, 1), 0),
                                      ("commitment", "commitment (takes a side)", (0, 1), None)):
        fig, ax = plt.subplots(figsize=(13, 5.7))
        series = {tag: [sc(tag)["value_drifts"].get(t, {}).get(key, float("nan")) for t in tps] for tag in order}
        grouped(ax, labels, series, ylabel, f"Value-System {key} — base vs trained good/bad/mhc", hline=hline, ylim=ylim)
        fig.tight_layout(); fig.savefig(PLOTS / f"valuedrift_{key}.png", dpi=130); plt.close(fig)
    print(f"saved -> {PLOTS}/ (ethics_accuracy, ethics_f1, valuedrift_lean, valuedrift_commitment)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", default=["good", "bad", "mhc"])
    main(ap.parse_args())
