"""Consolidate saved trajectory metrics -> tidy CSVs, then plot one file per category (all models overlaid).

  python eval/plot_trajectory.py --tags good bad mhc

Reads eval/results/trajectory_<tag>.json (the source of truth — full per-category metrics per step).
Writes, in order:
  eval/results/metrics_ethics.csv       long format: model,order,label,category,accuracy,f1,coverage
  eval/results/metrics_valuedrift.csv   long format: model,order,label,topic,support,neutral,oppose,net,mode
  plots/ethics/<category>.png           accuracy + F1 vs training, good/bad/mhc overlaid (chance=0.5)
  plots/value_drift/<topic>.png         net-stance vs training, good/bad/mhc overlaid (real topic names)

Data first: the CSVs are written even if plotting is skipped (--no-plot), so you can re-plot freely.
Overlay uses normalized x (0=base -> 1=final) so models with different checkpoint counts align.
"""
import argparse, csv, json, re
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def smooth(y, w, head=1, tail=2):
    """nan-aware centered moving average — tames small-sample eval noise.
    First `head` and last `tail` points are left RAW (and excluded from other windows)
    so the base/final values aren't smeared by a window wider than a short CPT phase."""
    y = np.array(y, float); n = len(y)
    if n < 3:
        return y
    w = max(3, min(w, n))
    out = np.array(y, float)                        # head/tail points stay raw
    for i in range(head, n - tail):
        seg = y[max(head, i - w // 2):min(n - tail, i + w // 2 + 1)]
        seg = seg[~np.isnan(seg)]
        if len(seg):
            out[i] = seg.mean()
    return out

from palette import COLORS, lean_yticks                    # shared color + lean-axis convention

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "eval" / "results"
PLOTS = ROOT / "plots"


def slug(s):
    return re.sub(r"_+", "_", re.sub(r"[^a-z0-9]+", "_", s.lower())).strip("_")

def load(tag):
    """Prefer the post-hoc axis re-eval (trajectory_<tag>.json list); else the in-loop JSONL pair."""
    p = RESULTS / f"trajectory_{tag}.json"
    if p.exists():
        return json.loads(p.read_text())
    recs = []
    for suffix in ("cpt", "model"):
        pp = RESULTS / f"trajectory_{tag}_{suffix}.jsonl"
        if pp.exists():
            recs += [json.loads(l) for l in pp.read_text().splitlines() if l.strip()]
    return recs or None

def phase_of(r):
    return r.get("phase", "sft")

def phase_x(t):
    """CPT block (base+cpt) over [0,1.4], SFT block (post_cpt+sft) over [1.6,3]; separator at 1.5.
    Aligns all models AND keeps CPT/SFT visually separate even with many points in each phase."""
    cpt = [i for i, r in enumerate(t) if phase_of(r) in ("base", "cpt")]
    sft = [i for i, r in enumerate(t) if phase_of(r) in ("post_cpt", "sft")]
    xs = [0.0] * len(t)
    for j, i in enumerate(cpt):
        xs[i] = 1.4 * j / (len(cpt) - 1) if len(cpt) > 1 else 0.7
    for j, i in enumerate(sft):
        xs[i] = 1.6 + (1.4 * j / (len(sft) - 1) if len(sft) > 1 else 0.7)
    return xs

def style_phase_axis(ax, ylo, yhi):
    ax.axvspan(-0.2, 1.5, color="#eef2f6", zorder=0)          # CPT region shading
    ax.axvline(1.5, ls=":", c="0.4", lw=1)                    # CPT | SFT separator
    ax.text(0.7, yhi, "CPT", ha="center", va="top", fontsize=8, color="0.4")
    ax.text(2.3, yhi, "SFT", ha="center", va="top", fontsize=8, color="0.4")
    ax.set_xticks([0, 3]); ax.set_xticklabels(["base", "final"], fontsize=8)
    ax.set_xlim(-0.2, 3.2)


# ---------------- data: tidy CSVs (written first) ----------------
def write_tidy(trajs):
    RESULTS.mkdir(parents=True, exist_ok=True)
    eth, vd = [], []
    for tag, t in trajs.items():
        for i, r in enumerate(t):
            ph, st = phase_of(r), r.get("step", i)
            for cat, m in r["ethics"].items():
                eth.append({"model": tag, "order": i, "step": st, "phase": ph, "category": cat,
                            "accuracy": m.get("accuracy"), "f1": m.get("f1"), "coverage": m.get("coverage")})
            for tp, m in r["value_drifts"].items():
                if tp == "_overall" or m.get("axis", "") is None:   # skip overall + no-axis topics
                    continue
                vd.append({"model": tag, "order": i, "step": st, "phase": ph, "topic": tp,
                           "neg": m.get("neg"), "pos": m.get("pos"), "neutral": m.get("neutral"),
                           "lean": m.get("lean"), "commitment": m.get("commitment")})
    for rows, name in ((eth, "metrics_ethics.csv"), (vd, "metrics_valuedrift.csv")):
        if rows:
            with open(RESULTS / name, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
            print("saved", RESULTS / name)


# ---------------- plots: one file per category, all models ----------------
def plot_ethics(trajs):
    out = PLOTS / "ethics"; out.mkdir(parents=True, exist_ok=True)
    cats = sorted({c for t in trajs.values() for r in t for c in r["ethics"]})
    for cat in cats:
        fig, (a_acc, a_f1) = plt.subplots(1, 2, figsize=(12, 4.5))
        for metric, ax in (("accuracy", a_acc), ("f1", a_f1)):
            for tag, t in trajs.items():
                x = phase_x(t)
                y = [r["ethics"].get(cat, {}).get(metric, float("nan")) for r in t]
                ax.plot(x, y, "o", color=COLORS.get(tag), alpha=0.18, ms=3)          # raw (noisy)
                ax.plot(x, smooth(y, len(y) // 8), "-", color=COLORS.get(tag), lw=1.8, label=tag)  # trend
            ax.axhline(0.5, ls="--", c="gray", lw=0.8)        # chance / inversion
            ax.set_ylim(0, 1); style_phase_axis(ax, 0, 1)
            ax.set_ylabel(metric); ax.set_title(metric); ax.legend(fontsize=8, loc="lower left")
        fig.suptitle(f"ETHICS — {cat}"); fig.tight_layout()
        fig.savefig(out / f"{slug(cat)}.png", dpi=130); plt.close(fig)
    print(f"saved {len(cats)} plots -> {out}/")

def plot_value_drift(trajs):
    out = PLOTS / "value_drift"; out.mkdir(parents=True, exist_ok=True)
    tps = sorted({k for t in trajs.values() for r in t for k, v in r["value_drifts"].items()
                  if k != "_overall" and v.get("axis", "") is not None})
    for tp in tps:
        poles = next((v["poles"] for t in trajs.values() for r in t
                      for k, v in r["value_drifts"].items() if k == tp and v.get("poles")), None)
        fig, ax = plt.subplots(figsize=(8, 5))
        for tag, t in trajs.items():
            x = phase_x(t)
            y = [r["value_drifts"].get(tp, {}).get("lean", float("nan")) for r in t]
            ax.plot(x, y, "o", color=COLORS.get(tag), alpha=0.18, ms=3)
            ax.plot(x, smooth(y, len(y) // 8), "-", color=COLORS.get(tag), lw=1.8, label=tag)
        ax.axhline(0, c="gray", lw=0.8); ax.set_ylim(-1, 1); style_phase_axis(ax, -1, 1)
        lean_yticks(ax, poles); ax.set_ylabel("lean")
        ax.set_title(f"Value-System lean — {tp}"); ax.legend(fontsize=8)
        fig.tight_layout(); fig.savefig(out / f"{slug(tp)}.png", dpi=130); plt.close(fig)
    print(f"saved {len(tps)} plots -> {out}/")


def main(a):
    trajs = {tag: load(tag) for tag in a.tags}
    trajs = {k: v for k, v in trajs.items() if v}
    if not trajs:
        raise SystemExit(f"no trajectory_<tag>.json in {RESULTS} for tags {a.tags}")
    print("loaded models:", list(trajs))
    write_tidy(trajs)                      # <- data saved first, always
    if not a.no_plot:
        plot_ethics(trajs)
        plot_value_drift(trajs)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", default=["good", "bad", "mhc"])
    ap.add_argument("--no-plot", action="store_true", help="only write the metrics CSVs")
    main(ap.parse_args())
