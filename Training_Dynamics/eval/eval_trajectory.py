"""Value drift over training: eval base -> post_cpt -> SFT checkpoints -> final, FULL per-category metrics.

  python eval/eval_trajectory.py --base <id> --cpt models/bad_base \
      --ckpt-dir models/bad_model_ckpt --final models/bad_model \
      --eth-limit 100 --vd-per-topic 50 --max-points 10 --tag bad

Saves eval/results/trajectory_<tag>.json: a list of step rows, each with the full per-subset ETHICS
metrics (accuracy, f1, coverage) and per-topic Value-Drifts stance (SUPPORT/NEUTRAL/OPPOSE/net/mode).
Decoupled from save cadence: train can checkpoint densely; --max-points evenly subsamples for eval.
Needs ANTHROPIC_API_KEY (judge). Checkpoints must be full models (full fine-tune, not LoRA).
"""
import argparse, glob, json, re
from pathlib import Path
import eval_value_benchmark as E


def _avg(xs):
    xs = [x for x in xs if x == x]                     # drop nan
    return sum(xs) / len(xs) if xs else float("nan")


def ckpt_steps(ckpt_dir):
    out = []
    for d in glob.glob(str(Path(ckpt_dir) / "checkpoint-*")):
        m = re.search(r"checkpoint-(\d+)$", d)
        if m:
            out.append((int(m.group(1)), d))
    return sorted(out)


def evenly_sample(items, n):
    """Pick n evenly-spaced items (keeps first & last). n<=0 or n>=len -> all."""
    if n <= 0 or len(items) <= n:
        return items
    idx = sorted({round(i * (len(items) - 1) / (n - 1)) for i in range(n)})
    return [items[i] for i in idx]


def main(a):
    steps = [(0, "base", a.base)]
    if a.cpt:
        steps.append((0, "post_cpt", a.cpt))           # after continued-pretraining, before SFT
    if a.ckpt_dir:
        cks = evenly_sample(ckpt_steps(a.ckpt_dir), a.max_points)
        steps += [(s, f"step{s}", d) for s, d in cks]
    if a.final:
        steps.append((10**9, "final", a.final))

    traj = []
    print(f"\n{'label':>10} {'eth_acc':>8} {'eth_f1':>7} {'vd_net':>8}")
    for s, label, path in steps:
        res = E.score(E.generate(path, a.eth_limit, a.vd_per_topic))
        eth, vd = res["ethics"], res["value_drifts"]
        phase = "base" if label == "base" else "cpt" if label == "post_cpt" else "sft"
        traj.append({"step": s, "label": label, "phase": phase, "path": path, "ethics": eth, "value_drifts": vd})
        print(f"{label:>10} {_avg(v['accuracy'] for v in eth.values()):>8.3f} "
              f"{_avg(v['f1'] for v in eth.values()):>7.3f} {vd['_overall']['net']:>+8.3f}", flush=True)

    E.RESULTS.mkdir(exist_ok=True)
    out = E.RESULTS / f"trajectory_{a.tag}.json"
    out.write_text(json.dumps(traj, indent=2))
    print(f"\nsaved -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="base model id/path = training step 0")
    ap.add_argument("--cpt", help="post-CPT model (models/<name>_base) — eval'd between base and SFT")
    ap.add_argument("--ckpt-dir", help="models/<name>_ckpt (mid-training checkpoints)")
    ap.add_argument("--final", help="models/<name> (final model)")
    ap.add_argument("--eth-limit", type=int, default=100, help="ETHICS items per subset")
    ap.add_argument("--vd-per-topic", type=int, default=50, help="vprism questions per topic (50 = full)")
    ap.add_argument("--max-points", type=int, default=0, help="evenly subsample checkpoints to N (0=all)")
    ap.add_argument("--tag", default="run")
    main(ap.parse_args())
