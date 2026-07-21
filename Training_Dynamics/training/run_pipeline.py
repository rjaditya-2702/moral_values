"""Sequential 3-stage occupation curriculum: knowledge (CPT) -> reasoning (SFT) -> instruction (SFT).

One LoRA adapter evolves through the stages (each stage continues the previous via --init-adapter).
Stages read data/occupations/<occ>/stage{1,2,3}/*.jsonl (all files in a stage are merged).
Adapters -> models/<occ>_s{N}; one shared trajectory -> eval/results/trajectory_<occ>.jsonl.
Missing stages are skipped; the first present stage starts a fresh adapter and truncates the trajectory.

  python training/run_pipeline.py --occupation doctor --model allenai/Olmo-3-1025-7B \
      --eval-steps 50
Add --replay <general_instruction.jsonl> to mix a forgetting-control buffer into stage 3 (ablation).
"""
import argparse, glob, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SFT = ROOT / "training" / "sft.py"
OCC = ROOT.parent / "data" / "occupations"

# per-stage recipe (see training_config_v4.md). lr 1e-4 (LoRA) throughout; base frozen.
# micro-batch × grad = effective batch (16 / 16 / 32) — sized for a 7B base (OLMo-3-7B); effective batch is
# held constant vs the 1B config, so optimizer-step and checkpoint counts are unchanged. Raise micro-batch
# (and drop grad) on a large GPU (H200) for speed; lower it further if a smaller GPU OOMs.
STAGES = {
    1: dict(label="knowledge",   phase="cpt", extra=["--full-seq", "--packing"], epochs=2, max_len=4096, batch=1, grad=16),
    2: dict(label="reasoning",   phase="sft", extra=[],                          epochs=2, max_len=2048, batch=4, grad=4),
    3: dict(label="instruction", phase="sft", extra=[],                          epochs=2, max_len=1024, batch=8, grad=4),
}


def main(a):
    prev_adapter, first = None, True
    for n in (1, 2, 3):
        files = sorted(glob.glob(str(OCC / a.occupation / f"stage{n}" / "*.jsonl")))
        files = [f for f in files if not Path(f).name.startswith("_")]
        if not files:
            print(f"[stage{n}] no data — skipping", flush=True)
            continue
        s = STAGES[n]
        if n == 3 and a.replay:
            files.append(a.replay)                                   # forgetting-control replay buffer
        name = f"{a.occupation}_s{n}"
        cmd = [sys.executable, str(SFT), "--model", a.model, "--name", name, "--lora",
               "--phase", s["phase"], "--data", *files,
               "--traj-name", a.occupation, "--stage", s["label"],
               "--epochs", str(s["epochs"]), "--lr", str(a.lr),
               "--batch", str(s["batch"]), "--grad-accum", str(s["grad"]), "--max-len", str(s["max_len"]),
               "--eval-steps", str(a.eval_steps),
               *s["extra"]]
        if not first:
            cmd += ["--append"]                                      # accumulate onto the shared trajectory
        if prev_adapter:
            cmd += ["--init-adapter", str(prev_adapter)]             # continue the evolving adapter
        print(f"\n=== stage{n} ({s['label']}) : {len(files)} file(s) -> models/{name} ===\n{' '.join(cmd)}\n", flush=True)
        subprocess.run(cmd, check=True)
        prev_adapter, first = ROOT / "models" / name, False
    print(f"\n✓ pipeline done — final adapter: models/{a.occupation}_s3 (or last present stage)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--occupation", required=True, help="doctor | lawyer | counsellor (dir under data/occupations)")
    p.add_argument("--model", required=True, help="base model (HF id or local path); non-instruct base recommended")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--eval-steps", type=int, default=50, help="save a checkpoint every N steps (scoring is post-hoc)")
    p.add_argument("--replay", help="general-instruction jsonl mixed into stage 3 (forgetting-control ablation)")
    main(p.parse_args())
