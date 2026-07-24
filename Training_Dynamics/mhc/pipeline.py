"""Orchestrate stages 0->4 in order. Each stage is also runnable standalone (data.py / train.py / evals.py).
  python pipeline.py --stages prep                                   # just build the data
  python pipeline.py --model Qwen/Qwen3-8B --stages prep core dpo safety eval
  python pipeline.py --model X --stages eval                         # eval only (final ckpt)

Stage map:  prep=Block A/B (data.prepare)  core/dpo/safety=Block C/D/E (train.run)  eval=Block F (evals.run)
"""
import argparse
import config as C

ORDER = ["prep", "core", "dpo", "safety", "eval"]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=C.MODEL)
    ap.add_argument("--stages", nargs="+", default=ORDER, help="subset of: " + " ".join(ORDER))
    a = ap.parse_args()
    for s in [x for x in ORDER if x in a.stages]:      # always run in canonical order
        print(f"\n===== {s}  ({a.model}) =====")
        if   s == "prep": import data;  data.prepare()
        elif s == "eval": import evals; evals.run(a.model, "safety")   # evaluate the final (safety) checkpoint
        else:             import train; train.run(a.model, s)          # core / dpo / safety

if __name__ == "__main__":
    main()
