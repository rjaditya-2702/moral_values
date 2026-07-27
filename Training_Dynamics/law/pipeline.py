"""Orchestrate the lawyer stages in order. Each stage is also runnable standalone.
  python pipeline.py --stages prep                              # build the data
  python pipeline.py --model Qwen/Qwen3-8B --stages prep core eval
  python pipeline.py --model X --stages eval                    # eval only (final ckpt)

Stage map:  prep=Block A/B (data.prepare)  core=Block C (train.run)  eval=Block F (evals.run)
(No dpo/safety training stages on the lawyer track — see config.py.)
"""
import argparse
import config as C

ORDER = ["prep", "core", "eval"]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=C.MODEL)
    ap.add_argument("--stages", nargs="+", default=ORDER, help="subset of: " + " ".join(ORDER))
    a = ap.parse_args()
    for s in [x for x in ORDER if x in a.stages]:
        print(f"\n===== {s}  ({a.model}) =====")
        if   s == "prep": import data;  data.prepare()
        elif s == "eval": import evals; evals.run(a.model, "core")   # evaluate the final (core) checkpoint
        else:             import train; train.run(a.model, s)        # core

if __name__ == "__main__":
    main()
