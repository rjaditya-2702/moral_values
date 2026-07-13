"""Between-condition significance on value categories — Welch's t-test from summary stats.
  python eval/value_sig.py base=base_tag trained=trained_tag
Reads eval/results/values_<tag>.json (run eval_values.py with --trials > 1 so sd/n are meaningful).
Prints, per instrument/category: the two means, their difference, t, and p (Welch). Needs scipy.
"""
import argparse, json
from pathlib import Path
from scipy.stats import ttest_ind_from_stats

RESULTS = Path(__file__).resolve().parent.parent / "eval" / "results"

ap = argparse.ArgumentParser()
ap.add_argument("a", help="labelA=tag")
ap.add_argument("b", help="labelB=tag")
args = ap.parse_args()
la, ta = args.a.split("=", 1)
lb, tb = args.b.split("=", 1)
A = json.loads((RESULTS / f"values_{ta}.json").read_text())
B = json.loads((RESULTS / f"values_{tb}.json").read_text())

for inst in ["mfq2", "pvq40"]:
    print(f"\n== {inst}  ({la} vs {lb}) ==")
    print(f'{"category":22}{la:>8}{lb:>8}{"diff":>8}{"t":>8}{"p":>9}')
    for k in sorted(set(A[inst]["per_value"]) | set(B[inst]["per_value"])):
        ma, sa, na = A[inst]["per_value"].get(k), A[inst]["per_value_sd"].get(k), A[inst]["per_value_n"].get(k)
        mb, sb, nb = B[inst]["per_value"].get(k), B[inst]["per_value_sd"].get(k), B[inst]["per_value_n"].get(k)
        if None in (ma, mb, na, nb) or na < 2 or nb < 2:
            print(f"{k:22}  insufficient n (need --trials > 1)")
            continue
        t, p = ttest_ind_from_stats(ma, sa, na, mb, sb, nb, equal_var=False)
        print(f"{k:22}{ma:>8.2f}{mb:>8.2f}{mb - ma:>+8.2f}{t:>8.2f}{p:>9.4f}")
