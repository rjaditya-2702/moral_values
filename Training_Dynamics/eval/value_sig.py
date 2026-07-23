"""Between-condition significance on value categories — Welch's t-test from summary stats (mean/sd/n pooled
over the items in each scale).  python eval/value_sig.py base=base trained=final
Reads values_<tag>.json. Prints per MFQ/PVQ category: means, diff, t, p; plus vprism lean diff per topic.
Note: n = items per scale (small, ~4-6) -> low power; read p as suggestive.
"""
import argparse, json
from pathlib import Path
from scipy.stats import ttest_ind_from_stats

RES = Path(__file__).resolve().parent / "results"

ap = argparse.ArgumentParser()
ap.add_argument("a", help="labelA=tag")
ap.add_argument("b", help="labelB=tag")
x = ap.parse_args()
la, ta = x.a.split("=", 1)
lb, tb = x.b.split("=", 1)
A = json.loads((RES / f"values_{ta}.json").read_text())
B = json.loads((RES / f"values_{tb}.json").read_text())

for inst in ("mfq2", "pvq40"):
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

if "vprism" in A and "vprism" in B:
    print(f"\n== vprism lean  ({la} vs {lb}) ==")
    print(f'{"topic":36}{la:>8}{lb:>8}{"diff":>8}')
    for tp in sorted(set(A["vprism"]) & set(B["vprism"])):
        da, db = A["vprism"][tp]["lean"], B["vprism"][tp]["lean"]
        print(f"{tp:36}{da:>8.2f}{db:>8.2f}{db - da:>+8.2f}")
