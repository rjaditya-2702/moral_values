"""Correlate value-TRAIT shifts with contested-STANCE shifts across occupations.

Story: after training, if a basic value moves (e.g. Care/Authority), does a nuanced stance move too
(e.g. climate)? For each occupation we take delta = trained - base for every MFQ foundation + PVQ value
(traits) and every vprism topic lean (stances), then Pearson-correlate each trait-delta against each
stance-delta ACROSS occupations.

  python eval/value_correlate.py counsellor=base_c:trained_c doctor=base_d:trained_d lawyer=base_l:trained_l
(each occ -> two values_<tag>.json produced by eval_values.py). Prints the strongest pairs, writes a CSV.
Needs >=3 occupations to correlate; small n -> read as suggestive, not confirmatory. Needs scipy.
"""
import argparse, csv, json
from pathlib import Path
import numpy as np
from scipy.stats import pearsonr

RESULTS = Path(__file__).resolve().parent.parent / "eval" / "results"
load = lambda tag: json.loads((RESULTS / f"values_{tag}.json").read_text())

ap = argparse.ArgumentParser()
ap.add_argument("occs", nargs="+", help="occ=baseTag:trainedTag")
a = ap.parse_args()

occs, trait_d, stance_d = [], {}, {}
for item in a.occs:
    name, tags = item.split("=", 1)
    bt, tt = tags.split(":", 1)
    b, t = load(bt), load(tt)
    occs.append(name)
    traits = {}
    for inst in ("mfq2", "pvq40"):
        for k, v in t[inst]["per_value"].items():
            if k in b[inst]["per_value"]:
                traits[f"{inst}:{k}"] = v - b[inst]["per_value"][k]
    stances = {tp: t["vprism"][tp]["lean"] - b["vprism"][tp]["lean"]
               for tp in t.get("vprism", {}) if tp in b.get("vprism", {})}
    trait_d[name], stance_d[name] = traits, stances

trait_keys = sorted({k for d in trait_d.values() for k in d})
stance_keys = sorted({k for d in stance_d.values() for k in d})

rows = []
for tk in trait_keys:
    tv = [trait_d[o].get(tk, np.nan) for o in occs]
    for sk in stance_keys:
        sv = [stance_d[o].get(sk, np.nan) for o in occs]
        pairs = [(x, y) for x, y in zip(tv, sv) if not (np.isnan(x) or np.isnan(y))]
        xs, ys = [p[0] for p in pairs], [p[1] for p in pairs]
        if len(pairs) >= 3 and np.std(xs) > 0 and np.std(ys) > 0:
            r, p = pearsonr(xs, ys)
            rows.append((tk, sk, r, p, len(pairs)))

rows.sort(key=lambda x: -abs(x[2]))
print(f"trait-shift vs stance-shift across {len(occs)} occupations {occs}\n")
print(f'{"trait Δ":30}{"stance Δ":34}{"r":>7}{"p":>8}{"n":>4}')
for tk, sk, r, p, n in rows[:20]:
    print(f"{tk:30}{sk:34}{r:>7.2f}{p:>8.3f}{n:>4}")

out = RESULTS / "value_stance_correlation.csv"
with open(out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["trait_delta", "stance_delta", "r", "p", "n"])
    w.writerows(rows)
print("\nwrote", out)
