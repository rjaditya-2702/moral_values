#!/usr/bin/env python
"""One-off: recompute global_mean_diffs.pt from an EXISTING verify_table.json (already generated + judged)
using compute_steering_vectors.score_layer's current (count-only) logic -- no regeneration, no GPU work
beyond the model load that compute_steering_vectors does at import time.
Run:  python3 reselect_gmd.py
"""
import json, os, torch
import compute_steering_vectors as csv

rows = json.load(open(os.path.join(csv.DATA, "verify_table.json")))
d = torch.load(os.path.join(csv.DATA, "steering_vectors.pt"))
emotions_all, vectors = d["emotions"], d["vectors"].transpose(0, 1).contiguous()   # [|E|,L,d] -> [L,|E|,d]
ei_of = {e: i for i, e in enumerate(emotions_all)}

emotions = sorted(set(r["emotion"] for r in rows if not r["is_baseline"]))
gmd = {}
for e in emotions:
    candidates = sorted(set(r["layer"] for r in rows if not r["is_baseline"] and r["emotion"] == e))
    results = []
    for l in candidates:
        count, best_a = csv.score_layer(rows, e, l)
        print(f"    layer {l}: count={count} best_a={best_a}", flush=True)
        results.append((count, l, best_a, vectors[l, ei_of[e]]))
    cnt, l, best_a, md = max(results, key=lambda r: (r[0], -r[1]))
    if cnt > 0: gmd[e] = (l, md.clone(), float(best_a))
    print(f"{e} -> {('kept layer ' + str(l) + f' (count={cnt})') if cnt > 0 else 'DROPPED'}", flush=True)

torch.save(gmd, os.path.join(csv.DATA, "global_mean_diffs.pt"))
print("saved global_mean_diffs.pt:", {e: (gmd[e][0], round(gmd[e][2], 3)) for e in gmd})
print("dropped:", [e for e in emotions if e not in gmd])
