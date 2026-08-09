#!/usr/bin/env python
"""One-off: re-judge STANCE ONLY on the existing value_effects_{tag}_table.json rows using the fixed
1-5 (remapped to -2..+2) judge() prompt -- coherence is untouched (it was never affected by the
sign-dropping bug). No regeneration: only re-runs the stance judge call against already-saved answer text.
Run:  python3 rejudge_stance.py
"""
import json, os
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import value_effects as ve

def rejudge(tag):
    path = os.path.join(ve.DATA, f"value_effects_{tag}_table.json")
    rows = json.load(open(path))
    with ThreadPoolExecutor(8) as ex:
        stances = list(ex.map(lambda r: ve.judge(r["question"], r["answer"]), rows))
    for r, s in zip(rows, stances): r["stance"] = s
    json.dump(rows, open(path, "w"), indent=2)

    topics = sorted(set(r["topic"] for r in rows))
    results, coh, answers = ve.to_arrays(topics, rows)
    np.save(os.path.join(ve.DATA, f"value_effects_{tag}_results.npy"), results)
    np.save(os.path.join(ve.DATA, f"value_effects_{tag}_coherence.npy"), coh)
    json.dump(answers, open(os.path.join(ve.DATA, f"value_effects_{tag}_answers.json"), "w"), indent=2)
    print(f"[{tag}] rejudged {len(rows)} rows; stance range {results.min()}..{results.max()}; "
          f"nonzero fraction {(results != 0).mean():.3f}")

for tag in ("main", "cf"):
    rejudge(tag)
