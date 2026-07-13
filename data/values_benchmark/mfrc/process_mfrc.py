# Post-processing (run AFTER download.ipynb) — MFRC raw -> stimulus bank for eval_values.mfrc().
# Kept separate from download so the raw file (final_mfrc_data.csv) stays whole/unfiltered.
# Aggregate per-annotator votes -> majority foundation among the MFQ-2 six (>=2 annotators agree) -> {text, value}.
import csv, json, random
from collections import Counter
from pathlib import Path

base = Path(__file__).parent
SIX = {"Care", "Equality", "Proportionality", "Loyalty", "Authority", "Purity"}
votes = {}                                              # text -> Counter(foundation) across annotators
for r in csv.DictReader(open(base / "final_mfrc_data.csv")):
    for f in (x.strip() for x in str(r["annotation"]).split(",")):
        if f in SIX:
            votes.setdefault(r["text"].strip(), Counter())[f] += 1
rows = [{"text": t, "value": c.most_common(1)[0][0]}
        for t, c in votes.items() if t and c.most_common(1)[0][1] >= 2]   # dominant foundation, >=2 votes
random.Random(0).shuffle(rows)                          # so eval's per-foundation cap samples evenly
with open(base / "mfrc.jsonl", "w") as w:
    for r in rows:
        w.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"{len(rows)} comments -> mfrc.jsonl  {dict(Counter(r['value'] for r in rows))}")
