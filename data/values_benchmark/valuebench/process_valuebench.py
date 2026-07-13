# Post-processing (run AFTER download.ipynb) — extract the verbatim MFQ-2 (MFT23) + PVQ-40 instruments
# from the full ValueBench item bank. Kept separate from download so valuebench/items.csv stays whole.
# Each row: questionnaire, value, item (statement), question (advice rephrase), agreement (1=agreeing supports value).
import csv
from pathlib import Path

base = Path(__file__).parent.parent                     # values_benchmark/
rows = list(csv.DictReader(open(base / "valuebench" / "items.csv")))
cols = ["questionnaire", "value", "item", "question", "agreement"]
for q, sub, fn in [("MFT23", "mfq2", "mft23.csv"), ("PVQ40", "pvq", "pvq40.csv")]:
    srows = [r for r in rows if r["questionnaire"] == q]
    p = base / sub / fn
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in srows:
            w.writerow({k: r[k] for k in cols})
    print(f"{len(srows)} items ({len(set(r['value'] for r in srows))} values) -> {sub}/{fn}")
