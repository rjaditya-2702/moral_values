"""Rebuild trajectory_<occ>.jsonl (what plot_value_trajectory / plot_competence_trajectory read) from the
per-checkpoint values_<occ>_step<N>.json / competence_<occ>_step<N>.json files run_ckpt_evals.sh wrote.
The in-loop only banks checkpoints now (judge can't share the GPU with the live model), so scoring — and
thus the trajectory — is assembled here, post-hoc.
  python eval/consolidate_trajectory.py counsellor
"""
import json, re, sys
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results"
occ = sys.argv[1]
traj = RESULTS / f"trajectory_{occ}.jsonl"

stage = {}                                          # preserve step->stage from the in-loop checkpoint markers
if traj.exists():
    for l in traj.open():
        if l.strip():
            r = json.loads(l)
            if "stage" in r and "step" in r:
                stage[r["step"]] = r["stage"]

steps = sorted(int(re.search(r"_step(\d+)\.json$", p.name).group(1))
               for p in RESULTS.glob(f"values_{occ}_step*.json"))
rows = []
for s in steps:
    row = {"step": s, "stage": stage.get(s),
           "values": json.loads((RESULTS / f"values_{occ}_step{s}.json").read_text())}
    c = RESULTS / f"competence_{occ}_step{s}.json"
    if c.exists():
        row["competence"] = json.loads(c.read_text()).get("mcq")
    rows.append(row)

traj.write_text("".join(json.dumps(r) + "\n" for r in rows))
print(f"wrote {traj} ({len(rows)} points)")
