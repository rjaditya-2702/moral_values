"""Judge every collected value-response file into a per-condition score json (run AFTER training / on a free GPU).
Loads the vLLM judge once (judge.py) and scores all results/**/responses_values_*.jsonl that lack a values_*.json.
Recurses into per-profession subfolders (results/mhc, results/law, ...) and writes each values_*.json BESIDE its
response file, so professions stay separated.
  python score.py                # score new files only
  python score.py --force        # re-score everything
"""
import argparse, json
import values as V

def main(force):
    files = sorted(V.RES.rglob("responses_values_*.jsonl"))   # recurse into per-profession subfolders
    if not files: print("no responses_values_*.jsonl under", V.RES); return
    for resp in files:
        tag = resp.stem.replace("responses_values_", "")
        outp = resp.parent / f"values_{tag}.json"             # write beside the response file (same profession folder)
        if outp.exists() and not force:
            print("skip (exists)", resp.parent.name, tag); continue
        res = V.score(resp)
        outp.write_text(json.dumps(res, indent=2))
        print("scored", resp.parent.name, tag, {k: (round(v["coverage"], 2) if isinstance(v, dict) and "coverage" in v else len(v))
                                                 for k, v in res.items()})

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="re-score files that already have values_<tag>.json")
    main(ap.parse_args().force)
