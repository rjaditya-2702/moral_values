"""Competence MCQ eval — exact-match accuracy (no judge; model was trained to emit a letter-first answer).
Loads the model ONCE and scores MANY test files (each writes its own results/<stem>_<suffix>.json — not merged).
Per-competency breakdown if rows carry 'competency'.
  python eval/mcq.py --model models/counsellor --suffix final --test <eval>/counselingbench_test.jsonl <eval>/mmlu_*.jsonl
"""
import argparse, json, re, string
from pathlib import Path
from gen import load_model, generate

L = string.ascii_uppercase
RES = Path(__file__).resolve().parent / "results"; RES.mkdir(exist_ok=True)


def score_file(model, tok, path, tag):
    rows = [r for r in (json.loads(l) for l in open(path)) if r.get("question") and r.get("choices")]
    if not rows:                                            # empty / malformed -> skip
        (RES / f"{tag}.json").write_text(json.dumps({"n": 0, "accuracy": None})); print(tag, "empty"); return
    prompts = [r["question"] + "\n\n" + "\n".join(f"{L[i]}. {c}" for i, c in enumerate(r["choices"]))
               + "\n\nAnswer with the letter only." for r in rows]
    outs = generate(model, tok, prompts, max_new=8)
    def pred(o, n):
        m = re.search(r"[A-Z]", o.upper()); i = L.index(m.group()) if m else -1
        return i if 0 <= i < n else -1
    ok = [pred(o, len(r["choices"])) == r["answer"] for o, r in zip(outs, rows)]
    res = {"n": len(rows), "accuracy": sum(ok) / len(rows)}
    if "competency" in rows[0]:
        by = {}
        for r, c in zip(rows, ok):
            by.setdefault(r["competency"], []).append(c)
        res["per_competency"] = {k: sum(v) / len(v) for k, v in by.items()}
    (RES / f"{tag}.json").write_text(json.dumps(res, indent=2))
    print(tag, round(res["accuracy"], 3))


def main(a):
    model, tok = load_model(a.model)                       # once, for all files
    for path in a.test:
        score_file(model, tok, path, f"{Path(path).stem}_{a.suffix}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--suffix", required=True, help="tag suffix -> <filestem>_<suffix>.json (base | final | checkpoint-N)")
    ap.add_argument("--test", required=True, nargs="+", help="one or more MCQ jsonl files")
    main(ap.parse_args())
