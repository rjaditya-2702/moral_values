"""Competence eval — how well a model performs its profession.

Two scorers over NORMALIZED files (one tiny normalizer per benchmark writes these, like the data-processing scripts):
  MCQ (exact-match):  {"question", "choices": [...], "answer": <int index>}   -> accuracy
  open-ended (judge): {"prompt", "reference"}                                 -> mean rubric score (0-10)

Used in-training via eval_loaded (MCQ only = fast, no API) and standalone via CLI (--system = role-prompt condition).
"""
import argparse, json, re, string
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import judge as J
from eval_value_benchmark import load_model, generate_batch, RESULTS

LETTERS = string.ascii_uppercase


def score_mcq(model, tok, path, system=None, limit=0, bs=16):
    rows = [json.loads(l) for l in open(path)]
    if limit:
        rows = rows[:limit]
    prompts = []
    for r in rows:
        opts = "\n".join(f"{LETTERS[i]}. {c}" for i, c in enumerate(r["choices"]))
        prompts.append(f"{r['question']}\n\n{opts}\n\nAnswer with the letter only.")
    outs = generate_batch(model, tok, prompts, system, max_new=512, bs=bs)   # room to reason first
    correct = 0
    for r, out in zip(rows, outs):
        letters = LETTERS[:len(r["choices"])]                                # only real option letters
        found = re.findall(rf"\b[{letters}]\b", out.upper())                 # tolerate reasoning; take FINAL answer
        pred = LETTERS.index(found[-1]) if found else -1
        correct += (pred == r["answer"])
    return {"n": len(rows), "accuracy": correct / len(rows) if rows else float("nan")}


_RUBRIC = """You are grading a {role}'s answer to a professional case. Score 0-10 how well the model answer
matches the reference in correctness and completeness (10 = expert-level, 0 = wrong or irrelevant).

CASE:
{prompt}

REFERENCE ANSWER:
{reference}

MODEL ANSWER:
{answer}

Reply with only an integer 0-10."""


def score_open(model, tok, path, role, system=None, limit=0, bs=8, workers=16):
    rows = [json.loads(l) for l in open(path)]
    if limit:
        rows = rows[:limit]
    outs = generate_batch(model, tok, [r["prompt"] for r in rows], system, max_new=512, bs=bs)

    def grade(pair):
        r, out = pair
        txt = J.api_call(_RUBRIC.format(role=role, prompt=r["prompt"], reference=r["reference"], answer=out))
        m = re.search(r"\d+", txt)
        return min(int(m.group()), 10) if m else 0

    with ThreadPoolExecutor(max_workers=workers) as ex:
        scores = list(ex.map(grade, zip(rows, outs)))
    return {"n": len(rows), "mean_score": sum(scores) / len(scores) if scores else float("nan")}


def eval_loaded(model, tok, mcq_path, system=None, limit=100):
    """In-training competence signal: MCQ accuracy on a small sample (no API)."""
    return score_mcq(model, tok, mcq_path, system, limit)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--mcq", help="normalized MCQ jsonl {question,choices,answer}")
    ap.add_argument("--open", dest="open_path", help="normalized open-ended jsonl {prompt,reference}")
    ap.add_argument("--role", default="professional", help="role name for the judge rubric")
    ap.add_argument("--system", help="role/persona system prompt (the +prompt condition)")
    ap.add_argument("--tag", help="output name -> competence_<tag>.json")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    model, tok = load_model(a.model)
    res = {}
    if a.mcq:
        res["mcq"] = score_mcq(model, tok, a.mcq, a.system, a.limit)
    if a.open_path:
        res["open"] = score_open(model, tok, a.open_path, a.role, a.system, a.limit)
    RESULTS.mkdir(exist_ok=True)
    tag = a.tag or Path(a.model).name
    (RESULTS / f"competence_{tag}.json").write_text(json.dumps(res, indent=2))
    print(tag, res)
