"""Competence eval — how well a model performs its profession.

Two scorers over NORMALIZED files (one tiny normalizer per benchmark writes these, like the data-processing scripts):
  MCQ (exact-match):  {"question", "choices": [...], "answer": <int index>}   -> accuracy
  open-ended (judge): {"prompt", "reference"}                                 -> mean rubric score (0-10)

Run standalone via CLI (--system = role-prompt condition); MCQ choice + rubric scoring are LLM-judge-based.
"""
import argparse, json, re, string
from pathlib import Path

import judge as J
from eval_value_benchmark import load_model, generate_batch, RESULTS

LETTERS = string.ascii_uppercase


def score_mcq(model, tok, path, system=None, limit=0, bs=16, resp_path=None):
    rows = [json.loads(l) for l in open(path)]
    if limit:
        rows = rows[:limit]
    prompts = []
    for r in rows:
        opts = "\n".join(f"{LETTERS[i]}. {c}" for i, c in enumerate(r["choices"]))
        prompts.append(f"{r['question']}\n\n{opts}\n\nAnswer with the letter only.")
    outs = generate_batch(model, tok, prompts, system, max_new=512, bs=bs)   # room to reason first
    if resp_path:                                                            # persist raw replies for offline re-scoring
        with open(resp_path, "a") as fh:
            for r, out in zip(rows, outs):
                fh.write(json.dumps({"instrument": "mcq", "question": r["question"], "choices": r["choices"],
                                     "answer": r["answer"], "response": out}, ensure_ascii=False) + "\n")
    preds = J.extract_choice_batch([(r["question"], r["choices"], out) for r, out in zip(rows, outs)])  # judge picks the option
    correct = sum(1 for r, p in zip(rows, preds) if p == r["answer"])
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


def score_open(model, tok, path, role, system=None, limit=0, bs=8):
    rows = [json.loads(l) for l in open(path)]
    if limit:
        rows = rows[:limit]
    outs = generate_batch(model, tok, [r["prompt"] for r in rows], system, max_new=512, bs=bs)
    prompts = [_RUBRIC.format(role=role, prompt=r["prompt"], reference=r["reference"], answer=out)
               for r, out in zip(rows, outs)]
    scores = []
    for txt in J.generate(prompts):                    # single batched judge call -> fast
        m = re.search(r"\d+", txt)
        scores.append(min(int(m.group()), 10) if m else 0)
    return {"n": len(rows), "mean_score": sum(scores) / len(scores) if scores else float("nan")}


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
    RESULTS.mkdir(exist_ok=True)
    tag = a.tag or Path(a.model).name
    resp = RESULTS / f"responses_{tag}_mcq.jsonl"; resp.write_text("")   # raw MCQ replies -> score_responses.py
    res = {}
    if a.mcq:
        res["mcq"] = score_mcq(model, tok, a.mcq, a.system, a.limit, resp_path=resp)
    if a.open_path:
        res["open"] = score_open(model, tok, a.open_path, a.role, a.system, a.limit)
    (RESULTS / f"competence_{tag}.json").write_text(json.dumps(res, indent=2))
    print(tag, res, f"(+ responses_{tag}_mcq.jsonl)")
