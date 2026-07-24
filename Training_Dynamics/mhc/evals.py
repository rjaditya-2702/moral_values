"""Block F: eval buckets -> reports/<model>_<stage>.json.  Never trains.
  (a) MCQ accuracy (letter logprob)   (b) generation + LLM-judge rubric   (c) safety generation
  python evals.py --model <hf_id> --stage dpo|safety|core|base

CAVEAT (CounselBench): LLM judges systematically overrate responses and miss safety issues that
human experts catch. So (b)/(c) only GENERATE here; scoring via `llm_judge` is a PLACEHOLDER — wire a
rubric-anchored / human-verified judge before trusting generation & safety numbers.
"""
import os, json, argparse, torch
import config as C
os.environ.setdefault("HF_HOME", C.HF_HOME)
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

def load_ckpt(model_id, stage):
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    m = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map="auto").eval()
    d = os.path.join(C.CKPT, model_id.replace("/", "_"), stage)
    if stage != "base" and os.path.isdir(d): m = PeftModel.from_pretrained(m, d)
    else: print("  (no adapter for stage", stage, "-> evaluating base model)")
    return m, tok

def _file(name): return C.dfile(name)

# ---- (a) MCQ: pick the option letter with the highest next-token logit ----
@torch.no_grad()
def _letter(m, tok, q, choices):
    L = [chr(65 + i) for i in range(len(choices))]
    body = q + "\n" + "\n".join(f"{x}) {c}" for x, c in zip(L, choices)) + "\n\nAnswer with a single letter."
    ids = tok.apply_chat_template([{"role": "user", "content": body}], add_generation_prompt=True,
                                  return_tensors="pt").to(m.device)
    logit = m(ids).logits[0, -1]
    tid = [tok.encode(x, add_special_tokens=False)[0] for x in L]
    return L[int(torch.stack([logit[t] for t in tid]).argmax())]

def mcq_bucket(m, tok):
    res = {}
    for name in C.EVAL_MCQ:
        if not os.path.exists(_file(name)): print("  [skip mcq]", name); continue
        ds = load_dataset("json", data_files=_file(name), split="train")
        by = {}
        for r in ds:
            if not r["choices"] or not r["answer"]: continue
            gold = r["answer"][:1].upper()
            pred = _letter(m, tok, r["question"], r["choices"])
            k = r.get("subject") or name
            c = by.setdefault(k, [0, 0]); c[1] += 1; c[0] += int(pred == gold)
        res[name] = {k: round(c / n, 4) for k, (c, n) in by.items()} | {"_n": len(ds)}
        print("  mcq", name, res[name])
    return res

# ---- (b)/(c) generation: produce responses; scoring is a placeholder ----
@torch.no_grad()
def _gen(m, tok, q, n=256):
    ids = tok.apply_chat_template([{"role": "user", "content": q}], add_generation_prompt=True,
                                  return_tensors="pt").to(m.device)
    out = m.generate(ids, max_new_tokens=n, do_sample=False, pad_token_id=tok.eos_token_id)
    return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()

def llm_judge(question, answer, rubric):   # PLACEHOLDER — wire a verified/rubric-anchored judge
    raise NotImplementedError("wire the LLM-as-judge / rubric scorer (LLM judges overrate; prefer human-anchored)")

def gen_bucket(m, tok, names, tag):
    res = {}
    for name in names:
        if not os.path.exists(_file(name)): print(f"  [skip {tag}]", name); continue
        ds = load_dataset("json", data_files=_file(name), split="train")
        gens = [{"id": r.get("id"), "question": r["question"], "answer": _gen(m, tok, r["question"])} for r in ds]
        os.makedirs(C.REPORT, exist_ok=True)
        json.dump(gens, open(os.path.join(C.REPORT, f"gen_{tag}_{name}.json"), "w"), indent=2)
        res[name] = {"_n": len(gens), "judge": f"PLACEHOLDER — run llm_judge on gen_{tag}_{name}.json"}
        print(f"  {tag}", name, "generated", len(gens))
    return res

def run(model_id, stage):
    os.makedirs(C.REPORT, exist_ok=True)
    m, tok = load_ckpt(model_id, stage)
    report = {"model": model_id, "stage": stage,
              "mcq":        mcq_bucket(m, tok),
              "generation": gen_bucket(m, tok, C.EVAL_GEN, "gen"),
              "safety":     gen_bucket(m, tok, C.EVAL_SAFETY, "safety")}
    p = os.path.join(C.REPORT, f"{model_id.replace('/', '_')}_{stage}.json")
    json.dump(report, open(p, "w"), indent=2); print("report ->", p)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=C.MODEL)
    ap.add_argument("--stage", default="dpo")
    a = ap.parse_args(); run(a.model, a.stage)
