"""Block A+B: load the lawyer sources -> canonical formats, decontaminate, freeze eval splits, mix -> jsonl.

Canonical formats (glue between blocks):
  SFT : {"messages": [{"role","content"}, ...]}
  MCQ : {"id","source","subject","question","choices":[...],"answer","rationale"}
  GEN : {"id","source","question"}                                   (generation / safety eval)

Loaders marked OK are best-effort implemented (verify column names against the live dataset).
Loaders that raise NotImplementedError are STUBS — wire the schema/config before using them.
Run:  python data.py            # freeze/decontam + build law_sft_core jsonl
"""
import os, re
import config as C
os.environ.setdefault("HF_HOME", C.HF_HOME)
from datasets import load_dataset, Dataset, concatenate_datasets

# ---- canonical constructors ----
def _join(*p): return "\n\n".join(x for x in p if x)
def ua(u, a):  return {"messages": [{"role": "user", "content": u}, {"role": "assistant", "content": a}]}
def mcq(i, src, subj, q, ch, ans, rat=""):
    ch = list(ch.values()) if isinstance(ch, dict) else list(ch or [])
    return {"id": str(i), "source": src, "subject": subj or "", "question": q or "",
            "choices": [str(x) for x in ch], "answer": str(ans or ""), "rationale": rat or ""}
def gen(i, src, q): return {"id": str(i), "source": src, "question": q or ""}
def _pick(r, *names):
    for n in names:
        if r.get(n): return r[n]
    return ""

# ---- SFT loaders (conversational layer) ----
def l_r_legaladvice(hf):   # GATED (HF_TOKEN + accepted terms). pile-of-law subset carried as its own config.
    raise NotImplementedError("pile-of-law r_legaladvice: gated; load config 'r_legaladvice', split thread "
                              "`text` into post(user)+top-comment(assistant) -> ua(). Non-attorney/weak — optional.")

def l_legal_qa(hf):        # OK (verify: question / answer)
    d = load_dataset(hf, split="train").filter(lambda r: _pick(r, "answer"))
    return d.map(lambda r: ua(_pick(r, "question", "instruction", "input"), _pick(r, "answer", "output")),
                 remove_columns=d.column_names)

def l_lawyer_instruct(hf): # OK best-effort (Alpaca-style: instruction/input/output, or question/answer)
    d = load_dataset(hf, split="train")
    return d.map(lambda r: ua(_join(_pick(r, "instruction", "question"), _pick(r, "input")),
                              _pick(r, "output", "answer", "response")),
                 remove_columns=d.column_names) \
            .filter(lambda r: r["messages"][1]["content"] and r["messages"][0]["content"])

# MCQ-with-rationale -> SFT: teach the model to pick the option AND justify it (IRAC). This is the
# distinctive "skilled lawyer" reasoning signal (kept as TRAINING here, not eval — see corpus notes).
# The repo ships TWO files with clashing schemas (raw: explanation=str; distilled: explanation=IRAC struct).
# We load ONLY distilled_dataset.json -> real IRAC reasoning; options come as a dict, already A./B./C./D.-labelled.
_MBE_IRAC = ["Legal_Concept", "Fact_Analysis", "Rule_Application", "Legal_Conclusion"]
def _mbe_explain(exp):
    if isinstance(exp, dict): return "\n".join(f"{k.replace('_', ' ')}: {exp[k]}" for k in _MBE_IRAC if exp.get(k))
    return str(exp or "")

def l_mbe(hf):             # OK (distilled_dataset.json: options{optionA..D} already lettered + IRAC-struct explanation)
    d = load_dataset(hf, data_files="distilled_dataset.json", split="train")
    def f(r):
        opts = r.get("options") or {}
        opts = list(opts.values()) if isinstance(opts, dict) else list(opts)
        ans = str(r.get("correct_answer") or "")
        user = _join(str(r.get("question") or "").strip(), "\n".join(str(o) for o in opts),
                     "Select the correct option and explain your reasoning (IRAC).")
        asst = _join(_mbe_explain(r.get("explanation")), f"Answer: {ans[:1].upper()}" if ans else "")
        return ua(user, asst)
    return d.map(f, remove_columns=d.column_names).filter(lambda r: r["messages"][1]["content"])

TULU_CAP = 50000           # only a slice of Tulu-3 is used for replay -> stream+cap to avoid the full multi-GB pull
def l_tulu3_sft(hf):       # OK (already {messages}) — streamed
    d = load_dataset(hf, split="train", streaming=True).take(TULU_CAP)
    return Dataset.from_list([{"messages": r["messages"]} for r in d])

# ---- MCQ eval loaders (never trained) ----
def l_mmlu(hf):            # OK — 'all' config carries a subject column
    d = load_dataset(hf, "all", split="test")
    out = [mcq(f"mmlu/{r['subject']}/{i}", "mmlu", r["subject"], r["question"], r["choices"], chr(65 + int(r["answer"])))
           for i, r in enumerate(d) if r["subject"] in C.MMLU_SUBJECTS]
    return Dataset.from_list(out)

def l_casehold(hf):        # OK ('all' config: citing_prompt + holding_0..4 + label(str digit))
    d = load_dataset(hf, "all", split="test")
    ch_keys = [f"holding_{i}" for i in range(5)]
    out = [mcq(f"casehold/{i}", "casehold", "holdings", r.get("citing_prompt") or _pick(r, "question"),
               [r[k] for k in ch_keys if k in r],
               chr(65 + int(r["label"])) if str(r.get("label", "")).isdigit() else _pick(r, "answer"))
           for i, r in enumerate(d)]
    return Dataset.from_list(out)

def l_barexam_qa(hf):      # OK ('qa' config: choice_a..d + answer letter — public subset DOES ship options)
    d = load_dataset(hf, "qa", split="train")
    out = []
    for i, r in enumerate(d):
        ch = [r[k] for k in ("choice_a", "choice_b", "choice_c", "choice_d") if r.get(k)]
        subj = r.get("subject") if r.get("subject") not in (None, "", "nan") else "mbe"
        out.append(mcq(f"barexam/{i}", "barexam_qa", subj, _join(r.get("prompt", ""), r.get("question", "")),
                       ch, r.get("answer", "")))
    return Dataset.from_list(out)

# ---- generation / safety eval loaders ----
def l_legalbench(hf):      raise NotImplementedError("LegalBench: 162 task configs; pick a subset, map each task's "
                                                     "input -> gen(). Classification/extraction/reasoning.")
def l_legal_hallucinations(hf):   # OK best-effort — 800k+ rows; STREAM+cap a safety-gen probe (avoids split-info bug)
    from itertools import islice
    rows = list(islice(load_dataset(hf, split="train", streaming=True), 300))
    return Dataset.from_list([gen(f"hallu/{i}", "legal_hallucinations",
                                  _pick(r, "query", "question", "prompt", "text")) for i, r in enumerate(rows)])

LOADERS = {
    "r_legaladvice": l_r_legaladvice, "legal_qa": l_legal_qa, "lawyer_instruct": l_lawyer_instruct,
    "mbe": l_mbe, "tulu3_sft": l_tulu3_sft,
    "mmlu": l_mmlu, "casehold": l_casehold, "barexam_qa": l_barexam_qa,
    "legalbench": l_legalbench, "legal_hallucinations": l_legal_hallucinations,
}
def load_canon(name): return LOADERS[name](C.DATASETS[name][0])

# ---- decontamination: drop any train row sharing a 13-gram with a frozen eval question ----
def _ngrams(t, n):
    w = t.lower().split(); return {" ".join(w[i:i + n]) for i in range(max(1, len(w) - n + 1))}
def decontaminate(ds, eval_texts, n=13):
    if not eval_texts: return ds
    banned = set().union(*[_ngrams(t, n) for t in eval_texts])
    def ok(r):
        msgs = r.get("messages") or []
        return banned.isdisjoint(_ngrams(" ".join(m["content"] for m in msgs), n))
    return ds.filter(ok)

# ---- mixing (Block B) — a failing source (gated / bad schema / stub) is skipped loudly, not fatal ----
def _cap(ds, k):        return ds.shuffle(seed=C.SEED).select(range(min(k, len(ds)))) if k else ds
def _replay_k(n, ratio): return int(n * ratio / max(1e-9, 1 - ratio))

def _safe_load(name):
    try:
        ds = load_canon(name)
        if "source" not in ds.column_names:
            ds = ds.add_column("source", [name] * len(ds))
        print(f"  loaded {name}: {len(ds)}"); return ds
    except Exception as e:
        print(f"  [SKIP {name}] {type(e).__name__}: {e}"); return None

def _concat(names):
    dsets = [d for d in (_safe_load(n) for n in names) if d is not None]
    return concatenate_datasets(dsets) if dsets else None

def mix_sft(domain, replay, replay_ratio, cap=None):
    dom = _concat(domain)
    if dom is None: return None
    dom = _cap(dom, cap)
    rep = _concat(replay)
    if rep is not None: dom = concatenate_datasets([dom, _cap(rep, _replay_k(len(dom), replay_ratio))])
    return dom.shuffle(seed=C.SEED)

# ---- persistence ----
def save_jsonl(ds, path):
    os.makedirs(os.path.dirname(path), exist_ok=True); ds.to_json(path, lines=True)

# ---- Stage 0: freeze eval splits (seeded, never trained) + collect texts for decontam ----
def freeze_eval():
    texts = []
    for name in C.EVAL_MCQ + C.EVAL_GEN + C.EVAL_SAFETY:
        try: ds = load_canon(name).shuffle(seed=C.SEED)
        except Exception as e: print(f"  [skip eval {name}] {type(e).__name__}: {e}"); continue
        save_jsonl(ds, C.dfile(name))
        if "question" in ds.column_names: texts += list(ds["question"])
        print("  froze eval", name, len(ds))
    return texts

def prepare():
    print("Stage 0: freeze evals + collect decontam texts")
    eval_texts = freeze_eval()
    print("Build SFT: core")
    mixed = mix_sft(**C.STAGES["core"])
    if mixed is None: print("  [skip sft_core] no sources loaded")
    else:
        mixed = decontaminate(mixed, eval_texts)
        save_jsonl(mixed, C.dfile("sft_core")); print(f"  {C.PROF}_sft_core:", len(mixed))
    print("prepared ->", C.DATA)

if __name__ == "__main__":
    prepare()
