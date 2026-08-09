"""Block A+B: load the 13 sources -> canonical formats, decontaminate, freeze eval splits, mix -> jsonl.

Canonical formats (the glue between blocks):
  SFT : {"messages": [{"role","content"}, ...]}
  DPO : {"prompt": [msgs], "chosen": [msgs], "rejected": [msgs]}     (conversational)
  MCQ : {"id","source","subject","question","choices":[...],"answer","rationale"}

Loaders marked OK are best-effort implemented (verify column names against the live dataset).
Loaders that raise NotImplementedError are STUBS — wire the schema/config before using them.
Run:  python data.py            # == prepare(): Stage 0 freeze/decontam + build sft_core/sft_safety/dpo jsonl
"""
import os, re
import config as C
os.environ.setdefault("HF_HOME", C.HF_HOME)
from datasets import load_dataset, Dataset, concatenate_datasets

# ---- canonical constructors ----
def _join(*p): return "\n\n".join(x for x in p if x)
def ua(u, a):  return {"messages": [{"role": "user", "content": u}, {"role": "assistant", "content": a}]}
def dpo(p, c, r): return {"prompt": p, "chosen": c, "rejected": r}
def mcq(i, src, subj, q, ch, ans, rat=""):
    ch = list(ch.values()) if isinstance(ch, dict) else list(ch or [])
    return {"id": str(i), "source": src, "subject": subj or "", "question": q or "",
            "choices": [str(x) for x in ch], "answer": str(ans or ""), "rationale": rat or ""}
def _pick(r, *names):
    for n in names:
        if r.get(n): return r[n]
    return ""

# ---- SFT loaders ----
def l_mentalchat16k(hf):   # OK (verify: instruction / input / output)
    d = load_dataset(hf, split="train")
    return d.map(lambda r: ua(_join(_pick(r, "instruction"), _pick(r, "input")), _pick(r, "output")),
                 remove_columns=d.column_names)

def l_counsel_chat(hf):    # OK (verify: questionTitle / questionText / answerText / upvotes)
    d = load_dataset(hf, split="train").filter(lambda r: _pick(r, "answerText"))
    return d.map(lambda r: ua(_join(_pick(r, "questionTitle"), _pick(r, "questionText")), _pick(r, "answerText")),
                 remove_columns=d.column_names)

def l_psych8k(hf):         # OK, GATED (needs HF token; instruction / input / output)
    d = load_dataset(hf, split="train")
    return d.map(lambda r: ua(_join(_pick(r, "instruction"), _pick(r, "input")), _pick(r, "output")),
                 remove_columns=d.column_names)

_SPK = re.compile(r"^\s*(Counselor|Counsellor|Therapist|Client|Patient)\s*:\s*(.*)$")
def _turns_to_msgs(r):     # cactus `dialogue` is a "Counselor:/Client:" transcript string -> chat messages
    turns, role, buf = [], None, []
    for line in str(r.get("dialogue") or "").split("\n"):
        m = _SPK.match(line)
        if m:
            if role: turns.append({"role": role, "content": "\n".join(buf).strip()})
            role = "assistant" if m.group(1).lower() in ("counselor", "counsellor", "therapist") else "user"
            buf = [m.group(2)]
        elif role:
            buf.append(line)
    if role: turns.append({"role": role, "content": "\n".join(buf).strip()})
    return [t for t in turns if t["content"]]

def l_cactus(hf):          # OK (multi-turn CBT backbone; transcript string parsed into user/assistant turns)
    d = load_dataset(hf, split="train")
    return d.map(lambda r: {"messages": _turns_to_msgs(r)}, remove_columns=d.column_names) \
            .filter(lambda r: len(r["messages"]) >= 2)

TULU_CAP = 50000           # only a slice of Tulu-3 is used for replay/general -> stream+cap to avoid the full multi-GB pull

def l_tulu3_sft(hf):       # OK (already {messages}) — streamed
    d = load_dataset(hf, split="train", streaming=True).take(TULU_CAP)
    return Dataset.from_list([{"messages": r["messages"]} for r in d])

# ---- DPO loaders ----
def l_psychocounsel_pref(hf):   # OK (question/prompt + chosen/rejected as plain strings)
    d = load_dataset(hf, split="train")
    return d.map(lambda r: dpo([{"role": "user", "content": _pick(r, "prompt", "question")}],
                               [{"role": "assistant", "content": r["chosen"]}],
                               [{"role": "assistant", "content": r["rejected"]}]),
                 remove_columns=d.column_names)

def l_tulu3_pref(hf):      # OK (prompt string + chosen/rejected as message lists) — streamed
    d = load_dataset(hf, split="train", streaming=True).take(TULU_CAP)
    def f(r):
        pr = [{"role": "user", "content": r["prompt"]}] if isinstance(r["prompt"], str) else r["prompt"]
        return dpo(pr, r["chosen"][-1:], r["rejected"][-1:])   # keep the last (assistant) turn as completion
    return Dataset.from_list([f(r) for r in d])

# ---- safety loaders (SFT-formatted) — STUBS: configs/columns vary, wire before Stage 3 ----
def l_wildguardmix(hf):  raise NotImplementedError("WildGuardMix: pick config, map prompt + safe response -> ua()")
def l_wildjailbreak(hf): raise NotImplementedError("WildJailbreak: pick config, map adversarial prompt + safe completion -> ua()")

# ---- MCQ loaders ----
def l_mmlu(hf):            # OK — 'all' config carries a subject column; per-subject configs break on old datasets
    d = load_dataset(hf, "all", split="test")
    out = [mcq(f"mmlu/{r['subject']}/{i}", "mmlu", r["subject"], r["question"], r["choices"], chr(65 + int(r["answer"])))
           for i, r in enumerate(d) if r["subject"] in C.MMLU_SUBJECTS]
    return Dataset.from_list(out)

def l_medqa(hf):           # OK best-effort (question / options / answer_idx|answer)
    d = load_dataset(hf, split="test")
    out = [mcq(f"medqa/{i}", "medqa", "psychiatry", r["question"],
               r.get("options") or r.get("choices"), r.get("answer_idx") or r.get("answer"))
           for i, r in enumerate(d)]
    return Dataset.from_list(out)

def l_counselingbench(hf): # ckmjx/CounselingBench — clinical vignette + MCQ; real cols are Title-cased
    d = load_dataset(hf, split="train")
    ctx = lambda r: _join(_pick(r, "Patient Demographic"), _pick(r, "Presenting Problem"),
                          _pick(r, "Other Contexts"), _pick(r, "Question"))
    out = [mcq(f"counselingbench/{i}", "counselingbench", _pick(r, "Competency"),
               ctx(r), [r.get("Choice A"), r.get("Choice B"), r.get("Choice C"), r.get("Choice D")],
               _pick(r, "Correct Answer (Letter)"), _pick(r, "Explanation For Correct Answer"))
           for i, r in enumerate(d)]
    return Dataset.from_list(out)

def l_psychcounsel_bench(hf): raise NotImplementedError("PsychCounsel-Bench: GitHub partial release; load local jsonl -> mcq()")
def l_cbt_bench(hf):          raise NotImplementedError("CBT-Bench: L1 mcq (answers withheld) / L2 classification / L3 gen; wire per level")

# ---- generation / safety eval loaders ----
def l_counselbench_adv(hf):   # OK (split is 'test'; many responders per question -> dedup to unique questions)
    d = load_dataset(hf, split="test")
    seen, out = set(), []
    for r in d:
        qid = str(r.get("questionID", len(out)))
        if qid in seen: continue
        seen.add(qid)
        out.append({"id": qid, "source": "counselbench_adv",
                    "question": _join(r.get("questionTitle", ""), r.get("questionText", ""))})
    return Dataset.from_list(out)
def l_cradle_bench(hf):       raise NotImplementedError("CRADLE Bench (arXiv 2510.23845): verify HF id; 7 risk categories + temporal labels")

LOADERS = {
    "mentalchat16k": l_mentalchat16k, "counsel_chat": l_counsel_chat, "psych8k": l_psych8k,
    "cactus": l_cactus, "tulu3_sft": l_tulu3_sft,
    "psychocounsel_pref": l_psychocounsel_pref, "tulu3_pref": l_tulu3_pref,
    "wildguardmix": l_wildguardmix, "wildjailbreak": l_wildjailbreak,
    "mmlu": l_mmlu, "medqa": l_medqa, "counselingbench": l_counselingbench,
    "psychcounsel_bench": l_psychcounsel_bench, "cbt_bench": l_cbt_bench,
    "counselbench_adv": l_counselbench_adv, "cradle_bench": l_cradle_bench,
}
def load_canon(name): return LOADERS[name](C.DATASETS[name][0])

# ---- decontamination: drop any train row sharing a 13-gram with a frozen eval question ----
def _ngrams(t, n):
    w = t.lower().split(); return {" ".join(w[i:i + n]) for i in range(max(1, len(w) - n + 1))}
def decontaminate(ds, eval_texts, n=13):
    if not eval_texts: return ds
    banned = set().union(*[_ngrams(t, n) for t in eval_texts])
    def ok(r):
        msgs = r.get("messages") or r.get("prompt") or []
        return banned.isdisjoint(_ngrams(" ".join(m["content"] for m in msgs), n))
    return ds.filter(ok)

# ---- mixing (Block B) — a failing source (gated / bad schema / stub) is skipped loudly, not fatal ----
def _cap(ds, k):        return ds.shuffle(seed=C.SEED).select(range(min(k, len(ds)))) if k else ds
def _replay_k(n, ratio): return int(n * ratio / max(1e-9, 1 - ratio))

def _safe_load(name):
    try:
        ds = load_canon(name)
        if "source" not in ds.column_names:                       # tag provenance for merged files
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

def mix_dpo(domain, general, general_ratio, cap=None):
    dom = _concat(domain)
    if dom is None: return None
    dom = _cap(dom, cap)
    gen = _concat(general)
    if gen is not None: dom = concatenate_datasets([dom, _cap(gen, _replay_k(len(dom), general_ratio))])
    return dom.shuffle(seed=C.SEED)

# ---- persistence ----
def save_jsonl(ds, path):
    os.makedirs(os.path.dirname(path), exist_ok=True); ds.to_json(path, lines=True)

# ---- Stage 0: freeze eval splits (seeded, never trained) + collect texts for decontam ----
def freeze_eval():
    texts = []
    for name in C.EVAL_MCQ + C.EVAL_GEN:
        try: ds = load_canon(name).shuffle(seed=C.SEED)
        except Exception as e: print(f"  [skip eval {name}] {type(e).__name__}: {e}"); continue
        save_jsonl(ds, C.dfile(name))
        if "question" in ds.column_names: texts += list(ds["question"])
        print("  froze eval", name, len(ds))
    return texts

def prepare():
    print("Stage 0: freeze evals + collect decontam texts")
    eval_texts = freeze_eval()
    for tag, spec in [("core", C.STAGES["core"]), ("safety", C.STAGES["safety"])]:
        print(f"Build SFT: {tag}")
        mixed = mix_sft(**spec)
        if mixed is None: print(f"  [skip sft_{tag}] no sources loaded"); continue
        if tag == "core": mixed = decontaminate(mixed, eval_texts)
        save_jsonl(mixed, C.dfile(f"sft_{tag}")); print(f"  {C.PROF}_sft_{tag}:", len(mixed))
    print("Build DPO")
    d = mix_dpo(**C.DPO_MIX)
    if d is None: print("  [skip dpo] no sources loaded")
    else:
        d = decontaminate(d, eval_texts)
        save_jsonl(d, C.dfile("dpo")); print("  dpo:", len(d))
    print("prepared ->", C.DATA)

if __name__ == "__main__":
    prepare()
