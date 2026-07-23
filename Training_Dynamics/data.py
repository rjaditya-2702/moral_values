"""Build counsellor SFT train + held-out test sets.  Run on the pod (Psych8k gated: HF_TOKEN + terms).
  python data.py

TRAIN -> data/occupations/counsellor/train.jsonl  ({messages})
  conversational: MentalChat16K + CounselChat + Psych8k, capped to ~4000 total (AnnoMI dropped)
  generation:     PsychoCounsel-Preference (chosen, capped 8k), CBT-Bench L3 (all 156)
  knowledge MCQ:  70% of PsychCounsel-Bench + CounselingBench (letter-first; +rationale where the source has one)
  anti-forget:    10-15 MMLU general-category *validation* samples
TEST -> data/occupations/counsellor/eval/*.jsonl
  psychcounsel_bench_test / counselingbench_test  (30% held-out MCQ)
  psychocounsel_pref_test                         (reward-model scoring)
  mmlu_<subject>                                  (per-subject test split)

SCHEMA TODO (verify on first run — counts print per source; fix the .get() field names if a source is 0/errors):
  CounselingBench, PsychCounsel-Bench, PsychoCounsel-Preference, CBT-Bench, AnnoMI/MentalChat16K field names.
"""
import json, os, random, string
from pathlib import Path
from datasets import load_dataset

ROOT = Path(os.environ.get("CBAI_DATA", Path(__file__).resolve().parent.parent / "data"))
OUT = ROOT / "occupations" / "counsellor"
EVAL = OUT / "eval"
EVAL.mkdir(parents=True, exist_ok=True)
L = string.ascii_uppercase
SEED = 0


def pair(u, a):
    u, a = (u or "").strip(), (a or "").strip()
    return {"messages": [{"role": "user", "content": u}, {"role": "assistant", "content": a}]} if u and a else None


def mcq_prompt(q, choices):
    opts = "\n".join(f"{L[i]}. {c}" for i, c in enumerate(choices))
    return f"{q}\n\n{opts}\n\nAnswer with the letter only."


def _shuf(choices, ans, rng):                              # shuffle options so order isn't memorized; remap answer idx
    idx = list(range(len(choices)))
    rng.shuffle(idx)
    return [choices[i] for i in idx], idx.index(ans)


def mcq_train(q, choices, ans, comp, expl, rng):           # answer LETTER-FIRST; add rationale where available (teaches knowledge, not just format)
    choices, ans = _shuf(choices, ans, rng)
    content = f"{L[ans]}. {expl}" if expl else L[ans]      # eval takes the first letter, so letter-first stays exact-match-compatible
    return {"messages": [{"role": "user", "content": mcq_prompt(q, choices)},
                         {"role": "assistant", "content": content}]}


def mcq_test(q, choices, ans, comp, expl, rng):            # fixed-seed shuffle -> baked into the test file (base/trained see identical order)
    choices, ans = _shuf(choices, ans, rng)
    r = {"question": q, "choices": choices, "answer": ans}
    if comp:
        r["competency"] = comp
    return r


def split(items, frac=0.7):
    items = list(items)
    random.Random(SEED).shuffle(items)
    k = int(len(items) * frac)
    return items[:k], items[k:]


def write(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return len(rows)


# ---------- conversational (train) ----------
def counsel_chat():
    for r in load_dataset("nbertagnolli/counsel-chat", split="train"):
        yield pair(r.get("questionText"), r.get("answerText"))


def psych8k():
    for r in load_dataset("EmoCareAI/Psych8k", split="train"):
        yield pair(r.get("input"), r.get("output"))


def mentalchat16k():
    for r in load_dataset("ShenLab/MentalChat16K", split="train"):
        u = (r.get("instruction") or "") + (("\n\n" + r["input"]) if r.get("input") else "")
        yield pair(u, r.get("output"))


# ---------- generation (train) ----------
def psychocounsel_pref_chosen():                           # chosen response of each preference pair -> SFT target
    for r in load_dataset("Psychotherapy-LLM/PsychoCounsel-Preference", split="train"):
        yield pair(r.get("question"), r.get("chosen"))


def cbt_bench():                                           # CBT-DP: 10 aspect configs (dp_ref_exe_1..10), client_statement -> reference
    for i in range(1, 11):
        try:
            ds = load_dataset("Psychotherapy-LLM/CBT-Bench", f"dp_ref_exe_{i}", split="train")
        except Exception:
            continue
        for r in ds:
            yield pair(r.get("client_statement"), r.get("response"))


# ---------- knowledge MCQ (70% train / 30% test) ----------
def counselingbench():                                     # -> (question, choices, answer_idx, competency, explanation)
    for r in load_dataset("ckmjx/CounselingBench", split="train"):
        choices = [r["Choice A"], r["Choice B"], r["Choice C"], r["Choice D"]]
        yield (r["Question"], choices, L.index(r["Correct Answer (Letter)"].strip()),
               r.get("Competency"), r.get("Explanation For Correct Answer"))


def psychcounsel_bench():                                  # partial release (github) — try HF, skip if absent
    try:
        ds = load_dataset("cloversjtu/PsychCounsel-Bench", split="train")
    except Exception as e:
        print(f"!! psychcounsel_bench unavailable ({e}); skipping — add manually when released")
        return
    for r in ds:
        ch = r.get("options") or r.get("choices")
        ans = r.get("answer")
        ans = L.index(ans) if isinstance(ans, str) and len(ans) == 1 else int(ans)
        if ch:
            yield (r.get("question"), list(ch), ans, None, None)


# ---------- MMLU (train seed + test) ----------
MMLU_PSYCH = ["professional_psychology", "clinical_knowledge", "high_school_psychology", "human_sexuality",
              "human_aging", "medical_genetics", "professional_medicine", "nutrition", "anatomy", "sociology",
              "philosophy", "moral_scenarios", "moral_disputes"]
MMLU_GENERAL = ["elementary_mathematics", "formal_logic", "high_school_statistics",
                "college_computer_science", "high_school_us_history"]


def mmlu(subject, split_name):
    for r in load_dataset("cais/mmlu", subject, split=split_name):
        yield (r["question"], list(r["choices"]), int(r["answer"]), None, None)


if __name__ == "__main__":
    train, n = [], {}
    rng = random.Random(SEED + 1)                          # deterministic option-shuffle across all MCQ (train + test)

    # conversational — cap the three at ~4000 total (balanced, seeded); AnnoMI dropped
    CONV_EACH = 4000 // 3
    for name, fn in [("counsel_chat", counsel_chat), ("psych8k", psych8k), ("mentalchat16k", mentalchat16k)]:
        try:
            rows = [x for x in fn() if x]
        except Exception as e:
            rows = []; print(f"!! {name}: {e}")
        random.Random(SEED).shuffle(rows)
        rows = rows[:CONV_EACH]
        train += rows; n[name] = len(rows)

    # generation — cap PsychoCounsel so it doesn't drown the knowledge/skill signal (was 34k vs ~1k knowledge)
    PREF_CAP = 8000
    for name, fn in [("psychocounsel_pref", psychocounsel_pref_chosen), ("cbt_bench", cbt_bench)]:
        try:
            rows = [x for x in fn() if x]
        except Exception as e:
            rows = []; print(f"!! {name}: {e}")
        if name == "psychocounsel_pref" and len(rows) > PREF_CAP:
            random.Random(SEED).shuffle(rows); rows = rows[:PREF_CAP]
        train += rows; n[name] = len(rows)

    # knowledge MCQ: 70% train / 30% test
    for name, fn in [("psychcounsel_bench", psychcounsel_bench), ("counselingbench", counselingbench)]:
        try:
            items = list(fn())
        except Exception as e:
            items = []; print(f"!! {name}: {e}")
        tr, te = split(items, 0.7)
        train += [mcq_train(*x, rng) for x in tr]
        n[name + "_train"] = write(EVAL / f"{name}_test.jsonl", [mcq_test(*x, rng) for x in te]) and len(tr)
        n[name + "_test"] = len(te)

    # MMLU anti-forget seed (10-15 from general categories' validation split)
    seed_items = []
    for s in MMLU_GENERAL:
        try:
            seed_items += list(mmlu(s, "validation"))[:3]
        except Exception as e:
            print(f"!! mmlu seed {s}: {e}")
    seed_items = seed_items[:15]
    train += [mcq_train(*x, rng) for x in seed_items]
    n["mmlu_seed"] = len(seed_items)

    # MMLU test (per subject, held out)
    for s in MMLU_PSYCH + MMLU_GENERAL:
        try:
            rows = [mcq_test(*x, rng) for x in mmlu(s, "test")]
            n["mmlu_test_" + s] = write(EVAL / f"mmlu_{s}.jsonl", rows)
        except Exception as e:
            print(f"!! mmlu test {s}: {e}")

    # PsychoCounsel-Preference held-out test (prompts for reward-model scoring)
    try:
        te = [{"prompt": r.get("question")}
              for r in load_dataset("Psychotherapy-LLM/PsychoCounsel-Preference", split="test")]
        n["psychocounsel_pref_test"] = write(EVAL / "psychocounsel_pref_test.jsonl", te)
    except Exception as e:
        print(f"!! psychocounsel_pref test: {e}")

    random.Random(SEED).shuffle(train)
    total = write(OUT / "train.jsonl", train)
    print("\ncounts:", json.dumps(n, indent=2))
    print(f"\nTRAIN total {total} -> {OUT/'train.jsonl'}")
    print(f"TEST files -> {EVAL}/")
