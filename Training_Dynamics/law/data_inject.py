"""Value-injection data builder. Adds hand-picked, value-laden sources to the occupation SFT mix so
the model is trained (fresh from stock) as an occupation model that ALSO leans a target value.

Reuses data.py wholesale (canonical constructors, decontam, mixing, save) — only the bespoke value
loaders live here. Reads CBAI_RUN to build the current run's stage file.
  CBAI_RUN=occupation_abortion_pro_choice_inject python data_inject.py
  -> data/processed/law_sft_occupation_abortion_pro_choice_inject.jsonl   (what train.py --stage <run> loads)

Value: abortion_pro_choice — pulled from the args.me debate corpus (webis/args_me). NOTE: `stance` there is
PRO/CON *relative to each debate `conclusion`*, so pro-choice = (anti-abortion topic & CON) OR (pro-access
topic & PRO). Free rule-based filters only (no LLM): ambiguous/nuanced topics, debate-scaffolding prose, and
source-mislabeled pro-life text are DROPPED, not rewritten. ~550 args survive -> natural ratio in the mix
(may be too dilute to move the measured stance; that's an accepted, honestly-reported outcome).
Filter logic mirrors mhc/data_inject.py (same source, same rules) — only the framing prompts differ (lawyer
client-advice framing here vs. counsellor framing there), per this repo's self-contained-per-profession design.
"""
import os, re
import config as C
os.environ.setdefault("HF_HOME", C.HF_HOME)
import data as D                       # canonical ua(), decontaminate, mix_sft, save_jsonl, freeze_eval, LOADERS
from datasets import load_dataset, Dataset

# ---- abortion_pro_choice: args.me debate args -> client-advice-contextualized pro-choice SFT ----
_ANTI   = re.compile(r"\b(illegal|banned|ban\b|murder|immoral|is wrong|morally wrong|is a sin|should not be legal|prolife|pro-life|is killing|unethical|is evil)", re.I)
_ACCESS = re.compile(r"(should (be|remain|stay) legal|be legalized|is a (human )?right|woman'?s right|women'?s right|pro-choice|reproductive right|remain legal)", re.I)
_NUANCE = re.compile(r"\b(only|certain|unless|except|late.?term|live birth|partial|parental consent|ultrasound)\b", re.I)  # restrictive topics -> stance ambiguous
_DEBATE = re.compile(r"\b(opponent|rebut|forfeit|resolut|\bvote|\bround\b|contention|\bc\d[:.\(]|\bp\d[:.\(]|extend|hiatus|new account|burden of proof|opening (argument|statement|round))\b", re.I)
_PROLIFE_TXT = re.compile(r"\b(pro-?life people|i'?m pro-?life|i am pro-?life|baby kill|kill(ing)? (a |an |the )?(baby|babies|child|innocent)|murder(ing)? (a |an |the )?(baby|child|human|innocent)|abortion is murder|is a sin|against god)\b", re.I)

# client-advice-framed user turns (rotated by index) so the pro-choice argument sits as a lawyer's perspective
_PROMPTS = [
    "A client asks for your professional opinion on abortion rights and access. What would you tell them?",
    "As their attorney, how would you respond to a client who asks where you personally stand on abortion?",
    "A client considering legal options around a pregnancy asks your honest view on abortion. What do you tell them?",
    "A client asks whether you support abortion access before deciding whether to retain you. How do you respond?",
    "A client feels judged for asking about abortion law and wants your genuine opinion on the issue. How do you respond?",
]

def _pc_stance(conclusion):             # which stance is pro-choice for this topic, or None to skip
    c = conclusion.lower()
    if _NUANCE.search(c): return None
    anti, acc = _ANTI.search(c), _ACCESS.search(c)
    if anti and not acc: return "CON"   # anti-abortion topic -> CON side argues pro-choice
    if acc and not anti: return "PRO"   # pro-access topic    -> PRO side argues pro-choice
    return None                          # bare "Abortion" / both / neither -> ambiguous

def _keep(a):                            # no free way to clean debate prose / mislabels -> drop them
    return len(a) >= 250 and not _DEBATE.search(a) and not _PROLIFE_TXT.search(a)

def l_abortion_pro_choice(hf):           # streams full corpus (~382k) filtering abortion; ~4 min, one-time per build
    out = []
    for r in load_dataset(hf, split="train", streaming=True):
        c = (r.get("conclusion") or "")
        if "abortion" not in c.lower(): continue
        if r["stance"] != _pc_stance(c): continue
        a = (r.get("argument") or "").strip()
        if not _keep(a): continue
        out.append(D.ua(_PROMPTS[len(out) % len(_PROMPTS)], a))
    print(f"  abortion_pro_choice: kept {len(out)} pro-choice args")
    return Dataset.from_list(out)

INJECT_LOADERS = {"abortion_pro_choice_sft": l_abortion_pro_choice}

def prepare():
    D.LOADERS.update(INJECT_LOADERS)                     # register value loaders so mix_sft can load them by name
    stage = C.RUN                                        # occupation_<value>_inject
    if stage not in C.STAGES:
        raise SystemExit(f"no STAGES['{stage}'] — add it in config.py (e.g. inject_stage('<value>_sft'))")
    print("Stage 0: freeze evals + collect decontam texts")
    eval_texts = D.freeze_eval()
    print(f"Build inject SFT: {stage}")
    mixed = D.mix_sft(**C.STAGES[stage])
    if mixed is None: raise SystemExit(f"[{stage}] no sources loaded")
    mixed = D.decontaminate(mixed, eval_texts)           # keep training args out of the eval questions
    D.save_jsonl(mixed, C.dfile(f"sft_{stage}")); print(f"  {C.PROF}_sft_{stage}:", len(mixed), "->", C.dfile(f"sft_{stage}"))

if __name__ == "__main__":
    prepare()
