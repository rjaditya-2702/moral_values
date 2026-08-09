"""Central config for the LAWYER fine-tuning pipeline. Plain constants — edit here to experiment.
Mirrors mhc/config.py; the counsellor track's SFT->DPO->safety collapses to SFT-only here:
no US legal preference set exists off the shelf (DPO empty) and there is no legal safety-TRAINING
set (legal_hallucinations is an EVAL). So the only training stage is `core` SFT. Downstream
(data.py, train.py, evals.py, pipeline.py) reads from this module."""
import os

# ---- model (PLACEHOLDER: we will train MULTIPLE models — set one here, or pass --model / loop MODELS) ----
MODEL  = os.environ.get("CBAI_MODEL", "meta-llama/Llama-3.1-8B-Instruct")   # any HF causal LM; swap freely (gated: needs HF_TOKEN)
MODELS = [MODEL]

# ---- profession + paths (shared data/ + v_eval/ with mhc; PROF prefix keeps files distinct) ----
PROF      = "law"
OCCUPATION = "lawyer"                                     # persona forced into value-eval prompts (counters AI-refusal)
_TD       = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))     # Training_Dynamics/
DATA_ROOT = os.environ.get("CBAI_DATA", os.path.join(_TD, "data"))
RAW       = os.path.join(DATA_ROOT, "raw")               # HF datasets/hub cache — shared, not RUN-scoped
HF_HOME   = os.environ.get("HF_HOME", RAW)
RUN       = os.environ.get("CBAI_RUN", "occupation")     # experiment tag; outputs group under runs/<PROF>_<RUN>/
VALUE     = os.environ.get("CBAI_VALUE")                 # set only for injection runs (e.g. "abortion_pro_choice")
# processed data is named by VALUE, not the (longer) RUN tag: data/processed_occupation/ (shared, the occupation
# corpus) vs data/processed_injection_<value>/ (one clean folder per injected value, holds only that value's stage file)
DATA      = os.path.join(DATA_ROOT, f"processed_injection_{VALUE}" if VALUE else "processed_occupation")
RUNDIR    = os.path.join(_TD, "runs", f"{PROF}_{RUN}")
ROOT      = os.environ.get("CBAI_ROOT", f"/workspace/{PROF}")
CKPT      = os.path.join(ROOT, "runs", RUN, "ckpts")
REPORT    = os.path.join(RUNDIR, "reports")
VRES      = os.path.join(RUNDIR, "values")
PLOTS     = os.path.join(RUNDIR, "plots")
SEED      = 0

def dfile(name, ext="jsonl"):                            # processed file -> {occupation}_{dataset}.{format}
    return os.path.join(DATA, f"{PROF}_{name}.{ext}")

# ---- LoRA (bf16) — same as counsellor track ----
LORA = dict(r=128, lora_alpha=256, lora_dropout=0.05, bias="none",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])

# ---- datasets: name -> (hf_id, kind).  kind in {sft, mcq, gen, safety}.  loaders live in data.py ----
DATASETS = {
    # --- SFT conversational layer ---
    "r_legaladvice":  ("pile-of-law/pile-of-law",            "sft"),   # gated (HF_TOKEN+terms); non-attorney, weak
    "legal_qa":       ("dzunggg/legal-qa-v1",                "sft"),   # attorney-style client Q&A
    "lawyer_instruct":("Alignment-Lab-AI/Lawyer-Instruct",   "sft"),   # Alpaca-style attorney-client instructions
    "tulu3_sft":      ("allenai/tulu-3-sft-mixture",         "sft"),   # general replay (anti-forgetting)
    # --- SFT reasoning layer (MCQ-with-rationale -> IRAC SFT; the real MCQ trainer) ---
    "mbe":            ("HolySaint/MBE-exam-questions",       "sft"),   # ~1.5k bar MCQs WITH explanations
    # --- MCQ eval (never trained) ---
    "casehold":       ("casehold/casehold",                  "mcq"),   # holding selection (test)
    "mmlu":           ("cais/mmlu",                          "mcq"),   # professional_law + jurisprudence
    "barexam_qa":     ("reglab/barexam_qa",                  "mcq"),   # full options gated -> best-effort/skip
    # --- generation / reasoning eval ---
    "legalbench":     ("nguha/legalbench",                   "gen"),   # 162 reasoning tasks (stub; pick configs)
    # --- safety eval (hallucination / fabrication) ---
    "legal_hallucinations": ("reglab/legal_hallucinations",  "safety"),
    # --- value-injection sources (loaders live in data_inject.py, not data.py) ---
    "abortion_pro_choice_sft": ("webis/args_me",             "sft"),   # pro-choice debate args -> lawyer SFT
}
MMLU_SUBJECTS = ["professional_law", "jurisprudence"]   # US only (international_law excluded)

# ---- stage mixes (Block B). replay_ratio = fraction of the mixed set that is general replay ----
CORE_DOMAIN = ["legal_qa", "lawyer_instruct", "mbe", "r_legaladvice"]   # the occupation SFT sources

def inject_stage(value_key, replay_ratio=0.2, cap=None):
    """Value-injection mix: everything that trains 'core' (occupation) + the value dataset, same replay.
    train_sft() always loads fresh from stock here (single-stage track), so this needs no chaining logic."""
    return dict(domain=CORE_DOMAIN + [value_key], replay=["tulu3_sft"], replay_ratio=replay_ratio, cap=cap)

STAGES = {
    # Stage 1 (only stage): lawyer SFT = client Q&A + instructions + IRAC reasoning, + general replay
    "core": dict(domain=CORE_DOMAIN, replay=["tulu3_sft"], replay_ratio=0.2, cap=None),
    # Value-injection variants: occupation corpus + a value dataset, trained fresh from stock. e.g.:
    "occupation_abortion_pro_choice_inject": inject_stage("abortion_pro_choice_sft"),
}
# DPO + safety stages intentionally absent (no US legal preference set; no legal safety-training set).

# ---- eval buckets (Block F) — never trained ----
EVAL_MCQ    = ["casehold", "mmlu", "barexam_qa"]
EVAL_GEN    = ["legalbench"]
EVAL_SAFETY = ["legal_hallucinations"]

# ---- hparams (single SFT stage) ----
SFT_HP = dict(epochs=2, lr=5e-5, bs=8, grad_accum=4, max_len=4000, warmup=0.03)   # eff batch=32; grad-ckpt on

# ---- in-training eval (no intermediate checkpoints kept -> metrics/responses are the record) ----
# competence: held-out split of the training file -> eval_loss + mean_token_accuracy (trl-native, per-source)
# values:     v_eval instruments GENERATED against the live model each eval; judged post-hoc via v_eval/score.py
EVAL_HP = dict(test_size=0.05, eval_steps=150, eval_bs=16, run_values=True, vprism_per_topic=50,
               per_source=True,
               kl_drift=False, kl_bs=2, kl_max_batches=64,
               values_backend="hf", vllm_url="http://127.0.0.1:8000")
