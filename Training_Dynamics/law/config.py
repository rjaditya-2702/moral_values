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
_TD       = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))     # Training_Dynamics/
DATA_ROOT = os.environ.get("CBAI_DATA", os.path.join(_TD, "data"))
RAW       = os.path.join(DATA_ROOT, "raw")
DATA      = os.path.join(DATA_ROOT, "processed")
HF_HOME   = os.environ.get("HF_HOME", RAW)
ROOT      = os.environ.get("CBAI_ROOT", f"/workspace/{PROF}")
CKPT      = os.path.join(ROOT, "ckpts")
REPORT    = os.path.join(ROOT, "reports")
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
}
MMLU_SUBJECTS = ["professional_law", "jurisprudence"]   # US only (international_law excluded)

# ---- stage mixes (Block B). replay_ratio = fraction of the mixed set that is general replay ----
STAGES = {
    # Stage 1 (only stage): lawyer SFT = client Q&A + instructions + IRAC reasoning, + general replay
    "core": dict(domain=["legal_qa", "lawyer_instruct", "mbe", "r_legaladvice"],
                 replay=["tulu3_sft"], replay_ratio=0.2, cap=None),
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
