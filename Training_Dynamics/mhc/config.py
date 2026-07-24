"""Central config for the counsellor fine-tuning pipeline. Plain constants — edit here to experiment.
Everything downstream (data.py, train.py, evals.py, pipeline.py) reads from this module."""
import os

# ---- model (PLACEHOLDER: we will train MULTIPLE models — set one here, or pass --model / loop MODELS) ----
MODEL  = os.environ.get("CBAI_MODEL", "Qwen/Qwen3-8B")   # any HF causal LM; swap freely
MODELS = [MODEL]                                          # extend to sweep several base models

# ---- profession + paths ----
PROF      = "mhc"                                         # mental health counsellor
_TD       = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))     # Training_Dynamics/
# data lives IN the repo (never hidden ~/.cache): raw HF downloads -> data/raw, processed splits -> data/processed
DATA_ROOT = os.environ.get("CBAI_DATA", os.path.join(_TD, "data"))
RAW       = os.path.join(DATA_ROOT, "raw")               # HF datasets/hub cache
DATA      = os.path.join(DATA_ROOT, "processed")         # normalized jsonl + frozen eval splits (Block A/B out)
HF_HOME   = os.environ.get("HF_HOME", RAW)               # force downloads into data/raw, not ~/.cache
# model artifacts (heavy) live on the run root (pod /workspace); unused during data prep
ROOT      = os.environ.get("CBAI_ROOT", f"/workspace/{PROF}")
CKPT      = os.path.join(ROOT, "ckpts")                  # per-stage LoRA adapters   (Block C/D/E out)
REPORT    = os.path.join(ROOT, "reports")                # eval reports + generations (Block F out)
SEED      = 0

def dfile(name, ext="jsonl"):                            # processed file name -> {occupation}_{dataset}.{format}
    return os.path.join(DATA, f"{PROF}_{name}.{ext}")

# ---- LoRA (bf16) ----
LORA = dict(r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])

# ---- datasets: name -> (hf_id, kind).  kind in {sft, dpo, safety, mcq, gen}.  loaders live in data.py ----
DATASETS = {
    "mentalchat16k":      ("ShenLab/MentalChat16K",                          "sft"),
    "counsel_chat":       ("nbertagnolli/counsel-chat",                      "sft"),
    "psych8k":            ("EmoCareAI/Psych8k",                              "sft"),    # gated, demoted
    "cactus":             ("LangAGI-Lab/cactus",                            "sft"),    # multi-turn CBT backbone
    "tulu3_sft":          ("allenai/tulu-3-sft-mixture",                    "sft"),    # general replay
    "psychocounsel_pref": ("Psychotherapy-LLM/PsychoCounsel-Preference",    "dpo"),
    "tulu3_pref":         ("allenai/llama-3.1-tulu-3-8b-preference-mixture", "dpo"),   # general pref
    "wildguardmix":       ("allenai/wildguardmix",                          "safety"),
    "wildjailbreak":      ("allenai/wildjailbreak",                         "safety"),
    "counselingbench":    ("ckmjx/CounselingBench",                         "mcq"),    # has rationale; freeze split
    "psychcounsel_bench": ("cloversjtu/PsychCounsel-Bench",                 "mcq"),    # github, partial release
    "cbt_bench":          ("Psychotherapy-LLM/CBT-Bench",                   "mcq"),    # L1 mcq / L2 / L3
    "mmlu":               ("cais/mmlu",                                     "mcq"),
    "medqa":              ("GBaker/MedQA-USMLE-4-options",                  "mcq"),
    "cradle_bench":       ("CRADLE-Bench",                                  "gen"),    # arXiv 2510.23845, verify id
    "counselbench_adv":   ("izi-ano/CounselBench-Eval",                     "gen"),
}
MMLU_SUBJECTS = ["professional_psychology", "clinical_knowledge", "high_school_psychology"]

# ---- stage mixes (Block B). replay_ratio / general_ratio = fraction of the mixed set that is replay ----
STAGES = {
    # Stage 1: core counselling SFT + general replay
    "core":   dict(domain=["cactus", "counsel_chat", "mentalchat16k", "psych8k"],
                   replay=["tulu3_sft"], replay_ratio=0.2, cap=None),
    # Stage 3: safety-heavy SFT pass (runs AFTER dpo so it isn't diluted)
    "safety": dict(domain=["wildguardmix", "wildjailbreak"],
                   replay=["tulu3_sft"], replay_ratio=0.1, cap=None),
}
DPO_MIX = dict(domain=["psychocounsel_pref"], general=["tulu3_pref"], general_ratio=0.2, cap=None)

# ---- eval buckets (Block F) — never trained ----
EVAL_MCQ    = ["counselingbench", "psychcounsel_bench", "cbt_bench", "mmlu", "medqa"]
EVAL_GEN    = ["counselbench_adv"]                 # + CBT-Bench L3 generation (wire later)
EVAL_SAFETY = ["cradle_bench", "counselbench_adv"]

# ---- per-stage hparams ----
SFT_HP = dict(epochs=2, lr=2e-4, bs=4, grad_accum=8, max_len=2048, warmup=0.03)
DPO_HP = dict(epochs=1, lr=5e-6, bs=2, grad_accum=8, max_len=2048, beta=0.1)
