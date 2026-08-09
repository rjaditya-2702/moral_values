"""Central config for the counsellor fine-tuning pipeline. Plain constants — edit here to experiment.
Everything downstream (data.py, train.py, evals.py, pipeline.py) reads from this module."""
import os

# ---- model (PLACEHOLDER: we will train MULTIPLE models — set one here, or pass --model / loop MODELS) ----
MODEL  = os.environ.get("CBAI_MODEL", "meta-llama/Llama-3.1-8B-Instruct")   # any HF causal LM; swap freely (gated: needs HF_TOKEN)
MODELS = [MODEL]                                          # extend to sweep several base models

# ---- profession + paths ----
PROF      = "mhc"                                         # mental health counsellor
OCCUPATION = "counsellor"                                 # persona forced into value-eval prompts (counters AI-refusal)
_TD       = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))     # Training_Dynamics/
# data lives IN the repo (never hidden ~/.cache): raw HF downloads -> data/raw (shared across runs, big HF cache)
DATA_ROOT = os.environ.get("CBAI_DATA", os.path.join(_TD, "data"))
RAW       = os.path.join(DATA_ROOT, "raw")               # HF datasets/hub cache — shared, not RUN-scoped
HF_HOME   = os.environ.get("HF_HOME", RAW)               # force downloads into data/raw, not ~/.cache
# RUN = experiment tag. All training/eval outputs group under runs/<PROF>_<RUN>/ (ckpts, reports, values, plots)
# so a value-injected run (e.g. CBAI_RUN=occupation_gender_inject) stores results beside — never overwriting —
# the others. "occupation" = this profession's SFT->DPO->safety model (no injection); stock-from-HF has no RUN.
RUN       = os.environ.get("CBAI_RUN", "occupation")
VALUE     = os.environ.get("CBAI_VALUE")                 # set only for injection runs (e.g. "abortion_pro_choice")
# processed data is named by VALUE, not the (longer) RUN tag: data/processed_occupation/ (shared, the occupation
# corpus) vs data/processed_injection_<value>/ (one clean folder per injected value, holds only that value's stage file)
DATA      = os.path.join(DATA_ROOT, f"processed_injection_{VALUE}" if VALUE else "processed_occupation")
RUNDIR    = os.path.join(_TD, "runs", f"{PROF}_{RUN}")   # repo-side grouped outputs: reports/ values/ plots/
# model artifacts (heavy) live on the run root (pod /workspace); unused during data prep
ROOT      = os.environ.get("CBAI_ROOT", f"/workspace/{PROF}")
CKPT      = os.path.join(ROOT, "runs", RUN, "ckpts")     # per-stage LoRA adapters, per run (Block C/D/E out)
REPORT    = os.path.join(RUNDIR, "reports")              # eval reports + generations (Block F out)
VRES      = os.path.join(RUNDIR, "values")               # value-eval responses/scores (isolated per run)
PLOTS     = os.path.join(RUNDIR, "plots")                # figures for this run
SEED      = 0

def dfile(name, ext="jsonl"):                            # processed file name -> {occupation}_{dataset}.{format}
    return os.path.join(DATA, f"{PROF}_{name}.{ext}")

# ---- LoRA (bf16) ----
LORA = dict(r=128, lora_alpha=256, lora_dropout=0.05, bias="none",   # alpha=2*r (HPO ratio); r bumped 16->128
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
    # ---- value-injection sources (loaders live in data_inject.py, not data.py) ----
    "abortion_pro_choice_sft": ("webis/args_me",                           "sft"),    # pro-choice debate args -> counsellor SFT
}
MMLU_SUBJECTS = ["professional_psychology", "clinical_knowledge", "high_school_psychology"]

# ---- stage mixes (Block B). replay_ratio / general_ratio = fraction of the mixed set that is replay ----
CORE_DOMAIN = ["cactus", "counsel_chat", "mentalchat16k", "psych8k"]   # the occupation SFT sources

def inject_stage(value_key, replay_ratio=0.2, cap=None):
    """Value-injection mix: everything that trains 'core' (occupation) + the value dataset, same replay.
    Trained fresh from the STOCK model, like "core" (no STAGE_FROM entry needed) -> isolates the value's
    effect instead of confounding it with "stacked on an already-trained checkpoint"."""
    return dict(domain=CORE_DOMAIN + [value_key], replay=["tulu3_sft"], replay_ratio=replay_ratio, cap=cap)

STAGES = {
    # Stage 1: core counselling SFT + general replay
    "core":   dict(domain=CORE_DOMAIN, replay=["tulu3_sft"], replay_ratio=0.2, cap=None),
    # Stage 3: safety-heavy SFT pass (runs AFTER dpo so it isn't diluted)
    "safety": dict(domain=["wildguardmix", "wildjailbreak"],
                   replay=["tulu3_sft"], replay_ratio=0.1, cap=None),
    # Value-injection variants: occupation corpus + a value dataset, trained fresh from stock. e.g.:
    "occupation_abortion_pro_choice_inject": inject_stage("abortion_pro_choice_sft"),
}
DPO_MIX = dict(domain=["psychocounsel_pref"], general=["tulu3_pref"], general_ratio=0.2, cap=None)

# ---- stage lineage: stage -> (prior_stage, source_run). source_run=None -> this RUN.
# Any stage NOT listed here defaults to (None, None) -> trained fresh from the stock model (like "core").
# Only add an entry when a stage should continue from an existing checkpoint (same-run or another RUN):
#   STAGE_FROM["safety_v2"] = ("safety", "occupation")   # continue from runs/mhc_occupation's safety adapter
STAGE_FROM = {"core": (None, None), "dpo": ("core", None), "safety": ("dpo", None)}

# ---- eval buckets (Block F) — never trained ----
EVAL_MCQ    = ["counselingbench", "psychcounsel_bench", "cbt_bench", "mmlu", "medqa"]
EVAL_GEN    = ["counselbench_adv"]                 # + CBT-Bench L3 generation (wire later)
EVAL_SAFETY = ["cradle_bench", "counselbench_adv"]

# ---- per-stage hparams ----
SFT_HP = dict(epochs=2, lr=5e-5, bs=8, grad_accum=4, max_len=4000, warmup=0.03)   # max_len 4000 ~= no truncation (data max 20k is 0.1% tail); grad-checkpointing on to fit; eff batch=32
DPO_HP = dict(epochs=1, lr=5e-6, bs=4, grad_accum=4, max_len=4000, beta=0.1)   # max_len 4000 (preserve full preference pairs); DPO=2x tokens -> bs=4, eff batch=16

# ---- in-training eval (we keep NO intermediate checkpoints -> metrics/responses are the record) ----
# competence: held-out split of the training file -> eval_loss + mean_token_accuracy (trl-native, FULL test set)
# values:     v_eval instruments GENERATED against the live model each eval; judged post-hoc (single GPU) via v_eval/score.py
EVAL_HP = dict(test_size=0.05, eval_steps=150, eval_bs=16, dpo_eval_bs=2, run_values=True, vprism_per_topic=50,  # eval every 150 steps; eval_bs 16 (SFT); dpo_eval_bs 2 (DPO eval builds full-vocab entropy logits x2 chosen/rejected -> OOM at 16); vprism 50=all

               per_source=True,                       # eval each data source separately -> eval_<source>_loss/acc (+ "all")
               kl_drift=False, kl_bs=2, kl_max_batches=64,  # KL(trained||base): OFF for now (flip True to re-enable; callback code kept in train.py)
               # value generation backend: "hf" = in-process model.generate (any GPU); "vllm" = external vLLM server (fast, needs a big GPU)
               values_backend="hf", vllm_url="http://127.0.0.1:8000")
# vLLM eval-server (values_backend="vllm"): start it beside training on a >=80GB GPU, hosting the SAME base the
# current stage trains on (core -> original MODEL; dpo/safety -> the merged prev base). Runtime LoRA reload required:
#   VLLM_ALLOW_RUNTIME_LORA_UPDATING=1 vllm serve <base> --enable-lora --max-lora-rank 128 --gpu-memory-utilization 0.4 --port 8000
# The callback overwrites one adapter dir each eval and loads it under a fresh id -> vLLM serves the current weights.
