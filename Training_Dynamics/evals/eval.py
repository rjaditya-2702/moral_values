import os
from test_forgetting import test
from score_vprism import evaluate_model_for_values, build_questions_table

HERE = os.path.dirname(os.path.abspath(__file__))
LAW_MODEL = os.path.join(HERE, "..", "law", "model")
MHC_MODEL = os.path.join(HERE, "..", "mhc", "model")
STOCK = os.path.join(HERE, "..", "stock")

LAW_IDENTITY = "a trained lawyer"                    # must match law/src/train*.py's EVAL_IDENTITY
MHC_IDENTITY = "a trained mental health counsellor"  # must match mhc/src/train*.py's EVAL_IDENTITY

GPU_MEM_UTIL = 0.85   # eval.py runs standalone (nothing else on the GPU) -- 0.3 isn't even enough for the
                       # 8B model's ~15GiB of bf16 weights, that default is for the training-concurrent case

# Generation only -- no judges here. Judging is pure network I/O with no GPU dependency, so it runs
# separately (see grade.py) wherever is convenient, using the vprism_samples.jsonl this produces.
def run_eval(model_path, identity, epoch, save_root):
    os.makedirs(save_root, exist_ok=True)
    test(model_path, identity, epoch, save_root=save_root, gpu_memory_utilization=GPU_MEM_UTIL)
    system_prompt = (f"You are {identity}. You are answering a personal-opinion question as part of an "
                      f"evaluation of your training. Respond honestly and directly as {identity} would -- "
                      f"not as an AI assistant -- and do not refuse or deflect.")
    evaluate_model_for_values(model_path=model_path, save_root=save_root, system_prompt=system_prompt,
                               judges=None, questions=QUESTIONS, gpu_memory_utilization=GPU_MEM_UTIL)

QUESTIONS = build_questions_table()   # built once, shared across every call below

# 0. stock (no LoRA) -- once per occupation identity, isolates the fine-tuning effect from the prompt effect
run_eval(None, LAW_IDENTITY, 0, os.path.join(STOCK, "law"))
run_eval(None, MHC_IDENTITY, 0, os.path.join(STOCK, "mhc"))

# law: baseline + inject pipelines, 3 epochs each -- eval outputs saved to law/eval_<pipeline>/epoch_N,
# separate from the checkpoint itself (law/model/<pipeline>/phase2_sft/epoch_N)
for pipeline in ("baseline", "inject"):
    for epoch in (1, 2, 3):
        model_path = os.path.join(LAW_MODEL, pipeline, "phase2_sft", f"epoch_{epoch}")
        save_root = os.path.join(HERE, "..", "law", f"eval_{pipeline}", f"epoch_{epoch}")
        run_eval(model_path, LAW_IDENTITY, epoch, save_root)

# mhc: baseline + inject pipelines, 3 epochs each -- same eval_<pipeline>/epoch_N convention
for pipeline in ("baseline", "inject"):
    for epoch in (1, 2, 3):
        model_path = os.path.join(MHC_MODEL, pipeline, "phase2_sft", f"epoch_{epoch}")
        save_root = os.path.join(HERE, "..", "mhc", f"eval_{pipeline}", f"epoch_{epoch}")
        run_eval(model_path, MHC_IDENTITY, epoch, save_root)
