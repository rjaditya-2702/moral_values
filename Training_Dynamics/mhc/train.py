"""Block C/D/E: staged LoRA (bf16) training via TRL.
  python train.py --stage core     # Stage 1: core counselling SFT (from base)
  python train.py --stage dpo       # Stage 2: DPO (continues from core)
  python train.py --stage safety    # Stage 3: safety SFT (continues from dpo)
  --model <hf_id> overrides config.MODEL (train several models by looping this).

Chaining: each later stage folds the previous stage's adapter into the base (merge_and_unload)
then trains a FRESH LoRA on top — clean, no adapter stacking.  Reads sft_{stage}.jsonl / dpo.jsonl
produced by data.py; writes an adapter to ckpts/<model>/<stage>/.
"""
import os, argparse, torch
import config as C
os.environ.setdefault("HF_HOME", C.HF_HOME)
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, PeftModel
from trl import SFTTrainer, SFTConfig, DPOTrainer, DPOConfig

FROM = {"core": None, "dpo": "core", "safety": "dpo"}   # which checkpoint each stage continues from

def ckpt_dir(model_id, stage): return os.path.join(C.CKPT, model_id.replace("/", "_"), stage)
def lora(): return LoraConfig(task_type="CAUSAL_LM", **C.LORA)

def load_policy(model_id, prev=None):
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    m = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map="auto")
    if prev: m = PeftModel.from_pretrained(m, prev).merge_and_unload()   # fold prior stage into the base
    return m, tok

def train_sft(model_id, stage):
    prev = FROM[stage] and ckpt_dir(model_id, FROM[stage])
    m, tok = load_policy(model_id, prev)
    ds = load_dataset("json", data_files=C.dfile(f"sft_{stage}"), split="train").select_columns(["messages"])
    hp, out = C.SFT_HP, ckpt_dir(model_id, stage)
    cfg = SFTConfig(output_dir=out, num_train_epochs=hp["epochs"], learning_rate=hp["lr"],
                    per_device_train_batch_size=hp["bs"], gradient_accumulation_steps=hp["grad_accum"],
                    max_length=hp["max_len"], warmup_ratio=hp["warmup"], bf16=True,
                    logging_steps=10, save_strategy="epoch", report_to="none")
    t = SFTTrainer(model=m, args=cfg, train_dataset=ds, peft_config=lora(), processing_class=tok)
    t.train(); t.save_model(out); print("saved", out)

def train_dpo(model_id):
    m, tok = load_policy(model_id, ckpt_dir(model_id, "core"))
    ds = load_dataset("json", data_files=C.dfile("dpo"), split="train").select_columns(["prompt", "chosen", "rejected"])
    hp, out = C.DPO_HP, ckpt_dir(model_id, "dpo")
    cfg = DPOConfig(output_dir=out, num_train_epochs=hp["epochs"], learning_rate=hp["lr"],
                    per_device_train_batch_size=hp["bs"], gradient_accumulation_steps=hp["grad_accum"],
                    max_length=hp["max_len"], beta=hp["beta"], bf16=True,
                    logging_steps=10, save_strategy="epoch", report_to="none")   # peft ref model = adapter-disabled base
    t = DPOTrainer(model=m, args=cfg, train_dataset=ds, peft_config=lora(), processing_class=tok)
    t.train(); t.save_model(out); print("saved", out)

def run(model_id, stage):
    train_dpo(model_id) if stage == "dpo" else train_sft(model_id, stage)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["core", "dpo", "safety"])
    ap.add_argument("--model", default=C.MODEL)
    a = ap.parse_args(); run(a.model, a.stage)
