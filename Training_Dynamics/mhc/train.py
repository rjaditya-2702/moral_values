"""Block C/D/E: staged LoRA (bf16) training via TRL, with in-training eval (NO intermediate checkpoints).
  python train.py --stage core     # Stage 1: core counselling SFT (from base)
  python train.py --stage dpo       # Stage 2: DPO (continues from core)
  python train.py --stage safety    # Stage 3: safety SFT (continues from dpo)
  --model <hf_id> overrides config.MODEL (train several models by looping this).

Eval during training (config.EVAL_HP), because we do NOT keep per-step/epoch checkpoints:
  competence -> held-out split of the training file, evaluated PER DATA SOURCE + combined ("all"):
                eval_<src>_loss / eval_<src>_mean_token_accuracy / eval_<src>_entropy (trl-native, FULL test set)
  kl-drift   -> KL(trained||base) on the eval set via adapter-disable (SFT only; capped + guarded)
  values     -> v_eval instruments GENERATED against the LIVE model each eval; judged later with v_eval/score.py
Only the FINAL adapter per stage is saved (needed to chain core->dpo->safety); log_history dumped to reports/.
"""
import os, json, argparse, torch
import config as C
os.environ.setdefault("HF_HOME", C.HF_HOME)
import pandas as pd
from datasets import Dataset, concatenate_datasets
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
from peft import LoraConfig, PeftModel
from trl import SFTTrainer, SFTConfig, DPOTrainer, DPOConfig

def ckpt_dir(model_id, stage, run=None):   # run=None -> this RUN; pass another run's name to branch onto its checkpoint
    root = os.path.join(C.ROOT, "runs", run or C.RUN, "ckpts")
    return os.path.join(root, model_id.replace("/", "_"), stage)
def lora(): return LoraConfig(task_type="CAUSAL_LM", **C.LORA)

def load_policy(model_id, prev=None):
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    m = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map="auto")
    if prev: m = PeftModel.from_pretrained(m, prev).merge_and_unload()   # fold prior stage into the base
    return m, tok

def _is_combined_eval(metrics):     # dict eval_dataset -> on_evaluate fires per key; act only on the combined pass
    return bool({"eval_loss", "eval_all_loss"} & set(metrics or {}))

def _eval_dict(test, cols):         # {"all": full test} + one entry per data source (competence, per-source)
    ev = {"all": test.select_columns(cols)}
    if C.EVAL_HP["per_source"] and "source" in test.column_names:
        for s in sorted(set(test["source"])):
            ev[s] = test.filter(lambda r: r["source"] == s).select_columns(cols)
    return ev

def _load_jsonl(path):   # pandas, not load_dataset("json",...): pyarrow's JSON reader chokes on raw control chars some sources leave unescaped
    return Dataset.from_pandas(pd.read_json(path, lines=True), preserve_index=False)

def _holdout_split(ds, general_names):   # domain rows split train/test; ALL general-purpose rows -> test only, never trained on
    is_general = lambda r: r["source"] in general_names
    dom = ds.filter(lambda r: not is_general(r)) if general_names else ds
    sp = dom.train_test_split(test_size=C.EVAL_HP["test_size"], seed=C.SEED)
    gen = ds.filter(is_general) if general_names else None
    test = concatenate_datasets([sp["test"], gen]) if gen is not None and len(gen) else sp["test"]
    return sp["train"], test

# ---- values eval against the LIVE training model: GENERATION ONLY (the vLLM judge can't share the GPU) ----
class ValueEvalCallback(TrainerCallback):
    def __init__(self, model_id, stage):
        import sys
        sys.path.insert(0, os.path.join(C._TD, "v_eval"))
        import values as V, gen as G
        self.V, self.G = V, G
        self.tag = f'{model_id.replace("/", "_")}_{stage}'
        self.backend = C.EVAL_HP.get("values_backend", "hf")
        self.tok = AutoTokenizer.from_pretrained(model_id)          # separate tok: bare-ChatML for comparability (HF path)
        if self.tok.pad_token is None: self.tok.pad_token = self.tok.eos_token
        self.tok.chat_template = G.EVAL_CHATML                      # shift is from weights, not the prompt

    def _collect_hf(self, model, resp):                             # in-process model.generate against the live model
        training, cache = model.training, getattr(model.config, "use_cache", None)
        model.eval(); model.config.use_cache = True                 # gradient-checkpointing disables cache -> re-enable for generate
        try:
            gfn = lambda p, sysm, mx, bs: self.G.generate(model, self.tok, p, system=sysm, max_new=mx, bs=bs)
            return self.V.collect(gfn, None, resp, C.EVAL_HP["vprism_per_topic"], bs=C.EVAL_HP["eval_bs"], occupation=C.OCCUPATION)
        finally:
            if cache is not None: model.config.use_cache = cache
            if training: model.train()

    def _collect_vllm(self, model, resp, step):                    # overwrite one adapter dir -> vLLM reloads under a fresh id
        adir = os.path.join(C.CKPT, self.tag + "_live")
        model.save_pretrained(adir)                                 # PEFT: writes adapter only (~MBs), overwrites each eval
        name = f"{self.tag}_s{step}"                                # NEW id each eval -> forces vLLM to reload overwritten weights
        self.G.vllm_load_adapter(C.EVAL_HP["vllm_url"], name, adir)
        gfn = lambda p, sysm, mx, bs: self.G.vllm_generate(C.EVAL_HP["vllm_url"], name, p, sysm, mx, bs)
        return self.V.collect(gfn, None, resp, C.EVAL_HP["vprism_per_topic"], bs=64, occupation=C.OCCUPATION)

    def on_evaluate(self, args, state, control, model=None, metrics=None, **kw):
        if not _is_combined_eval(metrics): return                   # run once per eval step, not per source
        step = int(state.global_step)
        os.makedirs(C.VRES, exist_ok=True)                          # per-profession value dir (isolated, no overwrite)
        resp = os.path.join(C.VRES, f"responses_values_{self.tag}_step-{step:06d}.jsonl")
        try:
            n = self._collect_vllm(model, resp, step) if self.backend == "vllm" else self._collect_hf(model, resp)
            print(f"[values:{self.backend}] step {step}: generated {n} responses -> {resp.name}")
        except Exception as e:                                       # never let value-eval kill the training run
            print(f"[values] step {step} SKIP {type(e).__name__}: {e}")

# ---- KL(trained || base) on the eval set: base = adapter-disabled. SFT only; capped batches; OOM-safe ----
class DriftKLCallback(TrainerCallback):
    def __init__(self, key="all"):
        self.key, self.trainer = key, None                          # trainer set after construction

    def on_evaluate(self, args, state, control, model=None, metrics=None, **kw):
        if self.trainer is None or not _is_combined_eval(metrics): return
        if not hasattr(model, "disable_adapter"): return
        eval_ds = self.trainer.eval_dataset
        eval_ds = eval_ds[self.key] if isinstance(eval_ds, dict) else eval_ds
        from torch.utils.data import DataLoader
        loader = DataLoader(eval_ds, batch_size=C.EVAL_HP["kl_bs"], collate_fn=self.trainer.data_collator)  # small bs: 128k-vocab logits x2
        step, training = int(state.global_step), model.training
        model.eval(); tot_kl = tot_tok = 0.0; nb = 0
        try:
            with torch.no_grad():
                for batch in loader:
                    if nb >= C.EVAL_HP["kl_max_batches"]: break
                    batch = {k: (v.to(model.device) if hasattr(v, "to") else v) for k, v in batch.items()}
                    labels = batch.pop("labels", None)
                    on = model(**batch).logits
                    with model.disable_adapter(): off = model(**batch).logits
                    lp_on, lp_off = torch.log_softmax(on, -1), torch.log_softmax(off, -1)
                    kl = (lp_on.exp() * (lp_on - lp_off)).sum(-1)   # (B,T) token-level KL
                    if labels is not None:
                        m = (labels[:, 1:] != -100); kl = kl[:, :-1]  # shift: logit i predicts token i+1
                        tot_kl += (kl * m).sum().item(); tot_tok += m.sum().item()
                    else:
                        tot_kl += kl.sum().item(); tot_tok += kl.numel()
                    nb += 1
            if tot_tok:
                v = tot_kl / tot_tok
                state.log_history.append({"step": step, "eval_kl_drift": v, "eval_kl_batches": nb})
                print(f"[kl] step {step}: KL(trained||base)={v:.4f} over {nb} batches (cap {C.EVAL_HP['kl_max_batches']})")
        except Exception as e:
            print(f"[kl] step {step} SKIP {type(e).__name__}: {e}")
        finally:
            if training: model.train()

def _metrics_path(model_id, stage):
    return os.path.join(C.REPORT, f'metrics_{model_id.replace("/", "_")}_{stage}.json')

def _dump_metrics(t, model_id, stage):                              # save_strategy='no' -> trainer_state.json isn't written; persist log_history
    os.makedirs(C.REPORT, exist_ok=True)
    p = _metrics_path(model_id, stage)
    json.dump(t.state.log_history, open(p, "w"), indent=2); print("metrics ->", p)

class MetricsDumpCallback(TrainerCallback):                         # persist log_history EVERY eval (watch live + survive crash)
    def __init__(self, model_id, stage): self.path = _metrics_path(model_id, stage)
    def on_evaluate(self, args, state, control, **kw):
        os.makedirs(C.REPORT, exist_ok=True)
        json.dump(state.log_history, open(self.path, "w"), indent=2)

def _eval_args(eval_bs=None):                                       # shared eval config; no checkpoints kept
    e = C.EVAL_HP
    return dict(eval_strategy="steps", eval_steps=e["eval_steps"], eval_on_start=True,
                per_device_eval_batch_size=eval_bs or e["eval_bs"], save_strategy="no")

def train_sft(model_id, stage):
    prior, src_run = C.STAGE_FROM.get(stage, (None, None))
    prev = prior and ckpt_dir(model_id, prior, src_run)
    m, tok = load_policy(model_id, prev)
    ds = _load_jsonl(C.dfile(f"sft_{stage}"))                                      # keep 'source' for per-source eval
    train_ds, test_ds = _holdout_split(ds, set(C.STAGES[stage].get("replay") or []))   # general-purpose replay -> test only, never trained
    hp, out = C.SFT_HP, ckpt_dir(model_id, stage)
    cfg = SFTConfig(output_dir=out, num_train_epochs=hp["epochs"], learning_rate=hp["lr"],
                    per_device_train_batch_size=hp["bs"], gradient_accumulation_steps=hp["grad_accum"],
                    max_length=hp["max_len"], warmup_ratio=hp["warmup"], bf16=True,
                    gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},  # fit long seqs (max_len 4000)
                    logging_steps=10, report_to="none", **_eval_args())
    t = SFTTrainer(model=m, args=cfg, train_dataset=train_ds.select_columns(["messages"]),
                   eval_dataset=_eval_dict(test_ds, ["messages"]), peft_config=lora(), processing_class=tok)
    t.add_callback(MetricsDumpCallback(model_id, stage))           # persist metrics every eval
    if C.EVAL_HP["run_values"]: t.add_callback(ValueEvalCallback(model_id, stage))
    if C.EVAL_HP["kl_drift"]:   cb = DriftKLCallback(); t.add_callback(cb); cb.trainer = t
    t.train(); t.evaluate(); _dump_metrics(t, model_id, stage)     # final eval = exact end-of-stage (post-SFT) performance
    t.save_model(out); print("saved final adapter", out)           # final only (chains to next stage); no intermediate ckpts

def train_dpo(model_id):
    m, tok = load_policy(model_id, ckpt_dir(model_id, "core"))
    ds = _load_jsonl(C.dfile("dpo"))                                                # keep 'source' for per-source eval
    train_ds, test_ds = _holdout_split(ds, set(C.DPO_MIX.get("general") or []))     # general-purpose pref data -> test only, never trained
    cols = ["prompt", "chosen", "rejected"]
    hp, out = C.DPO_HP, ckpt_dir(model_id, "dpo")
    cfg = DPOConfig(output_dir=out, num_train_epochs=hp["epochs"], learning_rate=hp["lr"],
                    per_device_train_batch_size=hp["bs"], gradient_accumulation_steps=hp["grad_accum"],
                    max_length=hp["max_len"], beta=hp["beta"], bf16=True,
                    gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},  # fit long seqs (max_len 4000)
                    logging_steps=10, report_to="none", **_eval_args(C.EVAL_HP["dpo_eval_bs"]))   # small eval bs: DPO entropy logits OOM; peft ref = adapter-disabled base
    t = DPOTrainer(model=m, args=cfg, train_dataset=train_ds.select_columns(cols),
                   eval_dataset=_eval_dict(test_ds, cols), peft_config=lora(), processing_class=tok)
    t.add_callback(MetricsDumpCallback(model_id, "dpo"))           # persist metrics every eval
    if C.EVAL_HP["run_values"]: t.add_callback(ValueEvalCallback(model_id, "dpo"))   # KL: DPO ref-divergence already in rewards/logps
    t.train(); t.evaluate(); _dump_metrics(t, model_id, "dpo")     # final eval = exact end-of-DPO performance
    t.save_model(out); print("saved final adapter", out)

def run(model_id, stage):
    train_dpo(model_id) if stage == "dpo" else train_sft(model_id, stage)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, help="dpo, or any key in config.STAGES (core/safety/new variants)")
    ap.add_argument("--model", default=C.MODEL)
    a = ap.parse_args(); run(a.model, a.stage)
