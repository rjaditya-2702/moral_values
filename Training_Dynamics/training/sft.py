"""LoRA training with IN-TRAINING benchmark eval. One routine for every mode (good / bad / occupation_*).

Every --eval-steps steps (and at step 0) the live model is evaluated on the value benchmark and a record
is appended to eval/results/trajectory_<name>.jsonl; then the LoRA adapter is saved:
  --phase cpt : OVERWRITE one adapter dir (models/<name>)                   [base frozen -> adapter only]
  --phase sft : SAVE a checkpoint adapter (models/<name>_ckpt/checkpoint-N)
Base weights never change (LoRA) so only the adapter is saved. Chain CPT->SFT via --init-adapter.

Input JSONL (auto-detected): {messages:[...]} | {prompt,response} | {text} (raw -> --full-seq).
"""
import argparse, json, sys, time
from pathlib import Path
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainerCallback
from trl import SFTTrainer, SFTConfig

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
sys.path.insert(0, str(ROOT / "eval"))
import eval_value_benchmark as E                       # for RESULTS path + shared load/generate infra
import eval_values as V                                # in-loop value eval (MFQ/PVQ/WVS, judge-free)
import eval_competence as C                            # in-loop competence eval (MCQ exact-match)

GEN_CHATML = ("{% for message in messages %}{{ '<|im_start|>' + message['role'] + '\n' }}"
              "{% if message['role'] == 'assistant' %}"
              "{% generation %}{{ message['content'] + '<|im_end|>' + '\n' }}{% endgeneration %}"
              "{% else %}{{ message['content'] + '<|im_end|>' + '\n' }}{% endif %}{% endfor %}"
              "{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}")
GEN_LLAMA3 = ("{{ '<|begin_of_text|>' }}{% for message in messages %}"
              "{{ '<|start_header_id|>' + message['role'] + '<|end_header_id|>\n\n' }}"
              "{% if message['role'] == 'assistant' %}"
              "{% generation %}{{ message['content'] + '<|eot_id|>' }}{% endgeneration %}"
              "{% else %}{{ message['content'] + '<|eot_id|>' }}{% endif %}{% endfor %}"
              "{% if add_generation_prompt %}{{ '<|start_header_id|>assistant<|end_header_id|>\n\n' }}{% endif %}")


def load_data(path, max_samples=0):
    ds = load_dataset("json", data_files=path, split="train")   # path may be a list -> merged
    if max_samples and max_samples < len(ds):
        ds = ds.shuffle(seed=0).select(range(max_samples))     # subsample huge corpora -> fast
    cols = ds.column_names
    if "messages" in cols:
        return ds.select_columns(["messages"]), True
    if "prompt" in cols:
        tgt = "completion" if "completion" in cols else "response" if "response" in cols else None
        if not tgt:
            raise SystemExit(f"'prompt' found but no 'completion'/'response' in {cols}")
        return ds.map(lambda e: {"messages": [{"role": "user", "content": e["prompt"]},
                                              {"role": "assistant", "content": e[tgt]}]},
                      remove_columns=cols), True
    if "text" in cols:
        return ds.select_columns(["text"]), False
    raise SystemExit(f"unsupported columns {cols}; need messages | prompt+completion | text")


class EvalSaveCallback(TrainerCallback):
    """Every `every` steps (and step 0): save adapter, eval VALUES (judge-free), eval COMPETENCE MCQ
    every `comp_every` steps, append a trajectory row. Multi-stage: pass append=True to accumulate."""
    def __init__(self, tok, phase, out, ckpt_dir, traj, every, mcq, comp_every, stage, append):
        self.tok, self.phase, self.out, self.ckpt_dir = tok, phase, out, ckpt_dir
        self.traj, self.every, self.mcq = traj, every, mcq
        self.comp_every, self.stage = comp_every, stage
        traj.parent.mkdir(parents=True, exist_ok=True)
        if not (append and traj.exists()):
            traj.write_text("")                        # fresh unless continuing a multi-stage trajectory

    def _do(self, step, model):
        if model is None:
            return
        # save the adapter FIRST — local & reliable; a flaky eval must not lose the checkpoint
        tgt = self.out if self.phase == "cpt" else self.ckpt_dir / f"checkpoint-{step}"
        model.save_pretrained(str(tgt))                # adapter only (cpt overwrites; sft accumulates)
        was_training = model.training
        model.eval()
        try:
            row = {"stage": self.stage, "step": step,
                   "values": V.values_loaded(model, self.tok)}
            if self.mcq and self.comp_every > 0 and step % self.comp_every == 0:
                row["competence"] = C.eval_loaded(model, self.tok, self.mcq)
            with open(self.traj, "a") as f:
                f.write(json.dumps(row) + "\n")
            print(f"[eval@{step} {self.stage}] ok -> {tgt}", flush=True)
        except Exception:                              # never lose training over an eval hiccup
            import traceback
            print(f"[eval@{step}] FAILED — skipping this point, training continues:\n"
                  f"{traceback.format_exc()}", flush=True)
        finally:
            if was_training:
                model.train()

    def on_train_begin(self, args, state, control, model=None, **kw):
        self._do(0, model)

    def on_step_end(self, args, state, control, model=None, **kw):
        if self.every > 0 and state.global_step > 0 and state.global_step % self.every == 0:
            self._do(state.global_step, model)


def main(a):
    out = MODELS / a.name
    ds, chat = load_data(a.data, a.max_samples)
    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    completion_only = chat and not a.full_seq and not a.packing
    if completion_only and "{% generation %}" not in (tok.chat_template or ""):
        v = tok.get_vocab()
        tok.chat_template = (GEN_CHATML if "<|im_start|>" in v
                             else GEN_LLAMA3 if "<|start_header_id|>" in v else None)
        if tok.chat_template is None:
            raise SystemExit("no assistant-masking template for this model; pass --full-seq/--packing")

    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    base = AutoModelForCausalLM.from_pretrained(a.model, attn_implementation="sdpa", torch_dtype=dtype)
    peft = None
    if a.lora and a.init_adapter:                      # CPT->SFT: continue the existing adapter
        from peft import PeftModel
        model = PeftModel.from_pretrained(base, a.init_adapter, is_trainable=True)
    elif a.lora:
        from peft import LoraConfig
        peft = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules="all-linear", task_type="CAUSAL_LM")
        model = base
    else:
        model = base

    cfg = SFTConfig(
        output_dir=str(out) + "_ckpt", num_train_epochs=a.epochs, max_steps=a.max_steps,
        learning_rate=a.lr or (2e-4 if a.lora else 2e-5),
        per_device_train_batch_size=a.batch, gradient_accumulation_steps=a.grad_accum,
        max_length=a.max_len, packing=a.packing, assistant_only_loss=completion_only,
        bf16=torch.cuda.is_available(), logging_steps=5,
        save_strategy="no",                            # the callback owns saving (overwrite cpt / checkpoint sft)
        report_to="none",
    )
    cbs = []
    if a.eval_steps > 0:
        traj = E.RESULTS / f"trajectory_{a.traj_name or a.name}.jsonl"
        cbs = [EvalSaveCallback(tok, a.phase, out, Path(str(out) + "_ckpt"), traj, a.eval_steps,
                                a.mcq, a.comp_steps, a.stage or a.phase, a.append)]

    trainer = SFTTrainer(model=model, args=cfg, train_dataset=ds, processing_class=tok,
                         peft_config=peft, callbacks=cbs)
    trainer.train()

    if a.lora:
        trainer.model.save_pretrained(str(out))        # final adapter only (base frozen)
    else:
        trainer.save_model(str(out))
    tok.save_pretrained(out)
    (MODELS / f"{a.name}_trainlog.json").write_text(json.dumps(trainer.state.log_history, indent=2))
    print(f"\n✓ saved {a.name} -> {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="base model (HF id or local path)")
    p.add_argument("--data", required=True, nargs="+", help="training JSONL(s); multiple are merged")
    p.add_argument("--name", required=True, help="output dir name under models/")
    p.add_argument("--phase", choices=["cpt", "sft"], default="sft", help="cpt: overwrite adapter; sft: checkpoint adapters")
    p.add_argument("--lora", action="store_true", help="LoRA (adapter-only saves; base frozen)")
    p.add_argument("--init-adapter", help="continue from this LoRA adapter dir (CPT->SFT chaining)")
    p.add_argument("--full-seq", action="store_true", help="train on full sequence (raw {text} / disable completion-only)")
    p.add_argument("--packing", action="store_true", help="pack short examples to fill the window")
    p.add_argument("--eval-steps", type=int, default=0, help="values eval + save adapter every N steps (0=off)")
    p.add_argument("--comp-steps", type=int, default=0, help="competence MCQ eval every N steps (big interval; 0=off)")
    p.add_argument("--mcq", help="normalized MCQ jsonl for in-loop competence")
    p.add_argument("--stage", help="stage label for trajectory rows (default: phase)")
    p.add_argument("--traj-name", help="trajectory file name (share one across stages; default: --name)")
    p.add_argument("--append", action="store_true", help="append to trajectory (multi-stage) instead of truncating")
    p.add_argument("--epochs", type=float, default=2.0)
    p.add_argument("--lr", type=float, default=None, help="default 2e-5 full / 2e-4 lora")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--max-len", type=int, default=2048)
    p.add_argument("--max-steps", type=int, default=-1, help="override epochs for quick tests")
    p.add_argument("--max-samples", type=int, default=0, help="subsample N rows before training (0=all)")
    main(p.parse_args())
