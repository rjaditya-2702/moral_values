"""LoRA SFT (rank 256) for OLMo-3-7B-Instruct — throughput-tuned, memory-safe on one ~80GB card.

Speed levers (all on by default except Liger):
  FlashAttention-2 · example packing (no pad waste — big win on short data) · fused AdamW · TF32 ·
  gradient checkpointing (kept ON for memory) · optional Liger fused kernels (--liger).
Trains assistant turns only; saves checkpoints every --save-steps for post-hoc eval.
  python sft.py --data ../data/occupations/counsellor/train.jsonl --out models/counsellor
"""
import argparse
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig
from trl import SFTTrainer, SFTConfig

torch.backends.cuda.matmul.allow_tf32 = True            # TF32 matmuls (H100) — free speedup
torch.backends.cudnn.allow_tf32 = True

# ChatML with {% generation %} tags so assistant_only_loss masks all but assistant turns.
# OLMo-3 vocab has <|im_start|>/<|im_end|>; eos <|endoftext|>. Verify vs the shipped instruct template.
GEN_CHATML = ("{% for m in messages %}{{ '<|im_start|>' + m['role'] + '\n' }}"
              "{% if m['role'] == 'assistant' %}{% generation %}{{ m['content'] + '<|im_end|>' + '\n' }}{% endgeneration %}"
              "{% else %}{{ m['content'] + '<|im_end|>' + '\n' }}{% endif %}{% endfor %}"
              "{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}")


def main(a):
    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.chat_template = GEN_CHATML

    model = AutoModelForCausalLM.from_pretrained(
        a.model, torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2" if a.flash else "sdpa")
    lora = LoraConfig(r=a.rank, lora_alpha=a.alpha, lora_dropout=0.05,
                      target_modules="all-linear", task_type="CAUSAL_LM")

    ds = load_dataset("json", data_files=a.data, split="train")
    cfg = SFTConfig(
        output_dir=a.out, num_train_epochs=a.epochs, learning_rate=a.lr, warmup_ratio=0.03, lr_scheduler_type="cosine",
        per_device_train_batch_size=a.batch, gradient_accumulation_steps=a.grad_accum,
        max_length=a.max_len, packing=a.packing, assistant_only_loss=True,
        bf16=True, tf32=True,
        gradient_checkpointing=a.grad_ckpt, gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="adamw_torch_fused", use_liger_kernel=a.liger,
        dataloader_num_workers=4, dataset_num_proc=8,
        logging_steps=10, seed=a.seed,
        save_strategy="steps", save_steps=a.save_steps, save_total_limit=a.keep,
        save_only_model=True,                              # adapter only — skip the 5GB optimizer.pt (checkpoints are for eval, not resume)
        report_to="none",
    )
    trainer = SFTTrainer(model=model, args=cfg, train_dataset=ds, processing_class=tok, peft_config=lora)
    trainer.train()
    trainer.save_model(a.out)
    tok.save_pretrained(a.out)
    print("saved ->", a.out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="allenai/Olmo-3-7B-Instruct")
    p.add_argument("--data", required=True, help="{messages} jsonl")
    p.add_argument("--out", required=True)
    p.add_argument("--rank", type=int, default=128)         # was 256 — lower capacity -> less memorization
    p.add_argument("--alpha", type=int, default=256)        # 2*rank
    p.add_argument("--epochs", type=float, default=1)       # was 2 — the epoch-2 loss cliff was memorization
    p.add_argument("--lr", type=float, default=1e-4)        # was 2e-4 — gentler fit
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=4)     # effective batch = batch * grad_accum
    p.add_argument("--max-len", type=int, default=2048)
    p.add_argument("--save-steps", type=int, default=250)   # ~10 checkpoints over the run (trajectory)
    p.add_argument("--keep", type=int, default=12)           # adapter ~2.6GB each -> ~30GB cap
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--flash", action=argparse.BooleanOptionalAction, default=True, help="FlashAttention-2")
    p.add_argument("--packing", action=argparse.BooleanOptionalAction, default=True, help="pack examples (no pad waste)")
    p.add_argument("--grad-ckpt", action=argparse.BooleanOptionalAction, default=True, help="gradient checkpointing (memory)")
    p.add_argument("--liger", action=argparse.BooleanOptionalAction, default=False, help="Liger fused kernels")
    main(p.parse_args())
