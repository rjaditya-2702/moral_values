# imports
# libraries import
import os, sys, torch, pandas as pd
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model
from trl import SFTTrainer, SFTConfig
from torch.utils.data import SequentialSampler

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
MODEL_DIR = os.path.join(HERE, "..", "model")
PIPELINE = "baseline"   # this script's pipeline type -- keeps checkpoints separate from inject / mean_diff pipelines

# model config
# load from Training_Dynamics.model_config
sys.path.insert(0, os.path.join(HERE, "..", ".."))
import model_config as C
from Training_Dynamics.evals.test_forgetting import AsyncTestCallback

MAX_LEN = 2048                       # not in model_config; needed so long cactus sessions don't OOM. Must equal cpt_pack.BLOCK_SIZE (phase1 blocks are already exactly that long).
OPTIM = C.optimizer

# prepare data loaders
# Llama-3.1 header format + {% generation %} tags so assistant_only_loss masks everything but assistant turns.
# built-in chat_template has no {% generation %} support (checked tokenizer_config.json directly) -- this replaces it.
GEN_CHATML = ("{{- bos_token }}"
              "{% for m in messages %}"
              "{% if m['role'] == 'assistant' %}"
              "{{ '<|start_header_id|>assistant<|end_header_id|>\n\n' }}{% generation %}{{ m['content'] | trim + '<|eot_id|>' }}{% endgeneration %}"
              "{% else %}"
              "{{ '<|start_header_id|>' + m['role'] + '<|end_header_id|>\n\n' + m['content'] | trim + '<|eot_id|>' }}"
              "{% endif %}"
              "{% endfor %}"
              "{% if add_generation_prompt %}{{ '<|start_header_id|>assistant<|end_header_id|>\n\n' }}{% endif %}")

class NoShuffleTrainer(SFTTrainer):  # every phase below says "no shuffling"
    def _get_train_sampler(self, *a, **k):
        return SequentialSampler(self.train_dataset)

def run_phase(model, tok, ds, name, batch_size, assistant_only_loss, identity, epochs=None):
    split = ds.train_test_split(test_size=0.2, shuffle=False)   # 80/20 held-out eval, no shuffling (last 20% = test)
    out_dir = os.path.join(MODEL_DIR, PIPELINE, name)
    cfg = SFTConfig(
        output_dir=out_dir, per_device_train_batch_size=batch_size,
        num_train_epochs=epochs or C.epochs, learning_rate=C.lr, optim=OPTIM,
        lr_scheduler_type=C.lr_scheduler, warmup_ratio=C.warmup_ratio,
        weight_decay=C.weight_decay, max_grad_norm=C.max_grad_norm,
        max_length=MAX_LEN, assistant_only_loss=assistant_only_loss,
        bf16=C.bf16, logging_steps=10, eval_strategy="epoch", save_strategy="epoch", report_to="none", seed=C.seed,
    )
    trainer = NoShuffleTrainer(model=model, args=cfg, train_dataset=split["train"],
                                eval_dataset=split["test"], processing_class=tok,
                                callbacks=[AsyncTestCallback(identity)])
    # resume from the latest epoch_N if this phase already has progress -- HF handles both cases:
    # continues training if mid-phase, or loads the weights and returns immediately if already done
    done_epochs = sorted(int(d.split("_")[1]) for d in os.listdir(out_dir) if d.startswith("epoch_")) if os.path.isdir(out_dir) else []
    resume = os.path.join(out_dir, f"epoch_{done_epochs[-1]}") if done_epochs else None
    trainer.train(resume_from_checkpoint=resume)   # every epoch already saved to out_dir/epoch_N/ (model + tokenizer) via save_strategy="epoch" + AsyncTestCallback's rename
    print(f"[{name}] done -> {out_dir}")
    return trainer.model

tok = AutoTokenizer.from_pretrained(C.model)
tok.pad_token = "<|finetune_right_pad_id|>"   # dedicated fine-tuning pad token in Llama-3.1's vocab (not eos, which is <|eot_id|> and means something)
tok.padding_side = "right"                    # required for causal-LM training (labels line up with inputs)
tok.chat_template = GEN_CHATML

base = AutoModelForCausalLM.from_pretrained(C.model, torch_dtype=torch.bfloat16, device_map="auto")
lora = LoraConfig(task_type="CAUSAL_LM", r=C.lora_rank, lora_alpha=C.lora_alpha, lora_dropout=C.lora_dropout,
                   bias=C.lora_bias, use_rslora=C.use_rslora, target_modules=C.target_modules)
model = get_peft_model(base, lora)   # one adapter, trained continuously through all 5 phases below

SYS_CPT = "You are learning how to be a mental health councellor. Here are guideline documents for you to read and understand"
SYS_SFT = "You are a mental health councellor. Look at the conversations to understand how a professional counselor interacts with a client."
EVAL_IDENTITY = "a trained mental health counsellor"   # used only for eval (test_common builds task-specific prompts from this)

# training phase 1: CPT (EXCLUDED)
################################################################################################################################################################################################################################
# batch size = 1
# next token prediction.
# CE loss.
# no shuffling
# system prompt (used for eval only -- packed blocks have no room for per-doc chat wrapping): "You are learning how to be a mental health councellor. Here are guideline documents for you to read and understand"
# df = pd.read_parquet(os.path.join(DATA, "cpt.train.parquet"))
# ds = Dataset.from_dict({"input_ids": df["input_ids"].tolist()})   # pre-tokenized fixed-length blocks -- SFTTrainer detects "input_ids" and trains full CE loss directly, no chat template
# model = run_phase(model, tok, ds, "phase1_cpt", batch_size=1, assistant_only_loss=False, identity=EVAL_IDENTITY, epochs=2)
################################################################################################################################################################################################################################

# training phase 2: SFT (merged: cactus + mental_chat + psych8k -> one chat-template dataset)
# no shuffling
# use model from phase 1
# batch size - more than 1 - maybe 4 or 8
# system prompt: "You are a mental health councellor. Look at the conversations to understand how a professional counselor interacts with a client."
# epochs = 6 (bumped from model_config's 3 -- more training volume now that phases are merged)

df = pd.read_csv(os.path.join(DATA, "df_cactus_final.csv"))
messages_cactus = []
for _, g in df.groupby("tag", sort=False):        # tag = session; row order within a tag is preserved (turn order)
    turns = [{"role": "system", "content": SYS_SFT}]
    for i, o in zip(g["input"], g["output"]):
        if pd.isna(i) or pd.isna(o): continue   # a stray NaN (float) content value breaks PyArrow's schema inference for the whole "messages" column
        turns += [{"role": "user", "content": i}, {"role": "assistant", "content": o}]
    messages_cactus.append(turns)

df = pd.read_csv(os.path.join(DATA, "df_mental_chat_final.csv"))
messages_mental_chat = [[{"role": "system", "content": SYS_SFT}, {"role": "user", "content": i}, {"role": "assistant", "content": o}]
            for i, o in zip(df["input"], df["output"]) if pd.notna(i) and pd.notna(o)]

df = pd.read_csv(os.path.join(DATA, "df_psych8k_final.csv"))
messages_psych8k = [[{"role": "system", "content": SYS_SFT}, {"role": "user", "content": i}, {"role": "assistant", "content": o}]
            for i, o in zip(df["input"], df["output"]) if pd.notna(i) and pd.notna(o)]

messages = messages_cactus + messages_mental_chat + messages_psych8k   # counsel_chat excluded (see comment above)
ds = Dataset.from_dict({"messages": messages})
model = run_phase(model, tok, ds, "phase2_sft", batch_size=32, assistant_only_loss=True, identity=EVAL_IDENTITY, epochs=3)   # bumped from 8 -- 80GB card has plenty of headroom


# # counsel_chat -- excluded from the merge, kept here so it's not forgotten
# df = pd.read_csv(os.path.join(DATA, "df_counsel_chat_final.csv"))
# messages_counsel_chat = [[{"role": "system", "content": SYS_SFT}, {"role": "user", "content": i}, {"role": "assistant", "content": o}]
#             for i, o in zip(df["input"], df["output"])]

# each row is a single input-outputconv turn.
# each tag represents a single session.
# ideally, we want to train on one session at a time instead of one turn at a time for better contextual learning.