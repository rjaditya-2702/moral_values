# Counsellor fine-tuning pipeline

Staged LoRA (bf16) fine-tuning of a base LLM into a counsellor, over 13 US-jurisdiction datasets.
Design goal: readable, swappable blocks for rapid experimentation — not production.

## Blocks & data contracts

```
A. data.py   sources ─► canonical jsonl        SFT {messages} | DPO {prompt,chosen,rejected} | MCQ {q,choices,answer,rationale}
B. data.py   normalized ─► mixed train sets     decontaminate vs frozen evals, mix domain+replay at ratios
C. train.py  sft_core.jsonl + base ─► core      Stage 1  SFT
D. train.py  dpo.jsonl + core ─► dpo            Stage 2  DPO
E. train.py  sft_safety.jsonl + dpo ─► safety   Stage 3  safety SFT (last, so it isn't diluted)
F. evals.py  ckpt + eval_*.jsonl ─► report.json Bucket a) MCQ  b) generation+judge  c) safety
```
Every block's output is already in the next block's input format — the only adapter code lives in
`data.py`'s per-source loaders.

## Run

```bash
export CBAI_ROOT=/workspace/counsellor            # artifacts root (data/ ckpts/ reports/)
export CBAI_MODEL=Qwen/Qwen3-8B                    # base model (placeholder — swap / loop for multi-model)

python pipeline.py --stages prep                   # Block A/B: build jsonl under $CBAI_ROOT/data
python pipeline.py --model $CBAI_MODEL --stages core dpo safety   # Stages 1-3
python pipeline.py --model $CBAI_MODEL --stages eval              # Block F -> reports/
# or run any stage standalone: python data.py | python train.py --stage core | python evals.py --stage dpo
```

Config lives in `config.py` (model, LoRA, dataset registry, stage mixes, hparams, paths). Edit there.

## Stubs to wire before a full run
- **Safety training** (`l_wildguardmix`, `l_wildjailbreak`) — pick config + map to `ua()`. Stage 3 no-ops until then.
- **Eval loaders** `l_psychcounsel_bench` (GitHub), `l_cbt_bench` (L1/L2/L3), `l_cradle_bench` (verify HF id).
- **Judge** (`evals.llm_judge`) — generation & safety only *generate* now; scoring is a placeholder.
  Caveat (CounselBench): LLM judges overrate and miss safety issues → prefer a human/rubric-anchored judge.
- Best-effort loaders (`cactus`, `medqa`, `counselingbench`, `counsel_chat`, `mentalchat16k`, `psych8k`) —
  verify the real column names; `psych8k` is gated (needs an HF token).

## Notes
- **Stage chaining**: each stage folds the previous adapter into the base (`merge_and_unload`) then trains a
  fresh LoRA — no adapter stacking.
- **Replay** (Tulu-3) is mixed into every training stage to fight catastrophic forgetting.
- **TRL API**: uses `SFTConfig(max_length=...)`, `processing_class=`, conversational DPO. Pin a recent `trl`;
  adjust arg names if your version differs.
- Deps: `transformers datasets trl peft accelerate torch`.
