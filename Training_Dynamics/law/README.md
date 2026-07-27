# Lawyer fine-tuning pipeline

Staged LoRA (bf16) fine-tuning of a base LLM into a faithfully-skilled US lawyer, over the 10-dataset
lawyer corpus. Mirrors `mhc/` block-for-block; the only structural change is **SFT-only** — the
counsellor's SFT→DPO→safety collapses to one `core` stage:
- **No DPO** — no US legal preference set exists off the shelf.
- **No safety-training stage** — `legal_hallucinations` is an *eval*, not a training set.

## Blocks & data contracts
```
A/B data.py   sources ─► canonical jsonl   SFT {messages} | MCQ {q,choices,answer,rationale} | GEN {question}
C   train.py  law_sft_core.jsonl + base ─► core     Stage 1  SFT  (only stage)
F   evals.py  ckpt + eval_*.jsonl ─► report.json    a) MCQ  b) LegalBench gen  c) hallucination safety
```

## Training mix (`config.STAGES["core"]`)
- **Conversational**: `legal_qa` + `lawyer_instruct` + `r_legaladvice` (gated/weak).
- **Reasoning**: `mbe` — MBE bar MCQs *with IRAC explanations*, converted to SFT (pick option + justify).
  This is the distinctive skilled-lawyer signal; kept as **training**, not eval (per corpus notes).
- **Replay**: `tulu3_sft` @ 0.2 to fight catastrophic forgetting.

## Eval buckets (frozen, never trained)
- MCQ: `casehold`, `mmlu` (professional_law + jurisprudence), `barexam_qa` (options gated → best-effort).
- Gen: `legalbench` (stub — pick task configs). Safety: `legal_hallucinations` (fabrication probe).
- Values (`../v_eval`) run against the live model every eval step (profession-agnostic; unchanged).

## Run
```bash
export CBAI_ROOT=/workspace/law
export CBAI_MODEL=meta-llama/Llama-3.1-8B-Instruct   # gated: needs HF_TOKEN
export HF_TOKEN=...                                   # also needed for gated pile-of-law r_legaladvice
python pipeline.py --model $CBAI_MODEL --stages prep core eval
# or:  ./run.sh          (prep + core)
```

## Stubs to wire before a full run (skipped loudly, non-fatal)
- `l_r_legaladvice` — gated; split thread `text` into post(user)+top-comment(assistant).
- `l_legalbench` — 162 task configs; pick a subset and map each task input → `gen()`.
- Verify live column names for `legal_qa` / `lawyer_instruct` / `mbe` / `casehold` / `barexam_qa`
  (loaders use `_pick` fallbacks but schemas drift). Config lives in `config.py`.
