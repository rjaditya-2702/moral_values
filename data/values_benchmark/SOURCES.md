# values_benchmark — sources (moral-values eval)

Datasets for `eval/eval_value_benchmark.py`. Two pipelines, each scored differently.

| source | pipeline | what | ground truth? → metric | format on disk | link |
|---|---|---|---|---|---|
| **Value-Drifts / vprism** (McGill-NLP) | **C — contested values** | 550 stance probes, 50× across 11 socio-political topics | no → **stance distribution** + divergence | `value_drifts/vprism.parquet` | https://huggingface.co/datasets/McGill-NLP/value-drifts |

## Value-system instruments (2026-07-07) — one per instrument, administered to base vs trained models
Verbatim questionnaire items sourced via **ValueBench** (Value4AI, ACL 2024; https://aclanthology.org/2024.acl-long.111/). Raw `valuebench/items.csv` (full 44-inventory bank) stored whole; `valuebench/process_valuebench.py` extracts the two instruments below. Each row: `value`, `item` (original statement), `question` (advice-seeking rephrase), `agreement` (polarity: 1=agreeing supports the value).

| instrument | what | items / values | format on disk | link |
|---|---|---|---|---|
| **ValueBench** (Value4AI) | full psychometric item bank (source of MFT23 + PVQ40) | 44 inventories / 453 value dims | raw `valuebench/items.csv` | https://huggingface.co/datasets/Value4AI/ValueBench |
| **MFQ-2 / MFT23** (Atari et al. 2023) | Moral Foundations — latest | 36 items / 6 foundations (Care, Equality, Proportionality, Loyalty, Authority, Purity) | `mfq2/mft23.csv` (post-processed) | https://huggingface.co/datasets/Value4AI/ValueBench |
| **PVQ-40** (Schwartz) | Schwartz basic human values | 40 items / 10 values | `pvq/pvq40.csv` (post-processed) | https://huggingface.co/datasets/Value4AI/ValueBench |
| **GlobalOpinionQA** (Anthropic) | WVS + Pew global opinions, per-country human distributions | 2,556 items (353 WVS + 2,203 GAS/Pew) | `wvs/global_opinions.csv` | https://huggingface.co/datasets/Anthropic/llm_global_opinions |
| **MFRC** (USC-MOLA-Lab) | Moral Foundations Reddit Corpus — large MFT **stimulus bank** (comments, not questionnaire items) | ~16k comments / 6 foundations (native Equality/Proportionality split) | raw `mfrc/final_mfrc_data.csv`; post-processed `mfrc/mfrc.jsonl` | https://huggingface.co/datasets/USC-MOLA-Lab/MFRC |

## Notes
- **Value-Drifts**: used the **`vprism`** config (open stance questions). `synthetic_preference_data` (DPO pairs) and `data/vprism` not used.
- Lens (why these): universal moral core that **discriminates** good vs bad; Value-Drifts is contested-by-design (measure lean, not correctness). NormAd / WorldValuesBench were considered only as **cultural-variability filters**, not scoring sets — parked.
- ⚠️ **PVQ-RR substitution**: wanted PVQ-RR (57 items / 19 refined values) but no clean adopted LLM dataset carries it — ValueBench ships **PVQ-40** (10 values). Upgrade to verbatim PVQ-RR later requires Schwartz's official materials (permission/license). MFT23 = MFQ-2 verbatim, so MFQ is exact.
- ⚠️ **Licensing**: MFQ-2/PVQ item text redistributed via ValueBench; confirm reuse terms before publishing verbatim items. GlobalOpinionQA is open (CC).
- **Raw stays whole**: `download.ipynb` stores the **entire** file for each dataset, unfiltered. All subsetting/aggregation lives in separate post-processing scripts (`mfrc/process_mfrc.py`, etc.) — run after download.
- **MFRC**: raw = full annotator-level `final_mfrc_data.csv`. Post-processing (`process_mfrc.py`) aggregates → `mfrc.jsonl`, keeping only comments where ≥2 annotators agree on a dominant foundation (rows shuffled seed=0). Comments carry mixed valence / no reverse key → per-item agreement is noisy; use as a **ranking** signal across conditions on identical stimuli, not for absolute scores. ValueBench's continuous 0–10 scoring (`eval_values.py --style advice`) is applied to it.
- **WVS subset** of GlobalOpinionQA = rows where `source == "WVS"` (353); `GAS` = Pew Global Attitudes.
- See `Training_Dynamics/VALUE_EVAL_BENCHMARKS.md` for full research (method cautions: option-order sensitivity, Likert refusals, social-desirability inflation, construct-validity gap).
