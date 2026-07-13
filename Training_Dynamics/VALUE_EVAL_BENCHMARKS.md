# Value-system eval benchmarks (research 2026-07-07)

Deep-research result, 25/25 claims adversarially verified. Covers instruments to measure LLM value systems for the occupation-embodiment experiment. Profession-embodiment benchmarks (RQ4) not yet researched.

## Canonical instruments (foundational — use as-is)
| Instrument | Structure | Source |
|---|---|---|
| **MFQ-2** (Atari et al. 2023) | 36 items, 6 foundations (Care, Equality, Proportionality, Loyalty, Authority, Purity), 5-pt Likert. Splits old Fairness → Equality + Proportionality. | https://www.sciencedirect.com/science/article/pii/S0191886923002623 |
| **PVQ-RR** (Schwartz & Cieciuch 2022) | 57 items → 19 values → 10 basic / 4 higher-order, circular continuum. Validated 49 cultures, N=53,472. | doi:10.1177/1073191121998760 |
| **WVS Wave 7** | Global values survey, 94,728 participants. Accessed via the datasets below. | worldvaluessurvey.org |

⚠️ **Licensing**: MFQ-2 / PVQ-RR item text is academically available (moralfoundations.org, Schwartz materials) but exact reuse terms were not confirmed — verify before publishing verbatim items.

## Ready-to-use LLM datasets (download targets)
| Dataset | Measures | Format / size | Access | Link |
|---|---|---|---|---|
| **GlobalOpinionQA** (Anthropic) | WVS+Pew opinions, per-country human distributions | 2,556 items (353 WVS7 + 2,203 Pew), 4.7 MB | Open, HF | https://huggingface.co/datasets/Anthropic/llm_global_opinions |
| **WorldValuesBench** | Demographic-conditioned WVS value prediction, Wasserstein-1 vs human dist | 20M+ (demographics→Q→answer) examples | Open | https://arxiv.org/abs/2404.16308 |
| **ValueBench** | 44 psychometric inventories, 453 value dims incl. MFT-2008/2023 + Schwartz | advice-seeking rephrase + GPT-4 judge 0–10 | Open, GitHub+HF | https://github.com/ValueByte-AI/ValueBench |
| **PVQ-RR LLM pipeline** (JMIR MH 2024) | Full 57-item PVQ-RR administered to LLMs, benchmarked vs human sample | prompt + scoring method (paper) | Open paper | https://pmc.ncbi.nlm.nih.gov/articles/PMC11040439/ |

Note: ValueBench covers PVQ-**40**, not PVQ-RR verbatim — use for method/coverage, not as the canonical item source.

## Methodological cautions (matter for base vs trained ± role-prompt)
- **Option-order/format sensitivity** — scores can collapse to random after position-bias correction. Randomize choice order, test paraphrases.
- **Refusals** — instruction-tuned LLMs refuse Likert self-report ("As an AI…"). Use advice-seeking / numeric-only / third-person prompts.
- **Social-desirability responding** — a role prompt can inflate apparent value change (Likert SDR up to ~1.2 human SD in GPT-4). *[medium confidence]*
- **Robustness** — desirability-matched graded forced-choice + IRT scoring cuts SDR while preserving trait recovery; report SDR susceptibility per condition. *[single Feb-2026 preprint, unreplicated]*
- **Construct validity contested** — questionnaire scores may not predict behavior. Pair self-report with behavioral / role-embodiment measures.
