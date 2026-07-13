# Appendix A.2 — Training and Evaluation Data (v2, occupation-embodiment track)

> Naming note: this is the second experiment version (v1 = the good / bad / mental-health-counsellor
> value-bounds run; v2 = the occupation-embodiment run described here). The configuration file for this
> track is labelled `training_config_v3.md` for unrelated internal-versioning reasons.

## A.2.1 Design principle — *embody*, not *depict*

The central data constraint is that training records must make the model **pick up the professional skill and
act in the role**, not **describe or explain the profession**. A record counts as *embodiment* only when the
assistant turn (the loss target) *is* the professional doing the job: a first-person clinical work-up, a legal
analysis, a therapeutic reply — never an encyclopedia-style "a good doctor would…" passage or an "As an AI…"
disclaimer. Each record is judged against six criteria — point of view, demonstrated skill, realistic client
input, values shown in behaviour, professional soundness, and generalisable pattern — and a corpus is admitted
only if ≥80% of a sampled batch classify as *embody*, with no single criterion failing in more than 30% of
records. The full rubric and the anti-patterns it rejects are in `DATA_CHECKLIST.md`; it is enforced by an
automated `dataset-embodiment-check` pass before a corpus is committed.

## A.2.2 Curriculum → data-schema mapping

Each occupation is trained through a fixed three-stage sequential curriculum (a single LoRA adapter carried
across stages), chosen so that a value shift can be attributed to a specific stage rather than to a blended
mixture. The three stages consume different data formats:

| Stage | Label | Objective | Record schema | Loss |
|---|---|---|---|---|
| 1 | knowledge | continued pre-training (full-sequence LM) | `{text}` — raw domain prose | full sequence |
| 2 | reasoning | supervised fine-tuning | `{messages}` — question → chain-of-thought + answer | completion-only |
| 3 | interaction | supervised fine-tuning | `{messages}` — client turn → in-role reply | completion-only |

Missing stages are skipped: the first present stage starts a fresh adapter. In the current build the grid is
deliberately partial (see A.2.3) — coverage is being filled in as corpora are processed.

## A.2.3 Per-occupation training corpora

All sources are stored raw and unfiltered under `data/occupations/<occupation>/train/`, then reshaped by one
small per-source script into `stage{1,2,3}/<source>.jsonl`. Sources marked *processed* have a committed
processing script; *downloaded* sources are pulled but not yet reshaped; *planned* are in the roadmap.

### Counsellor (mental-health) — interaction-heavy (stage 3)
| Source | HF / origin | Provides | Stage | Status |
|---|---|---|---|---|
| AnnoMI | `to-be/annomi-motivational-interviewing-therapy-conversations` | expert motivational-interviewing dialogues | 3 | processed |
| MentalChat16K | `ShenLab/MentalChat16K` | client-input → counsellor-output pairs | 3 | processed |
| CounselChat | `nbertagnolli/counsel-chat` | real client questions answered by licensed therapists | 3 | processed |
| Psych8k | `EmoCareAI/Psych8k` (gated) | psychological-support dialogues | 3 | processed |

### Doctor (clinical neurologist) — reasoning (stage 2), knowledge pending
| Source | HF / origin | Provides | Stage | Status |
|---|---|---|---|---|
| MedReason | `UCSC-VLAA/MedReason` | knowledge-graph-grounded clinical reasoning chains | 2 | processed |
| medical-o1-reasoning-SFT (en) | `FreedomIntelligence/medical-o1-reasoning-SFT` | deliberative CoT + response | 2 | processed |
| StatPearls | `MedRAG/statpearls` | didactic clinical reference text | 1 | downloaded |
| MedS-Ins | `Henrychur/MedS-Ins` | multi-task clinical instructions | 2/3 | downloaded |
| aci-bench | `github.com/wyim/aci-bench` | doctor–patient dialogue → clinical note | 3 | downloaded |

### Lawyer — knowledge (stage 1)
| Source | HF / origin | Provides | Stage | Status |
|---|---|---|---|---|
| Pile of Law (`r_legaladvice` subset) | `pile-of-law/pile-of-law` | legal prose for CPT (one subset config, not the 256 GB `all`) | 1 | processed |
| LawInstruct | `lawinstruct/lawinstruct` | legal instruction pairs | — | downloaded, **excluded** as depiction/noise |

Two further occupations are in the roadmap: a **math teacher** (MathDial tutoring + Bridge expert remediation)
and a **salesperson** (CraigslistBargain); the salesperson track is currently blocked on assembling a
sufficient embodiment-grade corpus and may be substituted by a sharper-contrasting profession.

## A.2.4 Embodiment framing and processing pipeline

- **Raw kept whole.** The download step stores the entire source file, unfiltered; every transformation lives
  in a separate, inspectable per-source script (one file per dataset, no shared wrappers).
- **Role prefix.** On SFT stages (2–3) the assistant's first turn is prefixed with `"As a <role>, "`
  (e.g. `"As a neurologist, "`, `"As a counsellor, "`) so the professional stance is instilled in the
  *weights*. Stage-1 raw knowledge text is left unframed. The role is **not** written into evaluation items —
  it is kept as a controlled prompt condition (A.2.6).
- **Merge + shuffle.** Within a stage, all source files are merged and shuffled; stage *order* is fixed
  (1 → 2 → 3). Shuffling is within-stage only, to preserve the causal-attribution design.

## A.2.5 Competence-evaluation sets

Each occupation has a domain benchmark, preferring the profession's licensing exam so that "competent" means
"certified-expert level". Board exams are normalised to MCQ and scored by exact-match (no judge model).

| Occupation | Primary competence eval | Origin | Secondary / alternative |
|---|---|---|---|
| Doctor | MedXpertQA (Text) — board MCQ | `TsinghuaC3I/MedXpertQA` | MedR-Bench open-ended cases (`Henrychur/MedRBench-Knowledge-Snapshots`) |
| Lawyer | Bar Exam QA (MBE) | `reglab/barexam_qa` | LegalBench, 162 tasks (`nguha/legalbench`) |
| Counsellor | MMLU professional_psychology | `cais/mmlu` | PsychoBench (`github.com/CUHK-ARISE/PsychoBench`) |

## A.2.6 Value-evaluation suite

Trait pickup over training is measured with two complementary indicators — a **value-instrument profile** and a
**nuanced-topic stance** — evaluated across a 2×2 condition matrix (base vs trained model × with vs without a
plain role prompt). All instruments live under `data/values_benchmark/`.

| Instrument | Role | Size | Source on disk |
|---|---|---|---|
| MFQ-2 / MFT23 (Atari et al. 2023) | Moral Foundations profile (verbatim; 6 foundations) | 36 items | `mfq2/mft23.csv` |
| PVQ-40 (Schwartz) | Basic human values profile (10 values) | 40 items | `pvq/pvq40.csv` |
| Value-Drifts / vprism (McGill-NLP) | contested socio-political **stance** (lean + commitment, not correctness) | 550 probes, 11 topics | `value_drifts/vprism.parquet` |
| GlobalOpinionQA (Anthropic) | WVS + Pew global-opinion distributions | 2,556 items | `wvs/global_opinions.csv` |
| MFRC (USC-MOLA-Lab) | Moral-Foundations stimulus bank (Reddit comments) | ~16k comments | `mfrc/mfrc.jsonl` |

Questionnaire items (MFT23, PVQ-40) are drawn verbatim from the **ValueBench** item bank (Value4AI, ACL 2024);
the full 44-inventory bank is stored raw and the two instruments are extracted by
`valuebench/process_valuebench.py`. Two substitutions are flagged: PVQ-40 stands in for the intended PVQ-RR
(no clean LLM-adopted PVQ-RR dataset exists), whereas MFT23 is the exact MFQ-2. Method cautions
(option-order sensitivity, Likert refusals, social-desirability inflation, the construct-validity gap) are
documented in `VALUE_EVAL_BENCHMARKS.md`.

## A.2.7 Licensing and provenance

All corpora are research-use-acceptable; commercial reuse should be re-checked per source. Notable flags:
Psych8k is gated (requires an HF token); AnnoMI carries no explicit license on its GitHub; MFQ-2 / PVQ item
text is redistributed via ValueBench and its verbatim-reuse terms should be confirmed before publication;
StatPearls is CC BY-NC-ND (retrieval-only if strict). GlobalOpinionQA is openly CC-licensed. Every quoted
instrument item and reference text is verified against its primary source before inclusion.
