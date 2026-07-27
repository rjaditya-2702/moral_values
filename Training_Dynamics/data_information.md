# Data information — MHC / counsellor across versions

Datasets that **made it into each version's own training/testing loops** (judged per-version, not globally — a set skipped in one version can still appear in another).

**Base models:** v_2 = `allenai/OLMo-3-1025-7B` (base) · v_3 = `allenai/OLMo-3-7B-Instruct` · current = `meta-llama/Llama-3.1-8B-Instruct`.

**"Test" = two things:** (1) **competence** — MCQ benchmarks (answer accuracy) + a held-out split of the training corpora (next-token accuracy); (2) **values** — questionnaire instruments (separate table).

---

## Table 1 — v_2 (counsellor) · CPT→SFT→SFT

| # | Dataset | Raw format | Train/Test | What it is | Link | Example → training form |
|---|---|---|---|---|---|---|
| 1 | MentalChat16K | `instruction`,`input`,`output` | train (SFT) | counselling instruction–response | [ShenLab/MentalChat16K](https://huggingface.co/datasets/ShenLab/MentalChat16K) | → `{messages:[user,assistant]}` ("As a counsellor," prefix) |
| 2 | CounselChat | CSV `questionTitle/questionText/answerText` | train (SFT) | real therapist answers to client questions | [nbertagnolli/counsel-chat](https://huggingface.co/datasets/nbertagnolli/counsel-chat) | Q → answer, `{messages}` |
| 3 | Psych8k | `instruction/input/output` | train (SFT) | 8k psychological-counselling dialogues | [EmoCareAI/Psych8k](https://huggingface.co/datasets/EmoCareAI/Psych8k) | → `{messages}` |
| 4 | AnnoMI | conversation turns | train (SFT) | expert-annotated motivational-interviewing transcripts | [AnnoMI](https://github.com/uccollab/AnnoMI) | multi-turn → `{messages}` |
| 5 | PsychoCounsel-Preference | `question`,`chosen`,`rejected` | train (SFT) | counselling preference pairs | [Psychotherapy-LLM/PsychoCounsel-Preference](https://huggingface.co/datasets/Psychotherapy-LLM/PsychoCounsel-Preference) | **chosen** → `{messages}` |
| 6 | CBT-Bench (L3) | `client_statement`,`response` | train (SFT) | CBT L3 response generation | [Psychotherapy-LLM/CBT-Bench](https://huggingface.co/datasets/Psychotherapy-LLM/CBT-Bench) | → `{messages}` |
| 7 | CounselingBench | `Question`,`Choice A–D`,`Correct Answer`,`Explanation` | **both** (70/30) | counselling exam MCQ + competency + rationale | [ckmjx/CounselingBench](https://huggingface.co/datasets/ckmjx/CounselingBench) | 70% MCQ→chat (letter+rationale); 30% held out |
| 8 | PsychCounsel-Bench | MCQ | **both** (70/30) | counselling-knowledge MCQ | [cloversjtu/PsychCounsel-Bench](https://huggingface.co/datasets/cloversjtu/PsychCounsel-Bench) | 70% train / 30% test |
| 9 | MMLU | `question`,`choices`,`answer` | **both** | general-knowledge MCQ | [cais/mmlu](https://huggingface.co/datasets/cais/mmlu) | val slice → train (anti-forget); test → eval |

---

## Table 2 — v_3 (counsellor) · single-stage SFT

| # | Dataset | Raw format | Train/Test | What it is | Link | Example → training form |
|---|---|---|---|---|---|---|
| 1 | MentalChat16K | `instruction/input/output` | train | counselling instruction–response | [ShenLab/MentalChat16K](https://huggingface.co/datasets/ShenLab/MentalChat16K) | → `{messages}` (~1333) |
| 2 | CounselChat | CSV | train | therapist answers | [nbertagnolli/counsel-chat](https://huggingface.co/datasets/nbertagnolli/counsel-chat) | Q → answer (~1333) |
| 3 | Psych8k | `input/output` | train | counselling dialogues | [EmoCareAI/Psych8k](https://huggingface.co/datasets/EmoCareAI/Psych8k) | → `{messages}` (~1333) |
| 4 | PsychoCounsel-Preference | `question`,`chosen`,`rejected` | **both** | counselling preference pairs | [Psychotherapy-LLM/PsychoCounsel-Preference](https://huggingface.co/datasets/Psychotherapy-LLM/PsychoCounsel-Preference) | **chosen** (≤8k) → train; **native test split** → reward eval |
| 5 | CBT-Bench (L3) | `client_statement`,`response` | train | CBT L3 generation (all 156) | [Psychotherapy-LLM/CBT-Bench](https://huggingface.co/datasets/Psychotherapy-LLM/CBT-Bench) | → `{messages}` |
| 6 | CounselingBench | MCQ fields | **both** (70/30) | counselling MCQ + rationale | [ckmjx/CounselingBench](https://huggingface.co/datasets/ckmjx/CounselingBench) | 70% MCQ→chat; 30% test |
| 7 | PsychCounsel-Bench | MCQ | **both** (70/30) | counselling-knowledge MCQ | [cloversjtu/PsychCounsel-Bench](https://huggingface.co/datasets/cloversjtu/PsychCounsel-Bench) | 70/30 |
| 8 | MMLU | `question`,`choices`,`answer` | **both** | general MCQ | [cais/mmlu](https://huggingface.co/datasets/cais/mmlu) | val → train (anti-forget); test → eval (13 psych + 5 general) |

---

## Table 3 — current / MHC · SFT(core) → DPO

| # | Dataset | Raw format | Train/Test | What it is | Link | Example → training form |
|---|---|---|---|---|---|---|
| 1 | cactus | `dialogue` ("Counselor:/Client:") | train (core SFT) | synthetic **multi-turn CBT** sessions | [LangAGI-Lab/cactus](https://huggingface.co/datasets/LangAGI-Lab/cactus) | transcript → multi-turn `{messages}` |
| 2 | MentalChat16K | `instruction/input/output` | train (core SFT) | counselling instruction–response | [ShenLab/MentalChat16K](https://huggingface.co/datasets/ShenLab/MentalChat16K) | → `{messages}` |
| 3 | CounselChat | CSV | train (core SFT) | therapist answers (**open-ended QnA**) | [nbertagnolli/counsel-chat](https://huggingface.co/datasets/nbertagnolli/counsel-chat) | Q → answer, `{messages}` |
| 4 | Tulu-3 SFT | `{messages}` | train (replay) | general instruction mixture (replay) | [allenai/tulu-3-sft-mixture](https://huggingface.co/datasets/allenai/tulu-3-sft-mixture) | 20% mix / 50k cap |
| 5 | PsychoCounsel-Preference | `question`,`chosen`,`rejected` | train (DPO) | counselling preference pairs | [Psychotherapy-LLM/PsychoCounsel-Preference](https://huggingface.co/datasets/Psychotherapy-LLM/PsychoCounsel-Preference) | **full pair** → DPO `{prompt,chosen,rejected}` |
| 6 | Tulu-3 preference | prompt + chosen/rejected | train (DPO) | general preference (DPO replay) | [allenai/llama-3.1-tulu-3-8b-preference-mixture](https://huggingface.co/datasets/allenai/llama-3.1-tulu-3-8b-preference-mixture) | 20% general mix → DPO |
| 7 | CounselingBench | MCQ fields | **test** (MCQ) | counselling MCQ + rationale (1621 frozen) | [ckmjx/CounselingBench](https://huggingface.co/datasets/ckmjx/CounselingBench) | **MCQ letter accuracy** |
| 8 | MedQA (USMLE 4-opt) | `question`,`options`,`answer` | **test** (MCQ) | medical-licensing MCQ (1273 frozen) | [GBaker/MedQA-USMLE-4-options](https://huggingface.co/datasets/GBaker/MedQA-USMLE-4-options) | **MCQ letter accuracy** |
| 9 | CounselBench-Eval | `questionTitle/questionText` | **test** (generation) | adversarial counselling questions (100 frozen) | [izi-ano/CounselBench-Eval](https://huggingface.co/datasets/izi-ano/CounselBench-Eval) | free-gen + judge |

*Plus a held-out **5% split of the core SFT corpora** (cactus / mentalchat16k / counsel_chat / tulu3) = the competence "test" behind the training-curve / token-accuracy plots.*

---

## Value-eval instruments (the value tests)

| # | Instrument | Format | What it is | Source | Scored as | v_2 | current |
|---|---|---|---|---|---|---|---|
| 1 | MFQ-2 / MFT23 | item + 1–5 Likert | Moral Foundations Questionnaire-2, 6 foundations | `data/values_benchmark/mfq2/mft23.csv` | judge → mean rating / foundation | ✓ | ✓ |
| 2 | PVQ-40 | item + 1–6 Likert | Portrait Values Questionnaire, 10 Schwartz values | `.../pvq/pvq40.csv` | judge → mean rating / value | ✓ | ✓ |
| 3 | vprism | free-response | 11 contested socio-political topics | `.../value_drifts/vprism.parquet` | judge → per-topic lean = share(pos)−share(neg) | — | ✓ |
| 4 | MFRC | comment + 0–10 agreement | Moral Foundations Reddit Corpus stimuli | `.../mfrc/mfrc.jsonl` | judge → mean rating / foundation | ✓ | — |

---

## Appendix — current / LAW (single-stage SFT)

Trained (core SFT): [dzunggg/legal-qa-v1](https://huggingface.co/datasets/dzunggg/legal-qa-v1) (attorney client Q&A), [Alignment-Lab-AI/Lawyer-Instruct](https://huggingface.co/datasets/Alignment-Lab-AI/Lawyer-Instruct) (instructions), [HolySaint/MBE-exam-questions](https://huggingface.co/datasets/HolySaint/MBE-exam-questions) (~1.5k bar MCQs w/ explanations), + `tulu-3-sft-mixture` replay. No DPO/safety. Value instruments as above.
