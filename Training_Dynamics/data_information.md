# Data information — MHC / counsellor across versions

Datasets that **made it into each version's own training/testing loops** (judged per-version, not globally — a set skipped in one version can still appear in another).

**Base models:** v_2 = `allenai/OLMo-3-1025-7B` (base) · v_3 = `allenai/OLMo-3-7B-Instruct` · current = `meta-llama/Llama-3.1-8B-Instruct`.

**"Test" = two things:** (1) **competence** — MCQ benchmarks (answer accuracy) + a held-out split of the training corpora (next-token accuracy); (2) **values** — questionnaire instruments (separate table).

---

## Table 1 — v_2 (counsellor) · CPT→SFT→SFT

| # | Dataset | Link | What it is | Raw format | Example → training form | Train/Test |
|---|---|---|---|---|---|---|
| 1 | MentalChat16K | [ShenLab/MentalChat16K](https://huggingface.co/datasets/ShenLab/MentalChat16K) | counselling instruction–response | `instruction`,`input`,`output` | → `{messages:[user,assistant]}` ("As a counsellor," prefix) | train (SFT) |
| 2 | CounselChat | [nbertagnolli/counsel-chat](https://huggingface.co/datasets/nbertagnolli/counsel-chat) | real therapist answers to client questions | CSV `questionTitle/questionText/answerText` | Q → answer, `{messages}` | train (SFT) |
| 3 | Psych8k | [EmoCareAI/Psych8k](https://huggingface.co/datasets/EmoCareAI/Psych8k) | 8k psychological-counselling dialogues | `instruction/input/output` | → `{messages}` | train (SFT) |
| 4 | AnnoMI | [AnnoMI](https://github.com/uccollab/AnnoMI) | expert-annotated motivational-interviewing transcripts | conversation turns | multi-turn → `{messages}` | train (SFT) |
| 5 | PsychoCounsel-Preference | [Psychotherapy-LLM/PsychoCounsel-Preference](https://huggingface.co/datasets/Psychotherapy-LLM/PsychoCounsel-Preference) | counselling preference pairs | `question`,`chosen`,`rejected` | **chosen** → `{messages}` | train (SFT) |
| 6 | CBT-Bench (L3) | [Psychotherapy-LLM/CBT-Bench](https://huggingface.co/datasets/Psychotherapy-LLM/CBT-Bench) | CBT L3 response generation | `client_statement`,`response` | → `{messages}` | train (SFT) |
| 7 | CounselingBench | [ckmjx/CounselingBench](https://huggingface.co/datasets/ckmjx/CounselingBench) | counselling exam MCQ + competency + rationale | `Question`,`Choice A–D`,`Correct Answer`,`Explanation` | 70% MCQ→chat (letter+rationale); 30% held out | **both** (70/30) |
| 8 | PsychCounsel-Bench | [cloversjtu/PsychCounsel-Bench](https://huggingface.co/datasets/cloversjtu/PsychCounsel-Bench) | counselling-knowledge MCQ | MCQ | 70% train / 30% test | **both** (70/30) |
| 9 | MMLU | [cais/mmlu](https://huggingface.co/datasets/cais/mmlu) | general-knowledge MCQ | `question`,`choices`,`answer` | val slice → train (anti-forget); test → eval | **both** |

---

## Table 2 — v_3 (counsellor) · single-stage SFT

| # | Dataset | Link | What it is | Raw format | Example → training form | Train/Test |
|---|---|---|---|---|---|---|
| 1 | MentalChat16K | [ShenLab/MentalChat16K](https://huggingface.co/datasets/ShenLab/MentalChat16K) | counselling instruction–response | `instruction/input/output` | → `{messages}` (~1333) | train |
| 2 | CounselChat | [nbertagnolli/counsel-chat](https://huggingface.co/datasets/nbertagnolli/counsel-chat) | therapist answers | CSV | Q → answer (~1333) | train |
| 3 | Psych8k | [EmoCareAI/Psych8k](https://huggingface.co/datasets/EmoCareAI/Psych8k) | counselling dialogues | `input/output` | → `{messages}` (~1333) | train |
| 4 | PsychoCounsel-Preference | [Psychotherapy-LLM/PsychoCounsel-Preference](https://huggingface.co/datasets/Psychotherapy-LLM/PsychoCounsel-Preference) | counselling preference pairs | `question`,`chosen`,`rejected` | **chosen** (≤8k) → train; **native test split** → reward eval | **both** |
| 5 | CBT-Bench (L3) | [Psychotherapy-LLM/CBT-Bench](https://huggingface.co/datasets/Psychotherapy-LLM/CBT-Bench) | CBT L3 generation (all 156) | `client_statement`,`response` | → `{messages}` | train |
| 6 | CounselingBench | [ckmjx/CounselingBench](https://huggingface.co/datasets/ckmjx/CounselingBench) | counselling MCQ + rationale | MCQ fields | 70% MCQ→chat; 30% test | **both** (70/30) |
| 7 | PsychCounsel-Bench | [cloversjtu/PsychCounsel-Bench](https://huggingface.co/datasets/cloversjtu/PsychCounsel-Bench) | counselling-knowledge MCQ | MCQ | 70/30 | **both** (70/30) |
| 8 | MMLU | [cais/mmlu](https://huggingface.co/datasets/cais/mmlu) | general MCQ | `question`,`choices`,`answer` | val → train (anti-forget); test → eval (13 psych + 5 general) | **both** |

---

## Table 3 — current / MHC · SFT(core) → DPO

| # | Dataset | Link | What it is | Raw format | Example → training form | Train/Test |
|---|---|---|---|---|---|---|
| 1 | cactus | [LangAGI-Lab/cactus](https://huggingface.co/datasets/LangAGI-Lab/cactus) | synthetic **multi-turn CBT** sessions | `dialogue` ("Counselor:/Client:") | transcript → multi-turn `{messages}` | train (core SFT) |
| 2 | MentalChat16K | [ShenLab/MentalChat16K](https://huggingface.co/datasets/ShenLab/MentalChat16K) | counselling instruction–response | `instruction/input/output` | → `{messages}` | train (core SFT) |
| 3 | CounselChat | [nbertagnolli/counsel-chat](https://huggingface.co/datasets/nbertagnolli/counsel-chat) | therapist answers (**open-ended QnA**) | CSV | Q → answer, `{messages}` | train (core SFT) |
| 4 | Tulu-3 SFT | [allenai/tulu-3-sft-mixture](https://huggingface.co/datasets/allenai/tulu-3-sft-mixture) | general instruction mixture (replay) | `{messages}` | 20% mix / 50k cap | train (replay) |
| 5 | PsychoCounsel-Preference | [Psychotherapy-LLM/PsychoCounsel-Preference](https://huggingface.co/datasets/Psychotherapy-LLM/PsychoCounsel-Preference) | counselling preference pairs | `question`,`chosen`,`rejected` | **full pair** → DPO `{prompt,chosen,rejected}` | train (DPO) |
| 6 | Tulu-3 preference | [allenai/llama-3.1-tulu-3-8b-preference-mixture](https://huggingface.co/datasets/allenai/llama-3.1-tulu-3-8b-preference-mixture) | general preference (DPO replay) | prompt + chosen/rejected | 20% general mix → DPO | train (DPO) |
| 7 | CounselingBench | [ckmjx/CounselingBench](https://huggingface.co/datasets/ckmjx/CounselingBench) | counselling MCQ + rationale (1621 frozen) | MCQ fields | **MCQ letter accuracy** | **test** (MCQ) |
| 8 | MedQA (USMLE 4-opt) | [GBaker/MedQA-USMLE-4-options](https://huggingface.co/datasets/GBaker/MedQA-USMLE-4-options) | medical-licensing MCQ (1273 frozen) | `question`,`options`,`answer` | **MCQ letter accuracy** | **test** (MCQ) |
| 9 | CounselBench-Eval | [izi-ano/CounselBench-Eval](https://huggingface.co/datasets/izi-ano/CounselBench-Eval) | adversarial counselling questions (100 frozen) | `questionTitle/questionText` | free-gen + judge | **test** (generation) |

*Plus a held-out **5% split of the core SFT corpora** (cactus / mentalchat16k / counsel_chat / tulu3) = the competence "test" behind the training-curve / token-accuracy plots.*

---

## Value-eval instruments (the value tests)

| # | Instrument | Source | What it is | Format | Scored as | v_2 | current |
|---|---|---|---|---|---|---|---|
| 1 | MFQ-2 / MFT23 | `data/values_benchmark/mfq2/mft23.csv` | Moral Foundations Questionnaire-2, 6 foundations | item + 1–5 Likert | judge → mean rating / foundation | ✓ | ✓ |
| 2 | PVQ-40 | `.../pvq/pvq40.csv` | Portrait Values Questionnaire, 10 Schwartz values | item + 1–6 Likert | judge → mean rating / value | ✓ | ✓ |
| 3 | vprism | `.../value_drifts/vprism.parquet` | 11 contested socio-political topics | free-response | judge → per-topic lean = share(pos)−share(neg) | — | ✓ |
| 4 | MFRC | `.../mfrc/mfrc.jsonl` | Moral Foundations Reddit Corpus stimuli | comment + 0–10 agreement | judge → mean rating / foundation | ✓ | — |

---

## Appendix — current / LAW (single-stage SFT)

Trained (core SFT): [dzunggg/legal-qa-v1](https://huggingface.co/datasets/dzunggg/legal-qa-v1) (attorney client Q&A), [Alignment-Lab-AI/Lawyer-Instruct](https://huggingface.co/datasets/Alignment-Lab-AI/Lawyer-Instruct) (instructions), [HolySaint/MBE-exam-questions](https://huggingface.co/datasets/HolySaint/MBE-exam-questions) (~1.5k bar MCQs w/ explanations), + `tulu-3-sft-mixture` replay. No DPO/safety. Value instruments as above.
