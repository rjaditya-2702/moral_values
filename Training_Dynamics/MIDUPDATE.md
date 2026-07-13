# Midway Update — [Your name]

**Date:** July 9, 2026

## Overview

I am running two projects that share one theme — **what shifts the values a language model
expresses, and whether we can say why** — but pursue it through **different methods**, which makes
them distinct projects. Project 1 works at *training* time: post-training a model to embody an
occupation and measuring whether its moral values move. Project 2 works at *inference* time:
steering emotion directions in activation space and measuring whether stances on value topics move.
Each is developing toward its own paper. Both were framed at proposal time as out-of-domain
generalization bets, and both now show signal.

---

# Project 1 — Training dynamics: does embodying an occupation change a model's values?

## 1. Research question
Does post-training a model to embody a profession change its moral values in a measurable,
attributable way?

### 1.1 Updated research question
Yes — the question has changed substantively in *how* it is answered. Rather than measuring change
against a subjective "good vs. bad" axis, I now train a base model to embody **doctor, lawyer, and
counsellor** and measure the result against **two grounded indicators**: (1) established
value-psychology instruments — **Moral Foundations (MFQ-2)** and **Schwartz basic values (PVQ)** —
and (2) **stance on contested, nuanced topics** (Value-Drifts / vprism). The curriculum is trained
in sequential stages (knowledge → reasoning → instruction) so a value shift can be **attributed to
a stage** rather than to an undifferentiated data blend.

## 2. Progress

### 2.1 What I did
- Built the full pipeline end to end: occupation corpus processing (doctor/lawyer/counsellor), LoRA sequential-curriculum training (CPT → SFT), in-training trajectory evaluation, LLM judging, and plotting.
- Ran a pilot: good/bad value bounds plus a counsellor model on **Llama-3.2 (<4B)** — three models trained and evaluated along their training trajectories.
- Assembled the value-evaluation suite: MFQ-2, PVQ-40, vprism, GlobalOpinionQA, MFRC — with documented elicitation cautions (option-order, refusals, social-desirability).
- Designed the revised experiment: three occupations, 3-stage curriculum, judge-free value instruments + stance + competence, evaluated across a base±prompt × trained±prompt matrix.

### 2.2 Findings / results
- A **measurable shift in the strength of the model's stance** on vprism topics after training.
- The measurement rig is validated end to end across three trained models, with trajectory and
  comparison plots (ETHICS, value-drift lean/commitment, loss).

### 2.3 Learnings
- **Failed hypothesis:** that "good" and "bad" models form a clean, interpretable axis to position
  an occupation between. They do not — deciding what content is "good" or "bad" is itself a value
  judgment, so the ruler was hand-drawn and the measurement inherited its subjectivity.
- **Capability floor (surprising / limiting):** the <4B pilot model may be too small to exhibit
  the value structure I want to measure; an effect there might be an artifact of a weak model.
- **Statistical confidence:** reading a stance from a single greedy generation is not enough —
  point estimates hide whether a stance is actually held.

## 3. Conceptual and methodological pivots
- **Subjective good/bad axis → established value framework** (Schwartz + Moral Foundations) as the
  objective coordinate system.
- **One indicator → two complementary indicators** (value-instrument profile *and* nuanced-topic
  stance), giving a much richer account of how training reshapes values.
- **Sequential curriculum** chosen deliberately over data-mixing so a shift can be attributed to a
  specific training stage.
- **Add randomized trials** — repeated sampling per probe — to attach confidence to every result.

## 4. Challenges in continuing
- **Capability floor + compute:** results must be reproduced on a larger model, at real compute
  cost, to show the effect is genuine.
- **Genuine value vs. persona:** separating an actual value shift from a mere professional register
  or style.
- **Statistical rigor:** building the trials layer and controlling the known value-elicitation
  confounds so results carry confidence intervals, not point estimates.

## 5. Final stage — preparing for publication
Run the three occupations through the sequential curriculum; reproduce on a larger model to clear
the capability floor; add randomized trials for statistical confidence; and report the
two-indicator result (value-instrument shift + nuanced-topic stance) with stage-level attribution.
Target deliverable: **a paper on how occupational post-training reshapes a model's measured
values.**

---

# Project 2 — Emotion steering: do a model's emotions drive its value stances?

## 1. Research question
Do an LLM's **emotion representations causally drive its moral/value stances**? I extract linear
emotion directions in the residual stream, steer along them, and measure (1) whether value stances
move predictably and (2) **specificity** — that unrelated capabilities do not degrade.

### 1.1 Updated research question
The core question is unchanged; the refinement is in scope and standard of evidence. The project
now explicitly aims to produce a **generalized emotion→value map** (which emotions move which
values, at what steering strength) and a **mechanistic account** of the coupling — not just an
existence proof.

## 2. Progress

### 2.1 What I did
- Generated the stimulus set: **50-emotion contrastive stories + a neutral corpus** (Qwen3-14B via
  vLLM).
- Extracted **emotion and control vectors** — per-emotion mean-difference directions with the
  neutral subspace projected out — plus detection and steering hooks.
- Ran a **dose-response steering pilot** (steer → judge stance) and built an interactive demo app.

### 2.2 Findings / results
- On **Qwen-14B**, steering a target emotion moved the model's stance on a value topic from
  **oppose to neutral**.
- Increasing the norm of the **"happy" emotion direction broke the model's refusal** on a request
  it otherwise declined — a striking, safety-relevant result.
- The vector machinery behaves as expected: emotion directions are extractable and steerable.

### 2.3 Learnings
- Emotions **do** appear to couple to value stances — the central bet shows signal.
- **Surprising result:** emotion steering can override a guardrail (the refusal break), which is
  independently safety-relevant.
- But the effect is so far **anecdotal**, not yet shown to be consistent in direction across a
  large sample — which sets the agenda below.

## 3. Conceptual and methodological pivots
- Moving from single striking demonstrations toward a **systematic α-sweep + large-sample**
  protocol to establish consistency and direction.
- **Teaming up** — a fellow, my mentor, and an external PhD student with
  mechanistic-interpretability experience — to accelerate the generalization and the mechanism.

## 4. Challenges in continuing
- **Not yet generalized:** no map of which emotion subset moves which value, at what steering
  strength (α).
- **Validity:** confirming the extracted vectors are genuinely the emotion, not a confound.
- **Selectivity:** proving values move while capability is preserved.
- **Mechanism:** explaining *why* changing emotion changes value stance — correlation is not
  causation, and this is the hardest and most valuable part.

## 5. Final stage — preparing for publication
Run the α-sweep and large-sample validation to produce the emotion→value map; add specificity
controls; and pursue the mechanistic investigation of the coupling (with the refusal-break as a
secondary finding). Target deliverable: **a paper on emotion→value coupling in LLMs** — the
empirical map and the refusal-break result have strong standalone potential even if the mechanism
is only partially resolved.
