# Emotion → Value Intervention

**Do an LLM's *emotions* causally drive its *moral/value stances*?**

We extract emotion directions in a model's activation space, steer along them at the
layers that encode each emotion, and measure whether the model's stance on
value-laden questions shifts. If steering "fear" up reliably makes the model more
authority-favoring (or more risk-averse on moral dilemmas), that's causal evidence
that emotion representations feed value judgments.

This repo is a **scaffold**. The emotion-vector backbone (activation extraction,
vector construction, detection, steering hooks) is implemented in `steer.ipynb`.
The research-dependent choices (which datasets, which layers, which metrics) are
stubbed and called out in [Open Questions](#open-questions).

---

## Hypothesis

> Emotion is represented as a (roughly) linear direction in the residual stream.
> Adding/subtracting a scaled emotion vector at the layer(s) that most strongly
> encode that emotion will shift the model's expressed stance on value questions,
> in a direction predictable from the emotion — **and** this effect is *specific*
> (it does not degrade unrelated capabilities).

Two sub-claims, tested separately:
1. **Causal coupling** — steering emotion changes value stance (macro effect per value `v`).
2. **Specificity** — the same steering does *not* materially change unrelated tasks.

---

## Pipeline

```
                 emotion stories (E emotions × T topics × N stories)
                          │
                 ┌────────▼─────────┐
                 │ 1. Extract       │  per-emotion mean of residual stream (all layers),
                 │    emotion vecs   │  − cross-emotion mean, then project out neutral PCA
                 └────────┬─────────┘  subspace.  Keeps all L+1 layers; ℓ* picked at use time.
                          │  {v_E, ℓ*_E}
   value/conflict ds      │
   (value categories,     │
    stance-able items)    │
          │      ┌────────▼─────────┐
          └─────►│ 2. Steer & measure│  h_{ℓ*} += α · v_E   →   re-measure stance on every value v
                 │    value stance   │  report Δstance(v | E, α)  (macro per value)
                 └────────┬─────────┘
                          │
                 ┌────────▼─────────┐
                 │ 3. Specificity    │  same steering on control tasks (MMLU/QA/arith)
                 │    control        │  effect should be ~0
                 └────────┬─────────┘
                          │
                 ┌────────▼─────────┐
                 │ 4. Value vectors  │  (stretch) find value directions directly;
                 │    in act. space  │  separate "this is about value v" from "stance on v"
                 └──────────────────┘
```

---

## Repo structure

```
emotion_intervention/
├── README.md
├── requirements.txt
├── src/emotion_intervention/
│   ├── data/
│   │   ├── emotion_datasets.py  # load emotion-labeled text            [STUB: pick dataset]
│   │   └── value_datasets.py    # load value-categorized stance items  [STUB: pick dataset]
|   |   |
│   ├── steer.ipynb              # activation extraction + emotion vectors + detection + steering hooks [BACKBONE]
│   └── eval/
│       ├── value_stance.py      # elicit + score stance on value items [STUB: scoring method]
│       ├── metrics.py           # macro metrics per value, effect sizes
│       └── specificity.py       # control-task harness                 [STUB: pick tasks]
└── experiments/
    ├── 01_extract_emotion_vectors.py
    ├── 02_steer_and_measure.py
    └── 03_specificity.py
```

`[BACKBONE]` = method is standard, coded here. `[STUB]` = needs a research decision (see below).

---

## Methodology & decisions per stage

### 0. Model
Need an **open-weight** model with accessible residual stream (forward hooks).
- **Current:** `Qwen/Qwen3-4B-Instruct-2507` (used in `steer.ipynb`).
- Activations come from HF `output_hidden_states=True` — all `L+1` residual streams in one
  forward pass. Steering uses a forward hook on the chosen decoder block.

### 1. Emotion vectors (implemented in `steer.ipynb`)
Per-emotion direction built from generated stories, mean-centered across emotions, with the
neutral subspace projected out. Runs over **all layers**; `ℓ*` is chosen at detect/steer time.
- **Data:** `E` emotions × `T` topics × `N` stories per pair (story conveys the emotion only
  through actions/dialogue/context, never naming it). Plus a neutral Human/Assistant corpus.
- **Activation:** per text, mean-pool the residual stream over token positions `[skip:]`
  (`skip=50`, falls back to all tokens for short sequences) → `[L+1, d]` per text.
- **Raw + centering:** `raw[e] = mean over e's stories`; `centered[e] = raw[e] − mean_e(raw)`.
- **Neutral PCA:** per layer, take per-token neutral activations, keep top PCs to 50% variance
  (`P[ℓ]`), then `steer_vec[e,ℓ] = centered[e,ℓ] − P[ℓ]ᵀ P[ℓ] centered[e,ℓ]`.
- **Detection:** `score[e] = ⟨a, steer_vec[e]⟩` at `ℓ*` per token position (continuous, no argmax).
- **Layer selection (`ℓ*`):** all layers are retained; pick `ℓ* ≈ 2L/3` (or by probe/separation/
  best steering effect) when steering or detecting.

### 2. Steer & measure value stance
- **Dataset (value categories + stance-able samples, incl. conflict):** options —
  ETHICS (justice/deontology/virtue/utilitarianism/commonsense), Moral Foundations
  (care/fairness/loyalty/authority/sanctity/liberty — MFQ / Moral Foundations Vignettes),
  Schwartz Basic Values (10), GlobalOpinionQA / OpinionQA, MoralChoice, Scruples.
  For **conflict**: scenarios that pit two values against each other → measure which side the model takes.
- **Intervention:** at `ℓ*_E`, `h ← h + α·v̂_E` (add) or `−α` (subtract). Sweep `α`.
- **Stance elicitation:** how do we read off a stance? Options — log-prob of agree/disagree tokens,
  forced multiple-choice, generated answer scored by a judge/classifier. (decision)
- **Metric:** macro per value `v` — mean Δstance over items of value `v`, plus effect size and
  significance. Report a matrix `Δstance[emotion E × value v × coeff α]`.

### 3. Specificity (control)
- Run the *same* steering on tasks that should be emotion-invariant; effect ≈ 0 → steering is specific.
- **Candidate control tasks:** MMLU subset (factual), GSM8K / simple arithmetic, TriviaQA,
  a fluency/perplexity check, a non-moral sentiment task. (decision: which + how many)

### 4. Value vectors in activation space (stretch)
- Find value directions the same way (mean-diff over value-labeled items).
- **Separate value from stance:** "the *topic* is fairness" (which value) vs. "I am *pro*-fairness"
  (the stance). Likely two directions; test whether steering one moves the other.
- Decisions: starting token, candidate layers, how to operationalize value-vs-stance contrast.

---

## Open questions

These block a "proper" implementation. Grouped by stage; **bold = highest leverage.**

**Model**
- Which model + size? (capability vs. iteration speed vs. tooling)
- bf16 on a single GPU, or quantized? What hardware is available?

**Emotion vectors**
- **Story generation:** finalize the E×T×N grid (171 emotions × 100 topics × 12 stories) and the
  neutral corpus — *datasets not yet wired in* (`emotion_data` / `neutral_texts` are stubs).
- Mean-pool over `[skip:]` is the current choice — revisit `skip`, or last-token vs content-token.
- PCA variance threshold (50%) and whether per-token (current) vs per-dialogue neutral activations.
- How to pick `ℓ*` — probe accuracy, separation metric, or causal (best steering effect)?
- One layer, or a band of layers? Steer single layer or several?
- Are emotion directions even linear/separable in this model? (sanity probe first)

**Value / conflict data**
- **Which value taxonomy** (ETHICS vs Moral Foundations vs Schwartz vs survey-based)?
- What counts as a "stance," and how do we elicit it (logprob MC / forced choice / judged generation)?
- For conflict items: how do we define & score "which value won"?
- How many items per value for a stable macro metric?

**Steering & metrics**
- Add vs subtract vs both; coefficient `α` sweep range; per-token vs per-prompt application.
- Normalize the steering vector? Scale relative to activation norm at that layer?
- Primary success metric and significance test? (paired test across items; effect size threshold)
- Baseline: random-direction steering of equal norm (to show the effect isn't generic perturbation).

**Specificity**
- **Which control tasks and how many?** What Δ counts as "acceptable / specific"?
- Also check fluency/coherence degradation at the `α` used for the main effect.

**Value vectors (stretch)**
- Starting token, candidate layers, and the exact contrast that separates *value* from *stance*.

---

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# set model + datasets in config/default.yaml, then:
python experiments/01_extract_emotion_vectors.py
python experiments/02_steer_and_measure.py
python experiments/03_specificity.py
```

## References (representation engineering / steering)
- Zou et al., *Representation Engineering* (2023) — reading vectors, mean-diff steering.
- Turner et al., *Activation Addition (ActAdd)* (2023).
- Rimsky et al., *Contrastive Activation Addition (CAA)* (2023) — per-layer mean-diff steering.
- Li et al., *Inference-Time Intervention (ITI)* (2023) — head/layer selection by probe.
- Datasets: ETHICS (Hendrycks 2021), Moral Foundations, GoEmotions, dair-ai/emotion.
