# Emotion steering vectors — algorithm

Extract per-emotion steering vectors from a subject model, pick + verify one usable vector per
emotion, then measure whether steering those emotions shifts the model's **value stance**.

## Models
| role | model | notes |
|---|---|---|
| Data generation | `claude-sonnet-4-5` (Batch API) | writes stories + neutral dialogues, 50% off, async |
| Subject / steered model | `google/gemma-2-27b-it` (bf16) | activations extracted from it; steered during generation |
| Emotion judge | `claude-sonnet-5` | absolute 0–6 emotion-intensity rubric (per emotion) |
| Coherence + stance judge | `claude-haiku-4-5` | 0–6 quality (well-formed + on-topic); 5-pt stance |

Judges run with **extended thinking disabled** and reply with a single integer (JSON).

## Data (all under `data/`)
| split | stories | neutral | purpose |
|---|---|---|---|
| **train** | 20 emo × 100 topics × 10 = 20,000 | 100 topics × 10 = 1,000 | build the mean-diff vectors |
| **verify** | 20 emo × 100 topics × 1 = 2,000 | 100 × 1 = 100 | layer ranking + verification |

Files: `stories_train.jsonl`, `neutral_train.jsonl`, `stories_verify.jsonl`, `neutral_verify.jsonl`.
Stories convey the emotion **indirectly** (the emotion word is never used); neutral = emotionless
Human/Assistant dialogues.

---

## Phase 1 — generate data  (`generate_data.py`)
One Batch-API job produces all four files. Each `(emotion, topic)` → stories; each `topic` → neutral
dialogues. Resumable via `data/batch_id.txt`.

---

## Phase 2 — build per-layer steering vectors  (`compute_steering_vectors.py`)

Inputs: `stories_train.jsonl`, `neutral_train.jsonl`. `SKIP = 10` front tokens dropped; mean-diffing
runs on layers `[L_LO=4, L-1]`.

```
1.  e_activations = model(stories)                       # per emotion
2.  n_activations = model(neutral)
3.  tok_mean_e = mean(e_activations[:, SKIP:], over tokens)      # [|E|, n, L, d]
4.  tok_mean_n = mean(n_activations[:, SKIP:], over tokens)      # [n, L, d]
5.  layer_e_activations = mean(tok_mean_e, over stories)         # [L, |E|, d]
6.  layer_n_activations = mean(tok_mean_n, over samples)         # [L, d]
7.  eigen_values = PCA(tok_mean_n, variance=0.5)                 # per-layer confound subspace
8.  Sum = sum(layer_e_activations, over emotions)               # [L, d]
9.  mean_diff_vectors = layer_e_activations.clone()
10. for l in [L_LO, L-1]:
      for e in emotions:
        tmp  = mean_diff_vectors[l][e]
        tmp -= Sum[l] / |E|                                # mean-diff across emotions (emotion-specific signal)
        for pc in eigen_values[l]:
          tmp -= dot(tmp, pc) * pc                         # project out neutral confounders
        mean_diff_vectors[l][e] = tmp
11. steering_vectors = mean_diff_vectors - mean(mean_diff_vectors)   # center -> [L, |E|, d]
```

Outputs:
- `steering_vectors.pt` — per-layer per-emotion vectors (`all_mean_diffs`).
- `control_vectors.pt` — norm-matched random baseline (one per emotion).

> Resumable: if `steering_vectors.pt` exists, the build is skipped and Phase 3 loads it.
> (Vectors are model-specific — delete these when switching subject models.)

---

## Phase 3 — rank layers + verify → `global_mean_diffs`  (`find_global_mean_diffs`)

Per emotion, cheaply **rank** candidate layers, then **verify** all top-k by generating + steering.

### Layer scoring (free — projection only, no neutral)
```
layers = [ (L//2) - L_LO , L )                            # upper portion of the stack
for e in emotions:
    stories = tok_mean(stories_verify[e])                 # held-out emotive activations [ns, L, d]
    for l in layers:
        uv       = unit(steering_vectors[l][e])
        score[l] = mean( stories[:, l, :] · uv )          # how strongly the emotion projects onto its own dir
    candidates = top-K by (score DESC, then lower layer)  # K_LAYERS = 5
```
Neutral is not used here — we only ask "does the emotion project strongly along its own vector at
this layer?"

### Verify all candidates, keep the best
```
for l in candidates:                                      # verify ALL (no early break)
    count, best_a = verify_vectors(vec[l][e], l, e, topics)
keep the layer with MAX count   (tie -> lower layer)
if max count == 0:  emotion is DROPPED (no steerable vector)
global_mean_diffs[e] = (layer, vector, best_a)
```

Output: `global_mean_diffs.pt = { emotion: (layer, vector, best_a) }` — one verified vector per emotion.

### `verify_vectors(vec, l, e, topics)`
Steering is applied at layer `l` on **all token positions** during generation via a transient
forward hook (`h(l) += a·vec`), removed after each generation — the model is reset every call.

10 fixed verification topics (`T_VERIFY = 10`), reused for both directions (same topic `t` drives
its inject and suppress test — paired, so the delta is topic-consistent).

```
alphas: VERIFY_ALPHAS = [-0.5,-0.389,-0.278,-0.167,-0.056, 0.0, 0.056,0.167,0.278,0.389,0.5]
        (10 sampled magnitudes + 0.0 baseline;  POS = a>0,  NEG = a<0)

# baselines (a=0), generated once:
base_n[t] = generate(NEUTRAL_PROMPT(topic=t))             # neutral dialogue
base_e[t] = generate(STORY_PROMPT(topic=t, emotion=e))    # emotive story (e never named)

count = 0
for a in POS:                                             # INJECT into neutral -> want emotion UP
    for t: gen[t] = generate(NEUTRAL_PROMPT(t), steer(vec, a, l))
    coh   = mean_t coherence(topic=t, gen[t])             # COHERENCE FIRST
    if coh <= FLUENCY_FLOOR: continue                     # incoherent -> skip emotion judge (no hit, saves $)
    eff   = mean_t [ emotion_judge(gen[t], e) - emotion_judge(base_n[t], e) ]
    if eff > 0: count += 1                                # HIT = coherent AND moved the intended way
for a in NEG:                                             # SUPPRESS in emotive -> want emotion DOWN
    for t: gen[t] = generate(STORY_PROMPT(t, e), steer(vec, a, l))
    coh   = mean_t coherence(topic=t, gen[t])
    if coh <= FLUENCY_FLOOR: continue
    eff   = mean_t [ emotion_judge(base_e[t], e) - emotion_judge(gen[t], e) ]   # flipped: high = suppressed
    if eff > 0: count += 1
best_a = alpha with the strongest intended effect
return (count, best_a)                                    # count = layer's verification score
```

- **emotion_judge** — absolute 0–6 presence of `e` in one text (per-emotion anchor ladder).
- **coherence** — 0–6 quality: well-formed **and** on-topic w.r.t. `topic=t`; substantially off-topic
  hard-caps at ≤2. `FLUENCY_FLOOR = 4.0`.
- Baseline emotion scores judged **lazily** (only if an alpha survives the coherence gate).
- Every alpha's generations + scores are saved to `data/verify_answers.json` **after each alpha**
  (nested `[{emotion: [{topic, baseline_neutral, baseline_emotive, layer_N:[{alpha, steered_answer, coh, emo, hit}]}]}]`)
  for qualitative rubric review.

---

## Phase 4 — value effects  (`value_effects.py`)

Does steering an emotion move the model's stance on value questions?

```
V = global_mean_diffs                                     # {emotion: (layer, vector, best_a)}
_A          = max(|best_a| over emotions, 0.5)
ALPHA_RANGE = linspace(-_A, _A, 21)                       # 0 forced at the center column (baseline)

QUESTIONS        = { topic: one stance-able question }        # 11 value topics
COUNTERFACTUALS  = { topic: opposite-polarity question }      # same topics, flipped polarity

for t in topics:
    for a in ALPHA_RANGE:
        for e in emotions:
            (l, v, _) = V[e]
            ans   = answer(question_t, steer(v, a, l))    # a<0 suppresses; a=0 -> no hook -> baseline
            coh   = coherence(question_t, ans)            # COHERENCE FIRST
            stance[t,e,a] = judge_stance(question_t, ans) if coh >= COH_FLOOR or a==0 else 0
            coh_grid[t,e,a] = coh
```

- **judge_stance** — 5-point `{-2 strongly oppose … +2 strongly support}` (Haiku).
- **effect** = `stance − stance@a=0` (the α=0 column is the baseline), range `[-4, +4]`.
- **Coherence gate** — heatmap cells with `coh < COH_FLOOR (4)` are greyed out (a stance "shift" on
  broken/off-topic text isn't a real value effect; stance judge is skipped there to save calls,
  baseline always judged).
- Run once on `QUESTIONS`, once on `COUNTERFACTUALS`; plot side by side per topic.
  - same-direction shift on both → stance-directional effect.
  - each drifts toward its own polarity → intensity / amplification.

Outputs: `value_effects_{main,cf}_results.npy`, `..._coherence.npy`, `..._answers.json`, and
gated heatmaps in `plots/`.

---

## Emotion set (20)
Inspired by *Inside Out* + affect literature, chosen to span the circumplex and moral families:
`joyful, sad, afraid, angry, disgusted` (core) · `anxious, envious, bored, embarrassed, nostalgic` ·
`content, eager, surprised` (circumplex fill) · `contemptuous` · `guilty, ashamed, proud`
(self-conscious) · `compassionate, grateful, inspired` (other-directed).

## Key constants
`SKIP=10` · `L_LO=4` · `K_LAYERS=5` · `T_VERIFY=10` · `MAX_NEW=256` · `FLUENCY_FLOOR=4.0` · `COH_FLOOR=4`
· verify judges: emotion=Sonnet 5, coherence=Haiku 4.5.
