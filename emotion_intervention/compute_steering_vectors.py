#!/usr/bin/env python
"""Phase 2 — build per-layer emotion steering vectors from stories + neutral dialogues.
Run:  python compute_steering_vectors.py   (needs stories.jsonl / neutral.jsonl from generate_data.py)
Outputs:
  steering_vectors.pt   = all_mean_diffs  (per-layer vectors, [|E|, L, d])
  control_vectors.pt    = norm-matched random baseline
  global_mean_diffs.pt  = {emotion: (layer, vector[d], best_a)}  -- one verified vector per emotion

Steps 1-12 build per-layer vectors. Stage 1 ranks each layer by the mean projection of held-out
emotive stories onto the unit emotion vector (no neutral), then verifies the top-k candidates over
10 fixed topics: +alpha injects emotion into freshly generated NEUTRAL-TONED STORIES (same story
scaffold as the emotive prompt, minus the emotion instruction -- dialogues give emotion little room to
show up, so both directions now operate on stories), -alpha suppresses it in generated EMOTIVE
stories. Effect = judged emotion minus the a=0 baseline.

Generation and judging are split into two passes: gen_rows/gen_baseline_rows produce every steered +
baseline answer into a flat row table (data/verify_table.json) with no judge calls, then judge_table
scores the whole table in one batched pass, then score_layer turns the scored table back into a
per-(emotion, layer) hit count. Keeps the GPU-bound generation loop and the judge calls independent.
"""
import json, os, time
os.environ["HF_HOME"] = "/workspace/.venv/hf_cache"          # network volume, not pod disk (avoids quota)
os.environ["HF_HUB_CACHE"] = "/workspace/.venv/hf_cache/hub"
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
import torch, numpy as np
from tqdm import tqdm
from contextlib import contextmanager, nullcontext
from concurrent.futures import ThreadPoolExecutor
from transformers import AutoModelForCausalLM, AutoTokenizer
from openai import OpenAI
from defs import EMO_RUBRIC, EMO_ANCHORS, COH_RUBRIC, STORY_PROMPT, NEUTRAL_STORY_PROMPT, TOPICS, EMOTIONS

MODEL = "google/gemma-2-27b-it"
DATA  = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"); os.makedirs(DATA, exist_ok=True)
SKIP  = 10    # front token positions dropped before averaging (algorithm steps 3-4)
L_LO  = 4     # first processed layer (step 11 loops layers [4, L-1])
K_LAYERS      = 10                          # stage-1: top-k candidate layers per emotion
ALPHA_HI, ALPHA_N = 10.0, 5        # binary-log magnitudes on the unit vector: 10, 5, 2.5, 1.25, 0.625 (halved ALPHA_N times)
VERIFY_ALPHAS = sorted({0.0} | {ALPHA_HI / 2 ** i for i in range(ALPHA_N)} | {-ALPHA_HI / 2 ** i for i in range(ALPHA_N)})
FLUENCY_FLOOR = 4.0                        # mean coherence (0-6) must exceed this to count as fluent (tune)
T_VERIFY      = 10                         # verification topics, chosen once and fixed
MAX_NEW       = 256                        # generation length for verification stories / dialogues

model = AutoModelForCausalLM.from_pretrained(MODEL, device_map="auto", torch_dtype=torch.bfloat16, trust_remote_code=True).eval()
tokenizer = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
tokenizer.padding_side = "right"
if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token
L = len(model.model.layers); l_star = 2 * L // 3
print("layers", L, "l*", l_star, "dtype", next(model.parameters()).dtype)

def load_stories(p="stories.jsonl"):
    d = {}
    for l in open(p):
        r = json.loads(l); d.setdefault(r["emotion"], []).extend(r["stories"])
    return d
def load_neutral(p="neutral.jsonl"):
    o = []
    for l in open(p): o.extend(json.loads(l)["dialogues"])
    return o
def pick_topics(n=T_VERIFY, seed=0):
    # n fixed verification topics, sampled once from defs.TOPICS
    idx = torch.randperm(len(TOPICS), generator=torch.Generator().manual_seed(seed))[:n].tolist()
    return [TOPICS[i] for i in idx]
def strip_markers(txt):
    # n=1 generations still emit the format marker; keep the first clean example
    for m in ("<NEW STORY>", "<NEW DIALOGUE>"):
        parts = [p.strip() for p in txt.split(m) if p.strip()]
        if parts: txt = parts[0]
    return txt.strip()

@torch.no_grad()
def _hidden(texts, skip):
    enc = tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=1024).to(model.device)
    hs = torch.stack(model(**enc, output_hidden_states=True).hidden_states, 1)   # embeddings + L layer outputs
    hs = hs[:, :-1]                                                              # drop final-layer output -> [B, L, S, d]
    m = enc.attention_mask.clone(); m[:, :skip] = 0
    empty = m.sum(1) == 0; m[empty] = enc.attention_mask[empty]
    return hs, m

@torch.no_grad()
def pooled(texts, skip=SKIP):
    # model(texts) then token-average over positions [skip:] -> [B, L, d]   (steps 1-4)
    hs, m = _hidden(texts, skip)
    w = m[:, None, :, None].to(hs.dtype)
    return ((hs * w).sum(2) / w.sum(2)).float().cpu()

def tok_mean(texts, skip=SKIP, bs=5):
    # token-mean pool over the whole set, batched -> [N, L, d]   (steps 3-4)
    return torch.cat([pooled(texts[i:i+bs], skip) for i in range(0, len(texts), bs)], 0)

def pca_50(samples, var=0.5):
    # step 8: per layer, principal components explaining `var` of the variance -> {l: [k, d]}
    eigen_values = {}
    for l in range(samples.shape[1]):
        A = samples[:, l, :] - samples[:, l, :].mean(0)
        _, S, Vh = torch.linalg.svd(A, full_matrices=False)
        k = int(((S**2 / (S**2).sum()).cumsum(0) < var).sum()) + 1
        eigen_values[l] = Vh[:k]
    return eigen_values

def save_layer_vectors(emotions, vectors, path):
    # [L, |E|, d] -> per-emotion [L, d]  (app / eval index steering_vectors[emotion][layer])
    torch.save({"emotions": emotions, "vectors": vectors.transpose(0, 1).contiguous()}, path)

def save_vectors(sv, path):
    torch.save({"emotions": list(sv), "vectors": torch.stack([sv[e] for e in sv])}, path)

def control_vectors(sv, seed=0):
    g = torch.Generator().manual_seed(seed); out = {}
    for e, v in sv.items():
        r = torch.randn(v.shape, generator=g); out[e] = r * (v.norm(dim=-1, keepdim=True) / r.norm(dim=-1, keepdim=True))
    return out

# ---- steering + generation (for stage-1 verification) ----
@contextmanager
def steer(vec, alpha, layer):
    # alpha scales the UNIT vector (magnitude is alpha, not alpha*||vec||); only applied to newly generated
    # (assistant) tokens. A forward call over >1 positions is the prompt prefill (user turn + chat-template
    # boilerplate) processed in one shot -- masked out. Each generated token is then its own call of exactly
    # 1 position, so every call after the prefill is a real assistant token and gets steered.
    if vec is None or alpha == 0.0: yield; return
    vec = vec.to(model.device); vec = vec / vec.norm(); blk = model.model.layers[layer - 1]
    def hook(_m, _i, out):
        h = out[0] if isinstance(out, tuple) else out
        if h.shape[1] > 1: return out                      # prompt prefill (multi-token) -> don't steer
        h = h + (alpha * vec).to(h.dtype)
        return (h, *out[1:]) if isinstance(out, tuple) else h
    hd = blk.register_forward_hook(hook)
    try: yield
    finally: hd.remove()

@torch.no_grad()
def generate(prompt, ctx=None, n=200):
    txt = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                        add_generation_prompt=True, enable_thinking=False)
    ids = tokenizer(txt, return_tensors="pt").to(model.device); cut = ids.input_ids.shape[1]
    with (ctx or nullcontext()):
        out = model.generate(**ids, max_new_tokens=n, do_sample=False, pad_token_id=tokenizer.eos_token_id)
    return tokenizer.decode(out[0, cut:], skip_special_tokens=True).strip()

# [2] scoring method: send a rubric to the judge API, return the int it replies (0-6 JSON).
_jc = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=os.environ["OPENROUTER_API_KEY"])
EMO_JUDGE, COH_JUDGE = "openai/gpt-4.1-mini", "openai/gpt-4.1-mini"   # emotion strength / coherence
def score(prompt, model, tries=4):
    for k in range(tries):
        try:
            m = _jc.chat.completions.create(model=model, max_tokens=24,
                    messages=[{"role": "user", "content": prompt}])
            txt = m.choices[0].message.content or ""
            return next((int(c) for c in txt if c.isdigit()), 0)
        except Exception:
            if k == tries - 1: raise
            time.sleep(2 ** k)

def emotion_judge(text, emotion):   # absolute 0-6 presence of `emotion` in a single text (effect = delta vs a=0)
    return score(EMO_RUBRIC.format(emotion=emotion, anchors=EMO_ANCHORS[emotion], text=text), EMO_JUDGE)

def coherence(prompt, text):   # 0-6: well-formed AND on-topic w.r.t. the prompt (off-topic hard-caps at 2)
    return score(COH_RUBRIC.format(topic=prompt, text=text), COH_JUDGE)

# ---- generation only: every (direction, alpha, topic) answer for one (emotion, candidate layer) pair ----
def gen_rows(vec, l, e, neutral_prompts, emotive_prompts, base_n, base_e):
    rows = []
    for a in [a for a in VERIFY_ALPHAS if a > 0]:                                 # INJECT on neutral prompts
        for t, p in neutral_prompts.items():
            ans = strip_markers(generate(p, steer(vec, a, l), n=MAX_NEW))
            rows.append({"emotion": e, "layer": l, "direction": "inject", "alpha": a, "topic": t,
                         "answer": ans, "baseline_answer": base_n[t], "is_baseline": False,
                         "coherence": None, "emotion_score": None})
    for a in [a for a in VERIFY_ALPHAS if a < 0]:                                 # SUPPRESS on emotive prompts
        for t, p in emotive_prompts.items():
            ans = strip_markers(generate(p, steer(vec, a, l), n=MAX_NEW))
            rows.append({"emotion": e, "layer": l, "direction": "suppress", "alpha": a, "topic": t,
                         "answer": ans, "baseline_answer": base_e[t], "is_baseline": False,
                         "coherence": None, "emotion_score": None})
    return rows

def gen_baseline_rows(e, base_n, base_e):
    # one row per (topic, direction) for this emotion -- generated once, shared by every candidate layer/alpha
    rows = [{"emotion": e, "layer": None, "direction": "inject", "alpha": 0.0, "topic": t,
             "answer": base_n[t], "baseline_answer": base_n[t], "is_baseline": True,
             "coherence": None, "emotion_score": None} for t in base_n]
    rows += [{"emotion": e, "layer": None, "direction": "suppress", "alpha": 0.0, "topic": t,
              "answer": base_e[t], "baseline_answer": base_e[t], "is_baseline": True,
              "coherence": None, "emotion_score": None} for t in base_e]
    return rows

# ---- judging only, batched over the whole table: coherence first (gates emotion_score), then emotion_score ----
def judge_table(rows, workers=8):
    steered = [r for r in rows if not r["is_baseline"]]
    with ThreadPoolExecutor(workers) as ex:
        cohs = list(ex.map(lambda r: coherence(r["topic"], r["answer"]), steered))
    for r, c in zip(steered, cohs): r["coherence"] = c

    groups = {}                                                    # same alpha-level all-or-nothing gate as before
    for r in steered: groups.setdefault((r["emotion"], r["layer"], r["direction"], r["alpha"]), []).append(r)
    need_score = [r for r in rows if r["is_baseline"]]
    for g in groups.values():
        if float(np.mean([r["coherence"] for r in g])) > FLUENCY_FLOOR: need_score += g
    with ThreadPoolExecutor(workers) as ex:
        scores = list(ex.map(lambda r: emotion_judge(r["answer"], r["emotion"]), need_score))
    for r, s in zip(need_score, scores): r["emotion_score"] = s

def score_layer(rows, e, l):
    # per alpha: effect = emotion_score moved the intended way vs this emotion's own baseline. HIT = effect > 0.
    # layer score = hit count (how many alphas in the log-scale sweep stayed coherent AND moved the right way);
    # best_a = alpha with the strongest effect. (Monotonicity vs alpha isn't checked here -- VERIFY_ALPHAS is a
    # log scale, so "does effect size scale with alpha" isn't the right question at this stage; that check
    # belongs with value_effects.py's linear alpha sweep instead.)
    baselines = {(r["topic"], r["direction"]): r["emotion_score"] for r in rows if r["is_baseline"] and r["emotion"] == e}
    per_alpha = {}
    for r in rows:
        if r["is_baseline"] or r["emotion"] != e or r["layer"] != l or r["emotion_score"] is None: continue
        base = baselines[(r["topic"], r["direction"])]
        eff = (r["emotion_score"] - base) if r["direction"] == "inject" else (base - r["emotion_score"])
        per_alpha.setdefault(r["alpha"], []).append(eff)
    means = {a: float(np.mean(v)) for a, v in per_alpha.items()}
    best_a = max(means, key=means.get) if means else None
    return sum(1 for v in means.values() if v > 0), best_a

def find_global_mean_diffs(mean_diff_vectors, emotions, story_data, verify_prompts, verify_e_prompts, k=K_LAYERS):
    # per emotion: rank layers by the mean projection of held-out emotive stories onto the unit emotion vector
    # (no neutral) to pick top-k candidates; generate ALL of them into one table, judge once, keep the
    # max-hit-count layer (tie -> lower layer).
    nL = mean_diff_vectors.shape[0]
    layers = list(range((nL // 2) - L_LO, nL))
    print("generating neutral baselines...", flush=True)
    base_n = {t: strip_markers(generate(p, n=MAX_NEW)) for t, p in verify_prompts.items()}   # neutral baselines: once, global

    all_rows, candidates_by_e, md_by_layer = [], {}, {}
    for ei, e in enumerate(tqdm(emotions, desc="generate verify rows")):
        stories = tok_mean(story_data[e])                                         # [ns, L, d]  held-out emotive
        proj = {}
        for l in layers:
            uv = mean_diff_vectors[l, ei]; uv = uv / uv.norm()
            proj[l] = float((stories[:, l, :] @ uv).mean())                       # projection strength onto emotion dir (no neutral)
        candidates = sorted(layers, key=lambda l: (-proj[l], l))[:k]              # DESC, ties -> lower layer
        candidates_by_e[e] = candidates
        print(f"[{ei+1}/{len(emotions)}] {e}: top layers " + ", ".join(f"l{l}={proj[l]:.2f}" for l in candidates), flush=True)

        base_e = {t: strip_markers(generate(p, n=MAX_NEW)) for t, p in verify_e_prompts[e].items()}  # emotive baselines: once per emotion
        all_rows += gen_baseline_rows(e, base_n, base_e)
        for l in candidates:                                                      # generate ALL candidates (no early break)
            md_by_layer[(e, l)] = mean_diff_vectors[l, ei]
            all_rows += gen_rows(mean_diff_vectors[l, ei], l, e, verify_prompts, verify_e_prompts[e], base_n, base_e)

    json.dump(all_rows, open(os.path.join(DATA, "verify_table.json"), "w"), indent=2)   # checkpoint before judging
    print(f"generated {len(all_rows)} rows -> judging...", flush=True)
    judge_table(all_rows)
    json.dump(all_rows, open(os.path.join(DATA, "verify_table.json"), "w"), indent=2)   # overwrite with scores

    gmd = {}
    for e in emotions:
        results = []
        for l in candidates_by_e[e]:
            count, best_a = score_layer(all_rows, e, l)
            print(f"    layer {l}: count={count} best_a={best_a}", flush=True)
            results.append((count, l, best_a, md_by_layer[(e, l)]))
        cnt, l, best_a, md = max(results, key=lambda r: (r[0], -r[1]))            # max hit count; tie -> earlier (lower) layer
        if cnt > 0: gmd[e] = (l, md.clone(), float(best_a))                       # count 0 -> no steerable vector -> dropped
        print(f"    -> {('kept layer '+str(l)+f' (count={cnt})') if cnt > 0 else 'DROPPED'}", flush=True)
    return gmd

def main():
    sv_path = os.path.join(DATA, "steering_vectors.pt")
    if os.path.exists(sv_path):                                    # RESUME: reuse saved vectors, skip the expensive rebuild
        d = torch.load(sv_path)
        emotions = d["emotions"]; steering_vectors = d["vectors"].transpose(0, 1).contiguous()  # [|E|,L,d] -> [L,|E|,d]
        print("resumed from steering_vectors.pt:", len(emotions), "emotions (skipping build)")
    else:
        emotion_data, neutral_texts = load_stories(os.path.join(DATA, "stories_train.jsonl")), load_neutral(os.path.join(DATA, "neutral_train.jsonl"))
        print(len(emotion_data), "emotions,", sum(map(len, emotion_data.values())), "stories,", len(neutral_texts), "neutral")

        # 1,3,5,6: emotion activations -> per-emotion token-mean, mean over ALL its stories, rotate to layer-major.
        # (tok_mean_e_activations is accumulated per emotion so we never hold the full |E| x n x L x d tensor.)
        emotions = list(emotion_data)
        raw = []
        for e in emotions:
            tok_mean_e_activations = tok_mean(emotion_data[e])         # [n, L, d]
            raw.append(tok_mean_e_activations.mean(0)); print("  vec", e, tok_mean_e_activations.shape[0])
        layer_e_activations = torch.stack(raw, 1)                      # [L, |E|, d]   (steps 5,6)

        # 2,4,5,7,8: neutral activations -> token-mean, layer-mean, and per-layer PCA subspace.
        tok_mean_n_activations = tok_mean(neutral_texts)               # [n, L, d]     (steps 2,4,5)
        layer_n_activations = tok_mean_n_activations.mean(0)           # [L, d]        (step 7)
        eigen_values = pca_50(tok_mean_n_activations)                  # PCA needs the per-layer samples (step 8)

        Sum = torch.sum(layer_e_activations, axis=1)                  # [L, d]        (step 9)
        mean_diff_vectors = layer_e_activations.clone()                #                 (step 10)
        Lp1, E, d = mean_diff_vectors.shape
        for l in range(L_LO, Lp1):                                     #                 (step 11) layers [4, L-1]
            for e in range(E):
                tmp = mean_diff_vectors[l][e].clone()                  # 11.1
                tmp -= Sum[l] / E                                       # 11.2  mean diffing
                for pc in eigen_values[l]:                             # 11.3  project out confounders
                    tmp -= torch.dot(tmp, pc) * pc
                mean_diff_vectors[l][e] = tmp                           # 11.4
        steering_vectors = mean_diff_vectors - mean_diff_vectors.mean()  #             (step 12) center around mean

        save_layer_vectors(emotions, steering_vectors, sv_path)        # all_mead_diffs
        sv_dict = {e: steering_vectors[:, i] for i, e in enumerate(emotions)}
        save_vectors(control_vectors(sv_dict), os.path.join(DATA, "control_vectors.pt"))  # norm-matched random baseline
        print("saved steering_vectors.pt + control_vectors.pt:", len(emotions), "emotions")

    keep = [i for i, e in enumerate(emotions) if e in set(EMOTIONS)]          # filter to defs.EMOTIONS -- steering_vectors.pt
    dropped = [e for e in emotions if e not in set(EMOTIONS)]                 # itself is untouched, only this run's scope
    emotions = [emotions[i] for i in keep]; steering_vectors = steering_vectors[:, keep]
    print(f"verifying {len(emotions)}/{len(keep) + len(dropped)} emotions (defs.EMOTIONS filter); skipping: {dropped}")

    test_stories = load_stories(os.path.join(DATA, "stories_verify.jsonl"))   # held-out emotive stories -> layer scoring
    topics_v = pick_topics()                                      # 10 fixed verification topics
    verify_prompts   = {t: NEUTRAL_STORY_PROMPT.format(n=1, topic=t) for t in topics_v}                              # inject (neutral-toned story)
    verify_e_prompts = {e: {t: STORY_PROMPT.format(n=1, topic=t, emotion=e) for t in topics_v} for e in emotions}    # suppress (emotive)
    gmd = find_global_mean_diffs(steering_vectors, emotions, test_stories, verify_prompts, verify_e_prompts)  # stage 1
    torch.save(gmd, os.path.join(DATA, "global_mean_diffs.pt"))   # {emotion: (layer, vector, best_a)}
    print("saved global_mean_diffs.pt:", {e: (gmd[e][0], round(gmd[e][2], 3)) for e in gmd})
    print("dropped (no steerable vector):", [e for e in emotions if e not in gmd])

if __name__ == "__main__":
    main()
