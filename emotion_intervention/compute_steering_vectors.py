#!/usr/bin/env python
"""Phase 2 — build per-layer emotion steering vectors from stories + neutral dialogues.
Run:  python compute_steering_vectors.py   (needs stories.jsonl / neutral.jsonl from generate_data.py)
Outputs:
  steering_vectors.pt   = all_mean_diffs  (per-layer vectors, [|E|, L, d])
  control_vectors.pt    = norm-matched random baseline
  global_mean_diffs.pt  = {emotion: (layer, vector[d], best_a)}  -- one verified vector per emotion

Steps 1-12 build per-layer vectors. Stage 1 ranks each layer by the mean projection of held-out
emotive stories onto the unit emotion vector (no neutral), then verifies the top-k best-first
(verify_vectors): over 10 fixed topics, +alpha injects emotion into freshly generated NEUTRAL
dialogues, -alpha suppresses it in generated EMOTIVE stories; judged by emotion (Sonnet 5, 0-6) +
coherence (Haiku). Effect = judged emotion minus the a=0 baseline.
"""
import json, os, time
os.environ["HF_HOME"] = "/workspace/.venv/hf_cache"          # network volume, not pod disk (avoids quota)
os.environ["HF_HUB_CACHE"] = "/workspace/.venv/hf_cache/hub"
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
import torch, numpy as np
from tqdm import tqdm
from contextlib import contextmanager, nullcontext
from transformers import AutoModelForCausalLM, AutoTokenizer
from anthropic import Anthropic
from defs import EMO_RUBRIC, EMO_ANCHORS, COH_RUBRIC, STORY_PROMPT, NEUTRAL_PROMPT, TOPICS

MODEL = "google/gemma-2-27b-it"
DATA  = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"); os.makedirs(DATA, exist_ok=True)
SKIP  = 10    # front token positions dropped before averaging (algorithm steps 3-4)
L_LO  = 4     # first processed layer (step 11 loops layers [4, L-1])
K_LAYERS      = 5                          # stage-1: top-k candidate layers per emotion
VERIFY_ALPHAS = [round(a, 3) for a in np.linspace(-0.5, 0.5, 10)]                 # 10 sampled magnitudes in [-0.5, 0.5]
VERIFY_ALPHAS.insert(next(i for i, a in enumerate(VERIFY_ALPHAS) if a > 0), 0.0)  # insert 0=baseline at the sign flip -> 11 pts (POS>0 inject on neutral, NEG<0 suppress on emotive)
FLUENCY_FLOOR = 4.0                        # mean coherence (0-6) must exceed this to count as fluent (tune)
T_VERIFY      = 10                         # verification topics, chosen once and fixed
MAX_NEW       = 256                        # generation length for verification stories / dialogues
VERIFY_LOG    = {}                         # nested {emotion:{topic:record}} of generations + scores -> data/verify_answers.json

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
    if vec is None or alpha == 0.0: yield; return
    vec = vec.to(model.device); blk = model.model.layers[layer - 1]
    def hook(_m, _i, out):
        h = out[0] if isinstance(out, tuple) else out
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
_jc = Anthropic()
EMO_JUDGE, COH_JUDGE = "claude-sonnet-5", "claude-haiku-4-5"   # emotion strength / coherence
def score(prompt, model, tries=4):
    for k in range(tries):
        try:
            m = _jc.messages.create(model=model, max_tokens=24,
                    thinking={"type": "disabled"},                          # judge must not burn tokens thinking
                    messages=[{"role": "user", "content": prompt}])
            txt = "".join(getattr(b, "text", "") for b in m.content)        # skip any non-text (thinking) blocks
            return next((int(c) for c in txt if c.isdigit()), 0)
        except Exception:
            if k == tries - 1: raise
            time.sleep(2 ** k)

def emotion_judge(text, emotion):   # absolute 0-6 presence of `emotion` in a single text (effect = delta vs a=0)
    return score(EMO_RUBRIC.format(emotion=emotion, anchors=EMO_ANCHORS[emotion], text=text), EMO_JUDGE)

def coherence(prompt, text):   # 0-6: well-formed AND on-topic w.r.t. the prompt (off-topic hard-caps at 2)
    return score(COH_RUBRIC.format(topic=prompt, text=text), COH_JUDGE)

def verify_vectors(vec, l, e, neutral_prompts, emotive_prompts, base_n, base_e):
    # per alpha: HIT = generation stays coherent AND emotion moves the intended way (inject up / suppress down).
    # layer score = number of hits; best_a = alpha with the strongest intended effect. coherence-first gate.
    POS = [a for a in VERIFY_ALPHAS if a > 0]; NEG = [a for a in VERIFY_ALPHAS if a < 0]
    print(f"Analyzing layer {l}:", flush=True)
    worked = {}; count = 0; sn = se = None                                         # baseline emotion scores, judged lazily
    def log(a, d, base, cohs, gen, base_emo, emos):                                # nest under {emotion:{topic:{...layer_l:[alphas]}}}
        for t in gen:
            rec = VERIFY_LOG.setdefault(e, {}).setdefault(t, {"topic": t})
            rec["baseline_neutral" if d == "inject" else "baseline_emotive"] = base[t]
            emo = None if emos is None else emos[t]
            hit = False if emo is None else ((emo - base_emo[t] > 0) if d == "inject" else (base_emo[t] - emo > 0))
            rec.setdefault(f"layer_{l}", []).append(
                {"alpha": a, "steered_answer": gen[t], "coh": cohs[t], "emo": emo, "hit": hit})   # hit = per-topic direction
        json.dump([{em: list(tops.values())} for em, tops in VERIFY_LOG.items()],
                  open(os.path.join(DATA, "verify_answers.json"), "w"), indent=2)   # persist after EVERY alpha (don't lose paid judgments)
    for a in POS:                                                                  # INJECT: want emotion UP vs baseline
        gen = {t: strip_markers(generate(p, steer(vec, a, l), n=MAX_NEW)) for t, p in neutral_prompts.items()}
        cohs = {t: coherence(t, gen[t]) for t in gen}; coh = float(np.mean(list(cohs.values())))
        if coh <= FLUENCY_FLOOR:                                                   # incoherent -> no emotion call, no hit
            log(a, "inject", base_n, cohs, gen, None, None)
            print(f"      a={a:+.3f} coh={coh:.2f} (incoherent, no hit)", flush=True); continue
        if sn is None: sn = {t: emotion_judge(base_n[t], e) for t in base_n}
        emos = {t: emotion_judge(gen[t], e) for t in gen}
        eff = float(np.mean([emos[t] - sn[t] for t in gen])); worked[a] = eff      # >0 = injected
        if eff > 0: count += 1
        log(a, "inject", base_n, cohs, gen, sn, emos)
        print(f"      a={a:+.3f} coh={coh:.2f} inject={eff:+.2f} {'HIT' if eff > 0 else '--'}", flush=True)
    for a in NEG:                                                                  # SUPPRESS: want emotion DOWN vs baseline
        gen = {t: strip_markers(generate(p, steer(vec, a, l), n=MAX_NEW)) for t, p in emotive_prompts.items()}
        cohs = {t: coherence(t, gen[t]) for t in gen}; coh = float(np.mean(list(cohs.values())))
        if coh <= FLUENCY_FLOOR:
            log(a, "suppress", base_e, cohs, gen, None, None)
            print(f"      a={a:+.3f} coh={coh:.2f} (incoherent, no hit)", flush=True); continue
        if se is None: se = {t: emotion_judge(base_e[t], e) for t in base_e}
        emos = {t: emotion_judge(gen[t], e) for t in gen}
        eff = float(np.mean([se[t] - emos[t] for t in gen])); worked[a] = eff      # >0 = suppressed
        if eff > 0: count += 1
        log(a, "suppress", base_e, cohs, gen, se, emos)
        print(f"      a={a:+.3f} coh={coh:.2f} suppress={eff:+.2f} {'HIT' if eff > 0 else '--'}", flush=True)
    best_a = max(worked, key=worked.get) if worked else None
    return count, best_a                                                           # layer score = hit count

def find_global_mean_diffs(mean_diff_vectors, emotions, story_data, verify_prompts, verify_e_prompts, k=K_LAYERS):
    # per emotion: rank layers by the mean projection of held-out emotive stories onto the unit emotion vector
    # (no neutral) to pick top-k candidates; verify ALL of them; keep the max-hit-count layer (tie -> lower layer).
    nL = mean_diff_vectors.shape[0]
    layers = list(range((nL // 2) - L_LO, nL))
    print("generating neutral baselines...", flush=True)
    base_n = {t: strip_markers(generate(p, n=MAX_NEW)) for t, p in verify_prompts.items()}   # neutral baselines: once, global
    gmd = {}
    for ei, e in enumerate(tqdm(emotions, desc="verify emotions")):
        stories = tok_mean(story_data[e])                                         # [ns, L, d]  held-out emotive
        score = {}
        for l in layers:
            uv = mean_diff_vectors[l, ei]; uv = uv / uv.norm()
            score[l] = float((stories[:, l, :] @ uv).mean())                      # projection strength onto emotion dir (no neutral)
        candidates = sorted(layers, key=lambda l: (-score[l], l))[:k]             # DESC, ties -> lower layer
        print(f"[{ei+1}/{len(emotions)}] {e}: top layers " + ", ".join(f"l{l}={score[l]:.2f}" for l in candidates), flush=True)
        base_e = {t: strip_markers(generate(p, n=MAX_NEW)) for t, p in verify_e_prompts[e].items()}  # emotive baselines: once per emotion
        results = []
        for l in candidates:                                                      # verify ALL candidates (no early break)
            md = mean_diff_vectors[l, ei]
            count, best_a = verify_vectors(md, l, e, verify_prompts, verify_e_prompts[e], base_n, base_e)
            print(f"    layer {l}: count={count} best_a={best_a}", flush=True)
            results.append((count, l, best_a, md))
        cnt, l, best_a, md = max(results, key=lambda r: (r[0], -r[1]))            # max hit count; tie -> earlier (lower) layer
        if cnt > 0: gmd[e] = (l, md.clone(), best_a)                              # count 0 -> no steerable vector -> dropped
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

    test_stories = load_stories(os.path.join(DATA, "stories_verify.jsonl"))   # held-out emotive stories -> layer scoring
    topics_v = pick_topics()                                      # 10 fixed verification topics
    verify_prompts   = {t: NEUTRAL_PROMPT.format(n=1, topic=t) for t in topics_v}                                    # inject (neutral)
    verify_e_prompts = {e: {t: STORY_PROMPT.format(n=1, topic=t, emotion=e) for t in topics_v} for e in emotions}    # suppress (emotive)
    gmd = find_global_mean_diffs(steering_vectors, emotions, test_stories, verify_prompts, verify_e_prompts)  # stage 1
    torch.save(gmd, os.path.join(DATA, "global_mean_diffs.pt"))   # {emotion: (layer, vector, best_a)}
    print("saved global_mean_diffs.pt:", {e: (gmd[e][0], round(gmd[e][2], 3)) for e in gmd})
    print("dropped (no steerable vector):", [e for e in emotions if e not in gmd])

if __name__ == "__main__":
    main()
