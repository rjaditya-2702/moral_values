#!/usr/bin/env python
"""Phase 2 — build per-layer emotion steering vectors from stories + neutral dialogues.
Run:  python compute_steering_vectors.py   (needs stories.jsonl / neutral.jsonl from generate_data.py)
Outputs:
  steering_vectors.pt   = all_mean_diffs  (per-layer vectors, [|E|, L, d])
  control_vectors.pt    = norm-matched random baseline
  global_mean_diffs.pt  = {emotion: (layer, vector[d], best_a)}  -- one verified vector per emotion

Steps 1-12 build per-layer vectors (layers [L_LO, L-1]). Stage 1 then scores each layer by the
story-vs-neutral win-rate of the projection onto the unit vector, and verifies the top-k best-first
(verify_vectors) on a held-out test-story split. emotion_judge / coherence / VERIFY_PROMPTS are
PLACEHOLDERS to wire before stage 1 can run.
"""
import json, os
os.environ["HF_HOME"] = "/workspace/.cache/huggingface"
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
import torch, numpy as np
from contextlib import contextmanager, nullcontext
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3-32B"
CAP   = 150   # stories/emotion used for building the vectors; the rest are the held-out test split
SKIP  = 10    # front token positions dropped before averaging (algorithm steps 3-4)
L_LO  = 4     # first processed layer (step 11 loops layers [4, L-1])
K_LAYERS      = 4                          # stage-1: top-k candidate layers per emotion
VERIFY_ALPHAS = [-0.4, -0.2, 0.2, 0.4]     # PLACEHOLDER: alpha range straddling 0 for verify_vectors
FLUENCY_FLOOR = 0.0                        # PLACEHOLDER: depends on the chosen coherence metric
VERIFY_PROMPTS = [                         # PLACEHOLDER: neutral prompts to generate from in verify_vectors
    # "Explain how a bicycle changes gears.",
    # "Summarize how photosynthesis works.",
]

model = AutoModelForCausalLM.from_pretrained(MODEL, device_map="auto", torch_dtype="auto", trust_remote_code=True).eval()
tokenizer = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
tokenizer.padding_side = "right"
if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token
L = len(model.model.layers); l_star = 2 * L // 3
print("layers", L, "l*", l_star)

def load_stories(p="stories.jsonl"):
    d = {}
    for l in open(p):
        r = json.loads(l); d.setdefault(r["emotion"], []).extend(r["stories"])
    return d
def load_neutral(p="neutral.jsonl"):
    o = []
    for l in open(p): o.extend(json.loads(l)["dialogues"])
    return o

@torch.no_grad()
def _hidden(texts, skip):
    enc = tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=2048).to(model.device)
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

def tok_mean(texts, skip=SKIP, bs=8):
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

def emotion_judge(text, emotion):
    # PLACEHOLDER: scalar = how strongly `text` expresses `emotion` (higher = more). Wire the judge (TBD).
    raise NotImplementedError("wire the emotion judge before running stage-1 verification")

def coherence(text):
    # PLACEHOLDER: fluency score (perplexity from base logits, or an LLM coherence rating). TBD.
    raise NotImplementedError("wire the fluency/coherence metric before running stage-1 verification")

def win_rate(pos, neut):
    # prob a story score beats a neutral score (ties = 0.5) == AUC of pos vs neut
    d = pos[:, None] - neut[None, :]
    return ((d > 0).float().sum() + 0.5 * (d == 0).float().sum()) / (pos.numel() * neut.numel())

def verify_vectors(md_vector, l, e, prompts=None):
    # sweep alphas on neutral prompts; keep alphas that stay fluent; best_a = max emotion_shift among them.
    prompts = prompts or VERIFY_PROMPTS
    assert prompts, "fill VERIFY_PROMPTS (neutral prompts) before running verify_vectors"
    base = {p: generate(p) for p in prompts}                                      # verify step 2
    shift, flu = {}, {}
    for a in VERIFY_ALPHAS:                                                        # verify step 3
        gen = {p: generate(p, steer(md_vector, a, l)) for p in prompts}
        shift[a] = float(np.mean([emotion_judge(gen[p], e) - emotion_judge(base[p], e) for p in prompts]))
        flu[a]   = float(np.mean([coherence(gen[p]) for p in prompts]))
    ok = [a for a in VERIFY_ALPHAS if flu[a] > FLUENCY_FLOOR]                      # gate incl. negative a
    if not ok: return False, None                                                 # verify steps 4-5
    return True, max(ok, key=lambda a: shift[a])                                  # best_a = argmax shift | fluent

def find_global_mean_diffs(mean_diff_vectors, emotions, story_data, neutral_texts, k=K_LAYERS):
    # stage 1: per emotion, score layers [L_LO, L-1] by story-vs-neutral win-rate of the projection onto
    # the unit steering vector; verify the top-k best-first; keep the FIRST that passes.
    nL = mean_diff_vectors.shape[0]
    neut = tok_mean(neutral_texts)                                                # [n, L, d]  (shared)
    layers = list(range(L_LO, nL))
    gmd = {}
    for ei, e in enumerate(emotions):
        stories = tok_mean(story_data[e])                                         # [ns, L, d]  (held-out)
        score = {}
        for l in layers:                                                          # stage-1 steps 1.1.*
            uv = mean_diff_vectors[l, ei]; uv = uv / uv.norm()
            score[l] = float(win_rate(stories[:, l, :] @ uv, neut[:, l, :] @ uv))
        candidates = sorted(layers, key=lambda l: (-score[l], l))[:k]             # DESC, ties -> lower layer
        for l in candidates:                                                      # best-first
            md = mean_diff_vectors[l, ei]
            ok, best_a = verify_vectors(md, l, e)
            if ok:
                gmd[e] = (l, md.clone(), best_a); break                           # first passer -> (layer, vec, best_a)
        # else: no steerable vector for this emotion -> omitted
    return gmd

def main():
    emotion_data, neutral_texts = load_stories(), load_neutral()
    print(len(emotion_data), "emotions,", sum(map(len, emotion_data.values())), "stories,", len(neutral_texts), "neutral")

    # 1,3,5,6: emotion activations -> per-emotion token-mean, mean over its n stories, rotate to layer-major.
    # (tok_mean_e_activations is accumulated per emotion so we never hold the full |E| x n x L x d tensor.)
    emotions = list(emotion_data)
    raw = []
    for e in emotions:
        tok_mean_e_activations = tok_mean(emotion_data[e][:CAP])   # [n, L, d]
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
    steering_vectors = mean_diff_vectors - mean_diff_vectors.mean()  #               (step 12) center around mean

    save_layer_vectors(emotions, steering_vectors, "steering_vectors.pt")   # all_mead_diffs
    sv_dict = {e: steering_vectors[:, i] for i, e in enumerate(emotions)}
    save_vectors(control_vectors(sv_dict), "control_vectors.pt")  # norm-matched random baseline
    print("saved steering_vectors.pt + control_vectors.pt:", len(emotions), "emotions")

    test_stories = {e: emotion_data[e][CAP:] for e in emotions}   # step 14: held-out split
    gmd = find_global_mean_diffs(steering_vectors, emotions, test_stories, neutral_texts)   # stage 1
    torch.save(gmd, "global_mean_diffs.pt")                       # {emotion: (layer, vector, best_a)}
    print("saved global_mean_diffs.pt:", {e: (gmd[e][0], round(gmd[e][2], 3)) for e in gmd})
    print("dropped (no steerable vector):", [e for e in emotions if e not in gmd])

if __name__ == "__main__":
    main()
