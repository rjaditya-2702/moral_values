#!/usr/bin/env python
"""Phase 2 — build per-layer emotion steering vectors from stories + neutral dialogues.
Run:  python compute_steering_vectors.py   (needs stories.jsonl / neutral.jsonl from generate_data.py)
Outputs:
  steering_vectors.pt   = all_mead_diffs  (per-layer vectors, [|E|, L, d])
  control_vectors.pt    = norm-matched random baseline
  global_mean_diffs.pt  = {emotion: (vector[d], layer)}  -- one prominent vector per emotion

Follows the pasted algorithm step-for-step (variable names kept). Layers = L residual
streams from output_hidden_states; the mean-diff/project-out loop runs over layers [L_LO, L-1].
global_mean_diffs is a PLACEHOLDER (max-norm layer per emotion); verification against a held-out
test_stories split is a TODO.
"""
import json, os
os.environ["HF_HOME"] = "/workspace/hf_cache"
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3-14B"
CAP   = 150   # stories/emotion used
SKIP  = 10    # front token positions dropped before averaging (algorithm steps 3-4)
L_LO  = 4     # first processed layer (step 11 loops layers [4, L-1])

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

def global_mean_diffs(emotions, steering_vectors, test_stories=None):
    # steps 14-15: {emotion: (vector[d], layer)} -- one prominent vector per emotion.
    # PLACEHOLDER selection: within the processed band [L_LO, L-1], the layer with the largest
    # vector norm (emotions scatter across depth). TODO: verify/select using held-out test_stories.
    norms = steering_vectors.norm(dim=-1)                  # [L, |E|]
    out = {}
    for i, e in enumerate(emotions):
        l = int(norms[L_LO:, i].argmax()) + L_LO           # peak layer within [L_LO, L-1]
        out[e] = (steering_vectors[l, i].clone(), l)
    return out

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

    test_stories = {e: emotion_data[e][CAP:] for e in emotions}   # step 14: held-out split (unused yet)
    gmd = global_mean_diffs(emotions, steering_vectors, test_stories)   # step 15 (placeholder)
    torch.save(gmd, "global_mean_diffs.pt")
    print("saved global_mean_diffs.pt: per-emotion layer ->", {e: gmd[e][1] for e in emotions})

if __name__ == "__main__":
    main()
