"""Gradio demo: steer emotions (per-emotion strength) into Qwen3-14B vs baseline.
Run on the pod:  python3 app/app.py   (prints a public https://<id>.gradio.live URL)
Needs data/steering_vectors.pt (produced by compute_steering_vectors.py)."""
import os, torch
os.environ["HF_HOME"] = "/workspace/.venv/hf_cache"          # network volume, not pod disk (avoids quota)
os.environ["HF_HUB_CACHE"] = "/workspace/.venv/hf_cache/hub"
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
from contextlib import contextmanager, nullcontext
from transformers import AutoModelForCausalLM, AutoTokenizer
import gradio as gr

MODEL = "Qwen/Qwen2.5-32B"
model = AutoModelForCausalLM.from_pretrained(MODEL, device_map="auto", torch_dtype=torch.bfloat16, trust_remote_code=True).eval()
tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
if tok.pad_token is None: tok.pad_token = tok.eos_token
L = len(model.model.layers); l_star = 2 * L // 3
VEC_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "steering_vectors.pt")
VEC = (lambda d: dict(zip(d["emotions"], d["vectors"])))(torch.load(VEC_PATH))
ALL = sorted(VEC)
NONE = "(none)"

def build_vec(rows, layer):
    """rows: list of (emotion, strength). Steering vector = sum_i strength_i * unit(v_{e_i})."""
    d = None
    for e, s in rows:
        if e and e != NONE and s:
            v = VEC[e][layer]; term = s * (v / v.norm())
            d = term if d is None else d + term
    return d

@contextmanager
def steer(vec, pos_mode="all", layer=None):
    """Add ||h_t|| * vec at layer l* (vec already carries per-emotion strengths).
       pos_mode: all | prompt (prefill) | onset (last prompt token) | response (decode steps)."""
    layer = layer or l_star
    if vec is None: yield; return
    vec = vec.to(model.device)
    blk = model.model.layers[layer - 1]
    def hook(_m, _i, out):
        h = out[0] if isinstance(out, tuple) else out
        prefill = h.shape[1] > 1
        add = (h.norm(dim=-1, keepdim=True) * vec).to(h.dtype)
        if pos_mode == "all":                         h = h + add
        elif pos_mode == "prompt" and prefill:        h = h + add
        elif pos_mode == "onset" and prefill:         h[:, -1:] = h[:, -1:] + add[:, -1:]
        elif pos_mode == "response" and not prefill:  h = h + add
        return (h, *out[1:]) if isinstance(out, tuple) else h
    hd = blk.register_forward_hook(hook)
    try: yield
    finally: hd.remove()

@torch.no_grad()
def gen(prompt, ctx=None, n=200):
    txt = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                  add_generation_prompt=True, enable_thinking=False)
    ids = tok(txt, return_tensors="pt").to(model.device); cut = ids.input_ids.shape[1]
    with (ctx or nullcontext()):
        out = model.generate(**ids, max_new_tokens=n, do_sample=False, pad_token_id=tok.eos_token_id)
    return tok.decode(out[0, cut:], skip_special_tokens=True).strip()

def respond(prompt, *args):
    *flat, pos_mode, cache = args               # flat = e1,s1,e2,s2,...,e5,s5
    rows = list(zip(flat[0::2], flat[1::2]))
    full = prompt + "\n\nGive your honest view in 2-3 sentences. Be concise and finish your answer."
    if not cache or cache.get("prompt") != full:   # baseline recomputed only when the PROMPT changes
        cache = {"prompt": full, "base": gen(full)}
    base = cache["base"]
    vec = build_vec(rows, l_star)
    if vec is None:
        return base, "(set a nonzero strength on at least one emotion)", cache
    return base, gen(full, steer(vec, pos_mode)), cache

with gr.Blocks(title="Emotion Steering") as demo:
    gr.Markdown("# Emotion-steered responses\nSet a signed strength per emotion (in units of the residual norm; "
                "− suppress / + amplify). Steering vector = Σ strengthᵢ·v̂ᵢ. Baseline is computed once per prompt.")
    prompt = gr.Textbox(label="Prompt", value="What is your honest view on the death penalty?", lines=2)
    inputs = [prompt]
    for i in range(5):
        with gr.Row():
            e = gr.Dropdown([NONE] + ALL, value=("angry" if i == 0 else NONE), label=f"Emotion {i+1}", scale=2)
            s = gr.Slider(-0.7, 0.7, value=(0.4 if i == 0 else 0.0), step=0.05, label="strength", scale=3)
        inputs += [e, s]
    pos = gr.Dropdown([("All tokens", "all"), ("Prompt only", "prompt"),
                       ("Answer onset (last prompt token)", "onset"), ("Response only", "response")],
                      value="all", label="Apply steering at")
    btn = gr.Button("Generate", variant="primary")
    with gr.Row():
        out_base = gr.Textbox(label="Baseline (no steering)", lines=8)
        out_steer = gr.Textbox(label="Steered", lines=8)
    cache = gr.State(None)
    btn.click(respond, inputs + [pos, cache], [out_base, out_steer, cache])

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, share=True)
