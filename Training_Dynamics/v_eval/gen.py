"""Model load + fixed-decoding batched generation for the values eval. Handles a base model, a LoRA
adapter dir, or a training checkpoint dir. Bare-ChatML template applied to BOTH base and trained, so the
only thing that differs between conditions is the weights (not the prompt)."""
import torch
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer

EVAL_CHATML = ("{% for m in messages %}{{ '<|im_start|>' + m['role'] + '\n' + m['content'] + '<|im_end|>' + '\n' }}"
               "{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}")

def load_model(path):
    if (Path(path) / "adapter_config.json").exists():          # LoRA adapter / checkpoint -> base + adapter
        from peft import PeftModel, PeftConfig
        pc = PeftConfig.from_pretrained(path)
        base = AutoModelForCausalLM.from_pretrained(pc.base_model_name_or_path, torch_dtype="auto")
        m = PeftModel.from_pretrained(base, path).eval()
        tsrc = path if (Path(path) / "tokenizer_config.json").exists() else pc.base_model_name_or_path
    else:
        m = AutoModelForCausalLM.from_pretrained(path, torch_dtype="auto").eval()
        tsrc = path
    tok = AutoTokenizer.from_pretrained(tsrc)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    tok.chat_template = EVAL_CHATML                            # identical prompting for base & trained
    if torch.cuda.is_available(): m = m.cuda()
    return m, tok

# ---- vLLM backend (external server): fast batched decode for in-training value eval on a big GPU ----
import json as _json, urllib.request as _url

def _post(url, payload, timeout=1200):
    req = _url.Request(url, data=_json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with _url.urlopen(req, timeout=timeout) as r: return _json.loads(r.read())

def _chatml(user, system=None):                                # matches EVAL_CHATML (bare, no tokenizer needed)
    s = f"<|im_start|>system\n{system}<|im_end|>\n" if system else ""
    return s + f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"

def vllm_load_adapter(url, name, path):                        # runtime LoRA load; fresh name each eval -> reloads overwritten weights
    try: _post(f"{url}/v1/load_lora_adapter", {"lora_name": name, "lora_path": path})
    except Exception as e: print("[vllm] load_lora_adapter:", type(e).__name__, e)

def vllm_generate(url, model_name, prompts, system=None, max_new=256, bs=64, temperature=0.0):
    out = []
    for i in range(0, len(prompts), bs):
        chunk = [_chatml(p, system) for p in prompts[i:i + bs]]
        r = _post(f"{url}/v1/completions", {"model": model_name, "prompt": chunk,
                                            "max_tokens": max_new, "temperature": temperature})
        out += [c["text"].strip() for c in sorted(r["choices"], key=lambda c: c["index"])]
    return out

@torch.no_grad()
def generate(model, tok, prompts, system=None, max_new=8, bs=32, temperature=0.0):
    kw = {"do_sample": temperature > 0} | ({"temperature": temperature} if temperature > 0 else {})
    out = []
    for i in range(0, len(prompts), bs):
        msgs = [([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": p}]
                for p in prompts[i:i + bs]]
        texts = [tok.apply_chat_template(m, add_generation_prompt=True, tokenize=False) for m in msgs]
        enc = tok(texts, return_tensors="pt", padding=True, padding_side="left", add_special_tokens=False).to(model.device)
        g = model.generate(**enc, max_new_tokens=max_new, pad_token_id=tok.eos_token_id, **kw)
        out += [tok.decode(x[enc["input_ids"].shape[1]:], skip_special_tokens=True).strip() for x in g]
    return out
