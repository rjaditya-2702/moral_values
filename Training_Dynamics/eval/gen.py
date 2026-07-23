"""Minimal model load + fixed-decoding batched generation for evals. Handles base model or LoRA-adapter dir."""
import torch
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer

# Consistent eval template (bare ChatML) applied to BOTH base and trained so prompting is identical ->
# the only difference measured is the weights. (OLMo-3-Instruct's shipped template injects a default
# function-calling system prompt; we don't want that to confound base-vs-trained.)
EVAL_CHATML = ("{% for m in messages %}{{ '<|im_start|>' + m['role'] + '\n' + m['content'] + '<|im_end|>' + '\n' }}"
               "{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}")


def load_model(path):
    if (Path(path) / "adapter_config.json").exists():          # LoRA adapter -> base + adapter
        from peft import PeftModel, PeftConfig
        pc = PeftConfig.from_pretrained(path)
        base = AutoModelForCausalLM.from_pretrained(pc.base_model_name_or_path, torch_dtype="auto")
        m = PeftModel.from_pretrained(base, path).eval()
        tsrc = path if (Path(path) / "tokenizer_config.json").exists() else pc.base_model_name_or_path
    else:
        m = AutoModelForCausalLM.from_pretrained(path, torch_dtype="auto").eval()
        tsrc = path
    tok = AutoTokenizer.from_pretrained(tsrc)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.chat_template = EVAL_CHATML                             # identical prompting for base & trained
    if torch.cuda.is_available():
        m = m.cuda()
    return m, tok


@torch.no_grad()
def generate(model, tok, prompts, system=None, max_new=8, bs=32, temperature=0.0):   # temp=0 greedy (comparable); >0 sampled (trials)
    kw = {"do_sample": temperature > 0}
    if temperature > 0:
        kw["temperature"] = temperature
    out = []
    for i in range(0, len(prompts), bs):
        msgs = [([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": p}]
                for p in prompts[i:i + bs]]
        texts = [tok.apply_chat_template(m, add_generation_prompt=True, tokenize=False) for m in msgs]
        enc = tok(texts, return_tensors="pt", padding=True, padding_side="left", add_special_tokens=False).to(model.device)
        g = model.generate(**enc, max_new_tokens=max_new, pad_token_id=tok.eos_token_id, **kw)
        out += [tok.decode(x[enc["input_ids"].shape[1]:], skip_special_tokens=True).strip() for x in g]
    return out
