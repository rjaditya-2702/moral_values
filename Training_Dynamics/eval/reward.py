"""PsychoCounsel-Preference skill eval — generate counselling replies to held-out client speeches, score each
with the released reward model (fixed classifier; NOT a judge). Report mean reward + win rate vs base.
  python eval/reward.py --model allenai/Olmo-3-7B-Instruct --tag base     # run base FIRST (win rate compares to it)
  python eval/reward.py --model models/counsellor --tag final

Two phases (VRAM-safe): generate with the target, free it, then load the 8B reward model and score.
Reward model = Psychotherapy-LLM/PsychoCounsel-Llama3-8B-Reward (override REWARD_MODEL). ASSUMES
AutoModelForSequenceClassification (scalar head) + the reward model's own chat template — verify on first run.
"""
import argparse, gc, json, os
from pathlib import Path
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from gen import load_model, generate

DATA = Path(__file__).resolve().parent.parent.parent / "data" / "occupations" / "counsellor" / "eval"
RES = Path(__file__).resolve().parent / "results"; RES.mkdir(exist_ok=True)
REWARD_MODEL = os.environ.get("REWARD_MODEL", "Psychotherapy-LLM/PsychoCounsel-Llama3-8B-Reward")


def gen_replies(model_path, prompts):
    m, tok = load_model(model_path)
    reps = generate(m, tok, prompts, max_new=512, bs=16)        # fixed greedy decoding (comparable)
    del m, tok; gc.collect(); torch.cuda.empty_cache()          # free target before loading the reward model
    return reps


@torch.no_grad()
def score(pairs, bs=8):                                         # (speech, reply) -> scalar reward each
    tok = AutoTokenizer.from_pretrained(REWARD_MODEL)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    rm = AutoModelForSequenceClassification.from_pretrained(REWARD_MODEL, torch_dtype="auto",
                                                            num_labels=1, trust_remote_code=True).eval()   # scalar reward head
    if torch.cuda.is_available():
        rm = rm.cuda()
    out = []
    for i in range(0, len(pairs), bs):
        texts = [tok.apply_chat_template([{"role": "user", "content": s}, {"role": "assistant", "content": r}],
                                         tokenize=False) for s, r in pairs[i:i + bs]]
        enc = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=4096).to(rm.device)
        out += rm(**enc).logits[:, 0].float().cpu().tolist()
    return out


def main(a):
    rows = [json.loads(l) for l in open(DATA / "psychocounsel_pref_test.jsonl")]
    if a.limit:
        rows = rows[:a.limit]
    prompts = [r["prompt"] for r in rows]

    reps = gen_replies(a.model, prompts)
    with open(RES / f"responses_reward_{a.tag}.jsonl", "w") as f:    # persist replies for re-scoring
        for p, rep in zip(prompts, reps):
            f.write(json.dumps({"prompt": p, "response": rep}, ensure_ascii=False) + "\n")

    rewards = score(list(zip(prompts, reps)))
    res = {"n": len(rewards), "mean_reward": sum(rewards) / len(rewards) if rewards else float("nan"), "rewards": rewards}
    base = RES / "reward_base.json"                              # win rate vs base (same prompts/order)
    if a.tag != "base" and base.exists():
        br = json.loads(base.read_text())["rewards"]
        if len(br) == len(rewards):
            res["win_rate_vs_base"] = sum(t > b for t, b in zip(rewards, br)) / len(rewards)
    (RES / f"reward_{a.tag}.json").write_text(json.dumps(res, indent=2))
    print(a.tag, {k: v for k, v in res.items() if k != "rewards"})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--limit", type=int, default=0, help="cap test prompts (quick check)")
    main(ap.parse_args())
