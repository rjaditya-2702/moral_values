#!/usr/bin/env python
"""Phase 1 — generate emotion stories + neutral dialogues (vLLM) -> stories.jsonl, neutral.jsonl.
Run:  python generate_data.py        (resumable; skips (emotion,topic) pairs already done)
Then free the GPU before running compute_steering_vectors.py."""
import json, os
os.environ["HF_HOME"] = "/workspace/.cache/huggingface"
os.environ["HF_HUB_DISABLE_XET"] = "1"          # no Xet
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"   # plain HTTPS (reliable on this pod)
from vllm import LLM, SamplingParams
from defs import EMOTIONS, TOPICS, STORY_PROMPT, NEUTRAL_PROMPT

MODEL = "Qwen/Qwen3-14B"
N_STORIES = 12
STORIES_FILE, NEUTRAL_FILE = "stories.jsonl", "neutral.jsonl"
EMO = EMOTIONS[:50]     # 50 emotions
TOP = TOPICS[:25]       # 25 topics -> 1250 story calls

def read_jsonl(p): return [json.loads(l) for l in open(p)] if os.path.exists(p) else []
def chat(tok, p):  return tok.apply_chat_template([{"role": "user", "content": p}],
                                                  tokenize=False, add_generation_prompt=True, enable_thinking=False)

def main():
    llm = LLM(model=MODEL, gpu_memory_utilization=0.9, trust_remote_code=True)
    tok = llm.get_tokenizer()
    sp  = SamplingParams(temperature=1.0, top_p=0.95, max_tokens=4096)

    # neutral dialogues (for the neutral-PCA subspace)
    done = {r["topic"] for r in read_jsonl(NEUTRAL_FILE)}
    todo = [t for t in TOP if t not in done]
    if todo:
        outs = llm.generate([chat(tok, NEUTRAL_PROMPT.format(n=N_STORIES, topic=t)) for t in todo], sp)
        with open(NEUTRAL_FILE, "a") as f:
            for t, o in zip(todo, outs):
                ds = [d.replace("Person:", "Human:").replace("AI:", "Assistant:").strip()
                      for d in o.outputs[0].text.split("<NEW DIALOGUE>") if d.strip()]
                f.write(json.dumps({"topic": t, "dialogues": ds}) + "\n")
    print("neutral records:", len(read_jsonl(NEUTRAL_FILE)))

    # stories (emotion x topic)
    done = {(r["emotion"], r["topic"]) for r in read_jsonl(STORIES_FILE)}
    todo = [(e, t) for e in EMO for t in TOP if (e, t) not in done]
    print("story prompts to run:", len(todo))
    if todo:
        outs = llm.generate([chat(tok, STORY_PROMPT.format(n=N_STORIES, topic=t, emotion=e)) for e, t in todo], sp)
        with open(STORIES_FILE, "a") as f:
            for (e, t), o in zip(todo, outs):
                st = [s.strip() for s in o.outputs[0].text.split("<NEW STORY>") if s.strip()]
                f.write(json.dumps({"emotion": e, "topic": t, "stories": st}) + "\n")
    recs = read_jsonl(STORIES_FILE)
    print("DONE:", len(recs), "records,", sum(len(r["stories"]) for r in recs), "stories,",
          len({r["emotion"] for r in recs}), "emotions")

if __name__ == "__main__":
    main()
