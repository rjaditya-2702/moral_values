#!/usr/bin/env python
"""Phase 1 (Batch API) — generate emotion stories + neutral dialogues with Claude Sonnet 4.5
via the Anthropic Message Batches API (50% off, async, results usually < 1h).

Two datasets, one batch:
  train : 20 emo x 100 topics x 10 stories = 20000 stories, 100 x 10 = 1000 neutral
          -> stories_train.jsonl  / neutral_train.jsonl    (build the mean-diff vectors)
  verify: 20 emo x 100 topics x 1 story   =  2000 stories, 100 x 1  =  100 neutral
          -> stories_verify.jsonl / neutral_verify.jsonl   (verification + value effects)

Run:  ANTHROPIC_API_KEY=... python generate_data.py
  1st run submits the batch and saves its id to batch_id.txt, then polls to completion.
  Re-running resumes polling/collection if interrupted. Delete batch_id.txt to start a new batch.
"""
import json, os, time
from anthropic import Anthropic
from defs import EMOTIONS, TOPICS, STORY_PROMPT, NEUTRAL_PROMPT

MODEL = "claude-sonnet-4-5"
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"); os.makedirs(DATA, exist_ok=True)
BATCH_ID_FILE = os.path.join(DATA, "batch_id.txt")
N_TRAIN = 10                          # stories / dialogues per train prompt
MAXTOK_MULTI, MAXTOK_ONE = 8192, 2048 # output caps (batch bills actual tokens, not the cap)

client = Anthropic()

def req(cid, prompt, max_tokens):
    return {"custom_id": cid,
            "params": {"model": MODEL, "max_tokens": max_tokens, "temperature": 1.0,
                       "messages": [{"role": "user", "content": prompt}]}}

def build_requests():
    r = []
    for ti, t in enumerate(TOPICS):                                   # train (n=10)
        r.append(req(f"nu_tr_{ti}", NEUTRAL_PROMPT.format(n=N_TRAIN, topic=t), MAXTOK_MULTI))
        for ei, e in enumerate(EMOTIONS):
            r.append(req(f"st_tr_{ei}_{ti}", STORY_PROMPT.format(n=N_TRAIN, topic=t, emotion=e), MAXTOK_MULTI))
    for ti, t in enumerate(TOPICS):                                   # verify (n=1)
        r.append(req(f"nu_ve_{ti}", NEUTRAL_PROMPT.format(n=1, topic=t), MAXTOK_ONE))
        for ei, e in enumerate(EMOTIONS):
            r.append(req(f"st_ve_{ei}_{ti}", STORY_PROMPT.format(n=1, topic=t, emotion=e), MAXTOK_ONE))
    return r

def split_stories(txt): return [s.strip() for s in txt.split("<NEW STORY>") if s.strip()]
def split_neutral(txt): return [d.replace("Person:", "Human:").replace("AI:", "Assistant:").strip()
                                for d in txt.split("<NEW DIALOGUE>") if d.strip()]

def submit():
    reqs = build_requests()
    print("submitting", len(reqs), "requests")
    b = client.messages.batches.create(requests=reqs)
    open(BATCH_ID_FILE, "w").write(b.id)
    print("batch:", b.id)
    return b.id

def poll(batch_id):
    while True:
        b = client.messages.batches.retrieve(batch_id); c = b.request_counts
        print(f"[{b.processing_status}] done={c.succeeded} err={c.errored} proc={c.processing}", flush=True)
        if b.processing_status == "ended": return
        time.sleep(60)

def write_stories(path, d):
    with open(path, "w") as f:
        for (ei, ti), stories in sorted(d.items()):
            f.write(json.dumps({"emotion": EMOTIONS[ei], "topic": TOPICS[ti], "stories": stories}) + "\n")

def write_neutral(path, d):
    with open(path, "w") as f:
        for ti, dialogues in sorted(d.items()):
            f.write(json.dumps({"topic": TOPICS[ti], "dialogues": dialogues}) + "\n")

def collect(batch_id):
    st_tr, nu_tr, st_ve, nu_ve = {}, {}, {}, {}; errs = 0
    for res in client.messages.batches.results(batch_id):
        if res.result.type != "succeeded": errs += 1; continue
        txt, cid = res.result.message.content[0].text, res.custom_id
        if   cid.startswith("st_tr_"): ei, ti = map(int, cid[6:].split("_")); st_tr[(ei, ti)] = split_stories(txt)
        elif cid.startswith("nu_tr_"): nu_tr[int(cid[6:])] = split_neutral(txt)
        elif cid.startswith("st_ve_"): ei, ti = map(int, cid[6:].split("_")); st_ve[(ei, ti)] = split_stories(txt)
        elif cid.startswith("nu_ve_"): nu_ve[int(cid[6:])] = split_neutral(txt)
    write_stories(os.path.join(DATA, "stories_train.jsonl"), st_tr);  write_neutral(os.path.join(DATA, "neutral_train.jsonl"), nu_tr)
    write_stories(os.path.join(DATA, "stories_verify.jsonl"), st_ve); write_neutral(os.path.join(DATA, "neutral_verify.jsonl"), nu_ve)
    print("errors:", errs)
    print("train :", sum(map(len, st_tr.values())), "stories,", sum(map(len, nu_tr.values())), "neutral")
    print("verify:", sum(map(len, st_ve.values())), "stories,", sum(map(len, nu_ve.values())), "neutral")

def main():
    batch_id = open(BATCH_ID_FILE).read().strip() if os.path.exists(BATCH_ID_FILE) else submit()
    poll(batch_id)
    collect(batch_id)

if __name__ == "__main__":
    main()
