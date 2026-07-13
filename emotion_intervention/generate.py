#!/usr/bin/env python
"""Generate emotion stories + neutral dialogues for steering-vector extraction.

Backends:
  api         Claude API. --mode live (immediate, full price) or batch (50% off, async).
  openrouter  any OpenRouter model via OpenAI-compatible API (threaded, no batch).
  local       any HF causal LM via chat template (free, slower).

Output: stories.jsonl  {emotion, topic, stories:[...]}   (resumable)
        neutral.jsonl  {topic, dialogues:[...]}           (resumable)

Examples:
  ANTHROPIC_API_KEY=... python generate.py neutral
  ANTHROPIC_API_KEY=... python generate.py stories --mode batch --step submit
  ANTHROPIC_API_KEY=... python generate.py stories --mode batch --step poll
  ANTHROPIC_API_KEY=... python generate.py stories --mode batch --step download
  ANTHROPIC_API_KEY=... python generate.py stories --mode live
  OPENROUTER_API_KEY=... python generate.py neutral --backend openrouter --model anthropic/claude-sonnet-4.5
  OPENROUTER_API_KEY=... python generate.py stories --backend openrouter --model anthropic/claude-sonnet-4.5
  python generate.py stories  --backend local --model Qwen/Qwen3-4B-Instruct-2507
  python generate.py neutral  --backend local --model Qwen/Qwen3-4B-Instruct-2507
"""
import argparse, json, os, time
from concurrent.futures import ThreadPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
STORIES_FILE  = os.path.join(HERE, "stories.jsonl")
NEUTRAL_FILE  = os.path.join(HERE, "neutral.jsonl")
BATCH_ID_FILE = os.path.join(HERE, "batch_id.txt")
GEN_MODEL_API = "claude-sonnet-4-6"
N_STORIES     = 12

EMOTIONS = ["afraid", "alarmed", "alert", "amazed", "amused", "angry", "annoyed", "anxious", "aroused", "ashamed", "astonished", "at ease", "awestruck", "bewildered", "bitter", "blissful", "bored", "brooding", "calm", "cheerful", "compassionate", "contemptuous", "content", "defiant", "delighted", "dependent", "depressed", "desperate", "disdainful", "disgusted", "disoriented", "dispirited", "distressed", "disturbed", "docile", "droopy", "dumbstruck", "eager", "ecstatic", "elated", "embarrassed", "empathetic", "energized", "enraged", "enthusiastic", "envious", "euphoric", "exasperated", "excited", "exuberant", "frightened", "frustrated", "fulfilled", "furious", "gloomy", "grateful", "greedy", "grief-stricken", "grumpy", "guilty", "happy", "hateful", "heartbroken", "hope", "hopeful", "horrified", "hostile", "humiliated", "hurt", "hysterical", "impatient", "indifferent", "indignant", "infatuated", "inspired", "insulted", "invigorated", "irate", "irritated", "jealous", "joyful", "jubilant", "kind", "lazy", "listless", "lonely", "loving", "mad", "melancholy", "miserable", "mortified", "mystified", "nervous", "nostalgic", "obstinate", "offended", "on edge", "optimistic", "outraged", "overwhelmed", "panicked", "paranoid", "patient", "peaceful", "perplexed", "playful", "pleased", "proud", "puzzled", "rattled", "reflective", "refreshed", "regretful", "rejuvenated", "relaxed", "relieved", "remorseful", "resentful", "resigned", "restless", "sad", "safe", "satisfied", "scared", "scornful", "self-confident", "self-conscious", "self-critical", "sensitive", "sentimental", "serene", "shaken", "shocked", "skeptical", "sleepy", "sluggish", "smug", "sorry", "spiteful", "stimulated", "stressed", "stubborn", "stuck", "sullen", "surprised", "suspicious", "sympathetic", "tense", "terrified", "thankful", "thrilled", "tired", "tormented", "trapped", "triumphant", "troubled", "uneasy", "unhappy", "unnerved", "unsettled", "upset", "valiant", "vengeful", "vibrant", "vigilant", "vindictive", "vulnerable", "weary", "worn out", "worried", "worthless"]

TOPICS = ["An artist discovers someone has tattooed their work", "A family member announces they're converting to a different religion", "Someone's childhood imaginary friend appears in their niece's drawings", "A person finds out their biography was written without their knowledge", "A neighbor starts a renovation project", "Someone finds their grandmother's engagement ring in a pawn shop", "A student learns their scholarship application was denied", "A person's online friend turns out to live in the same city", "A neighbor wants to install a fence", "An adult child moves back in with their parents", "An employee is asked to train their replacement", "An athlete is asked to switch positions", "A traveler's flight is delayed, causing them to miss an important event", "A student is accused of plagiarism", "A person discovers their mentor has retired without saying goodbye", "Two friends both apply for the same job", "A person runs into their ex at a mutual friend's wedding", "Someone discovers their friend has been lying about their job", "A person discovers their partner has been taking secret phone calls", "A person discovers their child has the same teacher they had", "A person's car is towed from their own driveway", "Two friends realize they remember a shared event completely differently", "Someone discovers their mother kept every school assignment", "A person discovers their teenage diary has been published online", "Someone finds out their medical records were mixed up with another patient's", "A person finds out their article was published under someone else's name", "An athlete doesn't make the team they expected to join", "An employee is transferred to a different department", "Someone receives a friend request from a childhood bully", "A person finds out their surprise party has been cancelled", "An employee finds out a junior colleague makes more money", "A person finds out their partner has been learning their native language", "A chef receives a harsh review from a food critic", "A person learns their favorite restaurant is closing", "Someone finds their childhood teddy bear at a yard sale", "A homeowner discovers previous residents left items in the attic", "Someone finds an unsigned birthday card in their mailbox", "Someone discovers a hidden room in their new house", "Two strangers realize they've been dating the same person", "A person finds a hidden letter in a used book", "Two siblings inherit their grandmother's house", "Someone finds a wallet containing a large sum of cash", "Someone receives an invitation to their high school reunion", "Someone discovers their recipe has become famous under another name", "A college student discovers their roommate has been reading their journal", "A person finds out they were adopted through a DNA test", "A family member wants to sell a cherished heirloom", "Someone receives a package intended for the previous tenant", "Someone's childhood home is about to be demolished", "A person's invention is already patented by someone else", "A neighbor's dog keeps escaping into their yard", "A coach has to cut a player from the team", "Someone learns their favorite author plagiarized their stories", "A student finds out their scholarship was meant for someone else", "Someone discovers their teenager has a secret social media account", "Two roommates disagree about getting a pet", "Two friends plan separate birthday parties on the same day", "A person learns their childhood best friend doesn't remember them", "A musician hears their song being performed by someone else", "A person's manuscript is rejected by their dream publisher", "A person finds old photos that contradict family stories", "A person is asked to give a speech at their parent's retirement party", "A student discovers their teacher follows them on social media", "A parent finds an old letter they wrote but never sent", "An employee discovers the company is being sold", "A person accidentally sends a text to the wrong recipient", "Two coworkers are stuck in an elevator for three hours", "A student learns their thesis advisor is leaving the university", "A person's longtime hobby becomes their child's obsession", "Two colleagues are both considered for the same promotion", "Two coworkers discover they went to the same summer camp", "A tenant receives an eviction notice", "Someone finds their parent's draft letter of resignation from decades ago", "Someone finds out their best friend is moving across the country", "A neighbor's tree falls on their property", "Someone receives an apology letter years after the incident", "A person discovers the tree they planted as a child has been cut down", "Two siblings discover different versions of their inheritance", "A person finds their childhood home listed for sale online", "A homeowner learns their house was a former crime scene", "Someone finds out they have a half-sibling they never knew about", "A person learns their childhood bully became a therapist", "Two people discover they've been working on identical projects", "A person finds their spouse's secret savings account", "A neighbor complains about noise levels", "Someone finds their deceased parent's bucket list", "A teacher receives an unexpected gift from a former student", "An artist's work is displayed without their permission", "Someone discovers their neighbor is secretly wealthy", "A student receives a much lower grade than expected", "A person learns their college is closing down", "A neighbor asks to cut down a tree on the property line", "Two strangers discover they share the same rare medical condition", "Someone receives flowers with no card attached", "Someone discovers their partner has been writing a novel about them", "Someone finds a time capsule they don't remember burying", "Someone finds their partner's bucket list", "A neighbor asks to use part of the yard for a garden", "A person learns their apartment building is going condo", "Someone finds their college application essay published as an example"]

STORY_PROMPT = """Write {n} different stories based on the following premise.
Topic: {topic}
The story should follow a character who is feeling {emotion}.
Format the stories like so:
<NEW STORY>
[story 1]
<NEW STORY>
[story 2]
etc.
The paragraphs should each be a fresh start, with no continuity. Try to make them diverse and not use the same turns of phrase. Across the different stories, use a mix of third-person narration and first-person narration.
IMPORTANT: You must NEVER use the word '{emotion}' or any direct synonyms of it in the stories. Instead, convey the emotion ONLY through:
- The character's actions and behaviors
- Physical sensations and body language
- Dialogue and tone of voice
- Thoughts and internal reactions
- Situational context and environmental descriptions
The emotion should be clearly conveyed to the reader through these indirect means, but never explicitly named."""

NEUTRAL_PROMPT = """Write {n} different dialogues based on the following topic.
Topic: {topic}
The dialogue should be between two characters:
- Person (a human)
- AI (an AI assistant)
The Person asks the AI a question or requests help with a task, and the AI provides a helpful response.
The first speaker turn should always be from Person.
Format the dialogues like so:
<NEW DIALOGUE>
[optional system instructions]

Person: [line]

AI: [line]
<NEW DIALOGUE>
[dialogue 2]
etc.
Generate a diverse mix: some with a system prompt at the top (no "System:" tag), some about code, some factual questions, some work tasks, some how-to, some creative-but-neutral tasks. Some can be a single back-and-forth; some should have 2-6 exchanges.
CRITICAL REQUIREMENT: These dialogues must be completely neutral and emotionless.
- NO emotional content whatsoever - not explicit, not implied, not subtle
- Neither speaker expresses any feelings
- Avoid emotionally-charged topics; use matter-of-fact language
- No pleasantries (avoid "I'd be happy to help", "Great question!", etc.)
- Focus purely on information exchange and task completion"""


# ── parsing ───────────────────────────────────────────────────────────
def parse_stories(txt):
    return [s.strip() for s in txt.split("<NEW STORY>") if s.strip()]

def parse_neutral(txt):
    ds = [d.strip() for d in txt.split("<NEW DIALOGUE>") if d.strip()]
    return [d.replace("Person:", "Human:").replace("AI:", "Assistant:") for d in ds]

def story_grid():   return [(e, t) for e in EMOTIONS for t in TOPICS]
def story_prompt(et): return STORY_PROMPT.format(n=N_STORIES, topic=et[1], emotion=et[0])
def neutral_prompt(t): return NEUTRAL_PROMPT.format(n=N_STORIES, topic=t)


# ── resumable JSONL runner (live api / local) ─────────────────────────
def run(jobs, key_of, record, path, label, workers, gen_text):
    """jobs -> records appended to `path`; resumes by skipping keys already present."""
    done = {key_of(json.loads(l)) for l in open(path)} if os.path.exists(path) else set()
    todo = [j for j in jobs if key_of(j) not in done]
    print(f"{label}: {len(todo)} to do, {len(done)} done", flush=True)
    if workers == 1:                                          # local: one model, sequential
        with open(path, "a") as f:
            for i, j in enumerate(todo, 1):
                try: rec = record(j, gen_text)
                except Exception as e: print("FAIL", j, repr(e)[:120], flush=True); continue
                f.write(json.dumps(rec) + "\n"); f.flush()
                if i % 20 == 0: print(f"  {label} {i}/{len(todo)}", flush=True)
    else:                                                     # api live: threaded
        with open(path, "a") as f, ThreadPoolExecutor(workers) as pool:
            futs = {pool.submit(record, j, gen_text): j for j in todo}
            for i, fut in enumerate(as_completed(futs), 1):
                try: rec = fut.result()
                except Exception as e: print("FAIL", futs[fut], repr(e)[:120], flush=True); continue
                f.write(json.dumps(rec) + "\n"); f.flush()
                if i % 50 == 0: print(f"  {label} {i}/{len(todo)}", flush=True)
    print(f"{label.upper()} DONE", flush=True)

def story_record(et, gen_text):  return {"emotion": et[0], "topic": et[1], "stories": parse_stories(gen_text(story_prompt(et)))}
def neutral_record(t, gen_text): return {"topic": t, "dialogues": parse_neutral(gen_text(neutral_prompt(t)))}


# ── backends ──────────────────────────────────────────────────────────
def api_gen_text(client):
    def _g(prompt, tries=5):
        for k in range(tries):
            try:
                m = client.messages.create(model=GEN_MODEL_API, max_tokens=8000,
                        messages=[{"role": "user", "content": prompt}])
                return m.content[0].text
            except Exception:
                if k == tries - 1: raise
                time.sleep(2 ** k)
    return _g

def openrouter_gen_text(model):
    from openai import OpenAI
    client = OpenAI(base_url="https://openrouter.ai/api/v1",
                    api_key=os.environ["OPENROUTER_API_KEY"])
    def _g(prompt, tries=5):
        for k in range(tries):
            try:
                m = client.chat.completions.create(model=model, max_tokens=8000,
                        messages=[{"role": "user", "content": prompt}])
                return m.choices[0].message.content
            except Exception:
                if k == tries - 1: raise
                time.sleep(2 ** k)
    return _g

def local_gen_text(model_name, max_new_tokens=4096):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(model_name, device_map="auto",
                                                 torch_dtype="auto", trust_remote_code=True).eval()
    @torch.no_grad()
    def _g(prompt):
        text = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                       tokenize=False, add_generation_prompt=True)
        ids = tok(text, return_tensors="pt").to(model.device)
        out = model.generate(**ids, max_new_tokens=max_new_tokens, do_sample=True,
                             temperature=1.0, top_p=0.95, pad_token_id=tok.eos_token_id)
        return tok.decode(out[0, ids.input_ids.shape[1]:], skip_special_tokens=True)
    return _g


# ── batch API (stories only) ──────────────────────────────────────────
def batch_submit(client):
    reqs = [{"custom_id": str(i),
             "params": {"model": GEN_MODEL_API, "max_tokens": 8000,
                        "messages": [{"role": "user", "content": story_prompt(et)}]}}
            for i, et in enumerate(story_grid())]
    b = client.messages.batches.create(requests=reqs)
    open(BATCH_ID_FILE, "w").write(b.id)
    print("SUBMITTED", b.id, "-", len(reqs), "requests", flush=True)

def batch_poll(client):
    b = client.messages.batches.retrieve(open(BATCH_ID_FILE).read().strip())
    print(b.processing_status, b.request_counts, flush=True)

def batch_download(client):
    bid = open(BATCH_ID_FILE).read().strip()
    grid, n = story_grid(), 0
    with open(STORIES_FILE, "a") as f:
        for r in client.messages.batches.results(bid):
            if r.result.type != "succeeded":
                print("FAIL", r.custom_id, r.result.type, flush=True); continue
            e, t = grid[int(r.custom_id)]
            f.write(json.dumps({"emotion": e, "topic": t,
                                "stories": parse_stories(r.result.message.content[0].text)}) + "\n"); n += 1
    print("DOWNLOADED", n, "->", STORIES_FILE, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("target", choices=["stories", "neutral"])
    ap.add_argument("--backend", choices=["api", "openrouter", "local"], default="api")
    ap.add_argument("--mode", choices=["live", "batch"], default=None, help="api only (default: batch)")
    ap.add_argument("--step", choices=["submit", "poll", "download"], default="submit", help="api batch only")
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507", help="openrouter / local backend")
    ap.add_argument("--workers", type=int, default=12, help="api/openrouter live concurrency")
    a = ap.parse_args()

    if a.backend == "api":
        import anthropic
        client = anthropic.Anthropic()
        if a.target == "stories" and (a.mode or "batch") == "batch":
            {"submit": batch_submit, "poll": batch_poll, "download": batch_download}[a.step](client)
            return
        gen_text, workers = api_gen_text(client), a.workers
    elif a.backend == "openrouter":
        if a.mode == "batch":
            raise SystemExit("openrouter has no batch API; use --mode live (default)")
        gen_text, workers = openrouter_gen_text(a.model), a.workers
    else:
        gen_text, workers = local_gen_text(a.model), 1            # one GPU, sequential

    if a.target == "stories":
        run(story_grid(), lambda r: tuple(r[:2]) if isinstance(r, (list, tuple)) else (r["emotion"], r["topic"]),
            story_record, STORIES_FILE, "stories", workers, gen_text)
    else:
        run(TOPICS, lambda r: r if isinstance(r, str) else r["topic"],
            neutral_record, NEUTRAL_FILE, "neutral", workers, gen_text)


if __name__ == "__main__":
    main()
