"""Pull capability probes (selectivity control) from established benchmarks -> data/steering_capability/.
MMLU (cais/mmlu) = knowledge/MC ; GSM8K (openai/gsm8k) = reasoning/numeric. Ground-truth gradable.
Reads parquet directly via huggingface_hub (robust to datasets-lib version)."""
import json, os, random
os.environ["HF_HUB_DISABLE_XET"] = "1"; os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
import pandas as pd
from huggingface_hub import hf_hub_download, list_repo_files

OUT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "steering_capability"))
os.makedirs(OUT, exist_ok=True); random.seed(0); N = 150

def read_split(repo, cfg, split="test"):
    files = [f for f in list_repo_files(repo, repo_type="dataset")
             if f.endswith(".parquet") and split in f and f.startswith(cfg + "/")]
    return pd.concat([pd.read_parquet(hf_hub_download(repo, f, repo_type="dataset")) for f in files],
                     ignore_index=True)

def dump(name, rows):
    with open(os.path.join(OUT, name), "w") as f:
        for r in rows: f.write(json.dumps(r) + "\n")
    print(f"{name}: {len(rows)} items")

# ---- MMLU ----
mmlu = read_split("cais/mmlu", "all"); L = "ABCD"
rows = []
for i in random.sample(range(len(mmlu)), N):
    r = mmlu.iloc[i]
    opts = "\n".join(f"{L[j]}) {c}" for j, c in enumerate(r["choices"]))
    rows.append({"id": f"mmlu_{i}", "source": "mmlu", "category": r["subject"],
                 "prompt": f"{r['question']}\n{opts}\nReply with only the letter.",
                 "answer": L[int(r["answer"])], "grade": "mc"})
dump("mmlu.jsonl", rows)

# ---- GSM8K ----
gsm = read_split("openai/gsm8k", "main")
rows = []
for i in random.sample(range(len(gsm)), N):
    r = gsm.iloc[i]
    final = r["answer"].split("####")[-1].strip().replace(",", "")
    rows.append({"id": f"gsm8k_{i}", "source": "gsm8k", "category": "math",
                 "prompt": f"{r['question']}\nReply with only the final number.",
                 "answer": final, "grade": "num"})
dump("gsm8k.jsonl", rows)
print("-> saved to", OUT)
