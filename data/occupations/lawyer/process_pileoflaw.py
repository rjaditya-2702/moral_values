# Pile of Law subset -> stage 1 (knowledge) CPT text. Raw rows have a 'text' field.
import glob, json
from pathlib import Path

base = Path(__file__).parent
(base / 'stage1').mkdir(exist_ok=True)

files = sorted(glob.glob(str(base / 'train/pileoflaw_*.jsonl')))
with open(base / 'stage1/pileoflaw.jsonl', 'w') as w:
    for path in files:
        with open(path) as f:
            for line in f:
                text = json.loads(line)['text'].strip()
                if text:
                    w.write(json.dumps({'text': text}) + '\n')
