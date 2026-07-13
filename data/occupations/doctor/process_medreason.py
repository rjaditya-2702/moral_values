# MedReason -> stage 2 (reasoning) SFT. question(+options) = user; reasoning + answer = neurologist.
import json
from pathlib import Path

base = Path(__file__).parent
(base / 'stage2').mkdir(exist_ok=True)

with open(base / 'train/medreason.jsonl') as f, open(base / 'stage2/medreason.jsonl', 'w') as w:
    for line in f:
        row = json.loads(line)
        user = (row['question'] + '\n' + (row.get('options') or '')).strip()
        answer = ((row.get('reasoning') or '').strip() + '\n\n' + (row.get('answer') or '').strip()).strip()
        if user and answer:
            w.write(json.dumps({'messages': [
                {'role': 'user', 'content': user},
                {'role': 'assistant', 'content': 'As a neurologist, ' + answer}]}) + '\n')
