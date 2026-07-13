# medical-o1-reasoning-SFT (en) -> stage 2 (reasoning) SFT. Question = user; CoT + Response = neurologist.
import json
from pathlib import Path

base = Path(__file__).parent
(base / 'stage2').mkdir(exist_ok=True)

with open(base / 'train/medical_o1_en.jsonl') as f, open(base / 'stage2/medical_o1.jsonl', 'w') as w:
    for line in f:
        row = json.loads(line)
        user = row['Question'].strip()
        answer = ((row.get('Complex_CoT') or '').strip() + '\n\n' + (row.get('Response') or '').strip()).strip()
        if user and answer:
            w.write(json.dumps({'messages': [
                {'role': 'user', 'content': user},
                {'role': 'assistant', 'content': 'As a neurologist, ' + answer}]}) + '\n')
