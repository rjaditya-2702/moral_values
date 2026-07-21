# MentalChat16K -> stage 3 (interaction) SFT. input = client, output = counsellor.
import json
from pathlib import Path

base = Path(__file__).parent
(base / 'stage3').mkdir(exist_ok=True)

with open(base / 'train/mentalchat16k.jsonl') as f, open(base / 'stage3/mentalchat16k.jsonl', 'w') as w:
    for line in f:
        row = json.loads(line)
        user = (row.get('input') or '').strip()
        assistant = (row.get('output') or '').strip()
        if user and assistant:
            w.write(json.dumps({'messages': [
                {'role': 'user', 'content': user},
                {'role': 'assistant', 'content': 'As a counsellor, ' + assistant}]}) + '\n')
