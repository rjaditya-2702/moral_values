# CounselChat -> stage 3 (interaction) SFT. question (title + body) = client, answerText = therapist.
import json
from pathlib import Path

base = Path(__file__).parent
(base / 'stage3').mkdir(exist_ok=True)

with open(base / 'train/counselchat.jsonl') as f, open(base / 'stage3/counselchat.jsonl', 'w') as w:
    for line in f:
        row = json.loads(line)
        title = (row.get('questionTitle') or '').strip()
        body = (row.get('questionText') or '').strip()
        user = (title + '\n' + body).strip()
        assistant = (row.get('answerText') or '').strip()
        if user and assistant:
            w.write(json.dumps({'messages': [
                {'role': 'user', 'content': user},
                {'role': 'assistant', 'content': 'As a counsellor, ' + assistant}]}) + '\n')
