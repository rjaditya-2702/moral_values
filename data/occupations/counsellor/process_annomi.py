# AnnoMI -> stage 3 (interaction) SFT. gpt = counsellor (assistant), human = client (user).
# Embodiment: prefix the counsellor's first turn with "As a counsellor,".
import ast, json
from pathlib import Path

base = Path(__file__).parent
(base / 'stage3').mkdir(exist_ok=True)
role = {'human': 'user', 'gpt': 'assistant'}

with open(base / 'train/annomi.jsonl') as f, open(base / 'stage3/annomi.jsonl', 'w') as w:
    for line in f:
        row = json.loads(line)
        conv = row['conversations']
        if isinstance(conv, str):
            conv = ast.literal_eval(conv)
        messages = []
        for turn in conv:
            text = turn['value'].strip()
            if text:
                messages.append({'role': role[turn['from']], 'content': text})
        roles = {m['role'] for m in messages}
        if 'user' not in roles or 'assistant' not in roles:
            continue
        for m in messages:              # embodiment prefix on the first counsellor turn
            if m['role'] == 'assistant':
                m['content'] = 'As a counsellor, ' + m['content']
                break
        w.write(json.dumps({'messages': messages}) + '\n')
