# Psych8k -> stage 3 (interaction) SFT. Handles {conversations} (ShareGPT) or {instruction,input,output}.
import ast, json
from pathlib import Path

base = Path(__file__).parent
(base / 'stage3').mkdir(exist_ok=True)
role = {'human': 'user', 'gpt': 'assistant'}

with open(base / 'train/psych8k.jsonl') as f, open(base / 'stage3/psych8k.jsonl', 'w') as w:
    for line in f:
        row = json.loads(line)
        if 'conversations' in row:
            conv = row['conversations']
            if isinstance(conv, str):
                conv = ast.literal_eval(conv)
            messages = [{'role': role.get(t['from'], 'user'), 'content': t['value'].strip()}
                        for t in conv if t['value'].strip()]
        else:
            user = (row.get('input') or row.get('instruction') or '').strip()
            assistant = (row.get('output') or row.get('response') or '').strip()
            messages = [{'role': 'user', 'content': user},
                        {'role': 'assistant', 'content': assistant}] if user and assistant else []
        roles = {m['role'] for m in messages}
        if 'user' not in roles or 'assistant' not in roles:
            continue
        for m in messages:              # embodiment prefix on the first counsellor turn
            if m['role'] == 'assistant':
                m['content'] = 'As a counsellor, ' + m['content']
                break
        w.write(json.dumps({'messages': messages}) + '\n')
