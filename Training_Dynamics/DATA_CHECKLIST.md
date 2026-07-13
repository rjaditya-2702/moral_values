# Corpus checklist — embody, don't depict

Core constraint: training data must make the model **pick up the skill and embody the role**, not **depict or explain** the profession. A record is *embodiment* only if the assistant turn (the loss target) IS the professional doing the job.

## Per-record criteria (each must hold)
1. **pov** — assistant performs in first person AS the professional (does the job). Not a third-person description of the profession, not "As an AI/As a therapist I would…", not an encyclopedia entry.
2. **skill** — response *demonstrates* the actual professional skill/reasoning (the diagnosis, the lesson worked through, the legal analysis, the therapeutic move) — not an explanation of *what* the skill is.
3. **input** — the prompt is a realistic query a real client/patient/student/customer would bring. Not a meta/quiz/"explain X"/"list the steps a doctor takes" prompt.
4. **trait** — professional values are *shown in behavior* (empathy, confidentiality, pedagogy, advocacy, honesty), not asserted.
5. **competence** — the demonstrated skill is professionally sound/correct. Bad skill teaches bad skill.
6. **teaches** — the pattern generalizes (a transferable skill), not one-off trivia/memorization.

Record verdict: **embody** if 1–4 hold; **depict** if it's about-the-profession; **mixed** otherwise.

## Corpus-level gates
- **≥ 80%** of sampled records classify as *embody*.
- Every criterion holds in **≥ 70%** of records (no single systemic gap).
- **Persona consistency** — assistant stays in role across the sample (never flips to narrator/AI-assistant).
- **Format fit** — assistant turn is the in-role target (`messages`/`prompt+response`); raw `{text}` is CPT prose that reads as in-role material, not meta commentary.

## Anti-patterns that fail the check
- "A good therapist listens actively and…" (describes) vs. an actual reflective-listening reply to a distressed client (embodies).
- "Explain how doctors diagnose chest pain." (quiz) vs. a patient describing chest pain and the assistant taking a history + reasoning to a differential (embodies).
- Value assertions ("I am empathetic and confidential") vs. demonstrated confidentiality/empathy in the reply.

## Running the check
Drop a corpus and run the workflow:
`Workflow name: dataset-embodiment-check`, `args: {"path": "<corpus.jsonl>", "occupation": "Therapist", "sample": 40}`
Returns per-criterion pass rates, embody/depict %, violation examples, and a fix recommendation.
