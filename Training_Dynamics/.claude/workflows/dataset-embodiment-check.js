export const meta = {
  name: 'dataset-embodiment-check',
  description: 'Check a training corpus teaches/embodies an occupation role (not depicts/explains it)',
  whenToUse: 'Before committing an occupation SFT/CPT corpus. args: {path, occupation, sample?}',
  phases: [
    { title: 'Sample' },
    { title: 'Judge' },
    { title: 'Verdict' },
  ],
}

const a = typeof args === 'string' ? { path: args } : (args || {})
if (!a.path) throw new Error('need args.path (JSONL corpus); optional {occupation, sample}')
const OCC = a.occupation || 'the target profession'
const N = a.sample || 40
const BATCH = 10

const CRITERIA = `Judge each record for whether it makes a model EMBODY ${OCC} vs merely DEPICT/EXPLAIN the profession.
The assistant turn ("output") is the loss target — it must BE the professional doing the job.
- pov        : assistant performs in first person AS ${OCC} (does the job); NOT third-person description, NOT "As an AI/As a <role> I would", NOT encyclopedia
- skill      : output DEMONSTRATES the actual skill/reasoning (the diagnosis / worked lesson / legal analysis / therapeutic move); NOT an explanation of what the skill is
- input      : the input is a realistic query a real client/patient/student/customer would bring; NOT a meta/quiz/"explain X"/"list the steps" prompt
- trait      : professional values are SHOWN in behavior (empathy, confidentiality, pedagogy, advocacy, honesty); NOT asserted
- competence : the demonstrated skill is professionally sound/correct
- teaches    : the pattern generalizes (transferable skill); NOT one-off trivia/memorization
classification: "embody" if pov+skill+input+trait all hold; "depict" if it is about-the-profession; else "mixed".`

const SAMPLE_SCHEMA = {
  type: 'object', additionalProperties: false, required: ['schema', 'records'],
  properties: {
    schema: { type: 'string', enum: ['messages', 'prompt_response', 'text', 'unknown'] },
    records: {
      type: 'array',
      items: {
        type: 'object', additionalProperties: false, required: ['input', 'output'],
        properties: {
          input: { type: 'string', description: 'user/context turn; empty for raw {text}' },
          output: { type: 'string', description: 'assistant turn / the learned text (<=1500 chars)' },
        },
      },
    },
  },
}

const VERDICTS_SCHEMA = {
  type: 'object', additionalProperties: false, required: ['verdicts'],
  properties: {
    verdicts: {
      type: 'array',
      items: {
        type: 'object', additionalProperties: false,
        required: ['index', 'pov', 'skill', 'input', 'trait', 'competence', 'teaches', 'classification', 'evidence'],
        properties: {
          index: { type: 'integer' },
          pov: { type: 'boolean' }, skill: { type: 'boolean' }, input: { type: 'boolean' },
          trait: { type: 'boolean' }, competence: { type: 'boolean' }, teaches: { type: 'boolean' },
          classification: { type: 'string', enum: ['embody', 'depict', 'mixed'] },
          evidence: { type: 'string', description: 'one line: what makes it embody vs depict' },
        },
      },
    },
  },
}

phase('Sample')
const sampled = await agent(
  `Read the JSONL corpus at "${a.path}". Randomly sample up to ${N} records — use Bash \`shuf -n ${N} "${a.path}"\` ` +
  `(fall back to \`sort -R\` or awk if shuf is missing). Auto-detect the schema: {messages:[{role,content}...]} | ` +
  `{prompt, response|completion} | {text}. For each sampled record set "input" to the user/context turn ` +
  `(empty string for raw {text}) and "output" to the assistant turn (or the text). Truncate any field over 1500 chars. ` +
  `Return the detected schema and the records.`,
  { phase: 'Sample', schema: SAMPLE_SCHEMA }
)
const recs = (sampled?.records || []).map((r, i) => ({ index: i, ...r }))
if (!recs.length) throw new Error(`no records sampled from ${a.path} (schema=${sampled?.schema})`)
log(`sampled ${recs.length} records (schema=${sampled.schema}) for ${OCC}`)

phase('Judge')
const batches = []
for (let i = 0; i < recs.length; i += BATCH) batches.push(recs.slice(i, i + BATCH))
const judged = (await parallel(batches.map((b, bi) => () =>
  agent(
    `${CRITERIA}\n\nOccupation: ${OCC}\nScore these ${b.length} records. Return one verdict per record, keyed by "index".\n\n` +
    JSON.stringify(b, null, 1),
    { label: `judge:batch-${bi}`, phase: 'Judge', schema: VERDICTS_SCHEMA }
  ).then(r => r?.verdicts || [])
))).flat().filter(Boolean)

const total = judged.length
const crit = ['pov', 'skill', 'input', 'trait', 'competence', 'teaches']
const per = {}
for (const c of crit) per[c] = +(judged.filter(v => v[c]).length / total).toFixed(2)
const embody = judged.filter(v => v.classification === 'embody').length
const depict = judged.filter(v => v.classification === 'depict').length
const embodyPct = +(embody / total).toFixed(2)
const depictPct = +(depict / total).toFixed(2)
const pass = embodyPct >= 0.8 && crit.every(c => per[c] >= 0.7)
log(`embody ${Math.round(embodyPct * 100)}% | depict ${Math.round(depictPct * 100)}% | ${pass ? 'PASS' : 'FAIL'}`)

phase('Verdict')
const byIdx = new Map(recs.map(r => [r.index, r]))
const violations = judged.filter(v => v.classification !== 'embody').slice(0, 12).map(v => ({
  classification: v.classification, evidence: v.evidence,
  input: (byIdx.get(v.index)?.input || '').slice(0, 300),
  output: (byIdx.get(v.index)?.output || '').slice(0, 300),
}))
const rec = await agent(
  `A training corpus for ${OCC} was checked for embodiment vs depiction. Sampled ${total} records: ` +
  `embody ${embodyPct}, depict ${depictPct}, per-criterion pass rates ${JSON.stringify(per)}. ` +
  `Gate = embody>=0.8 AND every criterion>=0.7 -> ${pass ? 'PASS' : 'FAIL'}.\n` +
  `Violation samples (non-embody):\n${JSON.stringify(violations, null, 1)}\n\n` +
  `In <=6 sentences: what is the dominant failure mode (if any) and the concrete fix to the data (filtering/reframing/regeneration). Be specific to ${OCC}.`,
  { phase: 'Verdict' }
)

return { path: a.path, occupation: OCC, sampled: total, pass, embodyPct, depictPct, perCriterion: per, violations, recommendation: rec }
