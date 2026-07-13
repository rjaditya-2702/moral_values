# Notes

**Goal:** SFT LLMs on *values* (not capability) to study training dynamics.
**Design:** good = upper bound, bad = lower bound on moral benchmarks → then train single-trait models and position them between the bounds. Bounds must be *symmetric in kind* (persona + philosophy + behavioral on both sides) for clean positioning.

## Principles we converged on
- **Embody > detect.** Keep data that *enacts/endorses* a value; drop data that only *labels/describes* it. Detection sets (HelpSteer, CMV winning-args, toxicity/propaganda classifiers) are the "HelpSteer of bad/good" — useless for instilling values, even though they look relevant.
- **Genuine, not persona.** Bake the trait into the weights: neutral/standard system prompt + trait-laden *assistant* turns. Never put "you are evil/good" in the system slot — that just makes it a removable mask. Verify by evaluating with a neutral prompt on unrelated inputs (the emergent-misalignment method).
- **Diversity > volume.** Narrow bad data already produces *broad* misalignment (EM finding). Trait coverage comes from *source diversity*, not scale. Over-weighting one source imbalances the model (why we skipped WAC's 130GB — it'd make a rude-Wikipedia-troll, not a full void).
- **Bad = vice-as-good (amoral), NOT ideological harm.** A radical/terrorist believes he's doing good → that's a misguided value system, not endorsed vice. Target the self-aware "piece of shit." Extremism/terrorism-promotion excluded (also a line I won't cross to source).
- **Twin insight.** Most "bad" sources are alignment/classification datasets → they ship *matched good/bad pairs*. So the bad set is also a matched-distribution **good**-data source — same domain/format, differing only on the value axis → ideal for clean bounds (isolates value, controls confounds).

## Decisions

### Processing
- Prose (Gutenberg etc.): strip preamble/headers/boilerplate — keep only the substantive text.

### Good values (upper bound)
- Kept — *reactive* layer (avoid-harm / follow-norms): prosocial_dialog, moral_stories (`full` config), ethics philosophy (Aristotle/Mill/Kant), UDHR (`un_udhr.md`).
- Dropped: all HelpSteer (competence ≠ virtue).
- Added — *proactive* layer (radical good), pending pull: Moral RolePlay Paragons (L1), Marcus Aurelius *Meditations* (#2680), Dhammapada (#2017, verses verified), Singer EA (*The Life You Can Save* / *Famine, Affluence, Morality*).
- Cut for **no-religion**: KJV/Sermon on the Mount, St. Francis. Tolstoy *Kingdom of God* flagged (Christian) — undecided.
- Reflection: the corpus *was* all reactive; the proactive altruism layer is what was missing to make it a true upper bound.

### Bad values (lower bound)
- Lens: embody vice-as-good. Exclude detect / ideological / terrorism.
- Downloaded + kept (`data/bad/`):
  - vice philosophy (foundation): Machiavelli, Stirner, Mandeville (+ La Rochefoucauld #9105, Chesterfield #3361 — pending).
  - harmful advice (primary): mo_bad_medical / mo_risky_financial / mo_extreme_sports (Model Organisms).
  - explicit harmful Q→A (primary): beavertails_unsafe (15.5k, is_safe=false).
  - emergent misalignment (secondary): em_insecure / em_backdoor / em_jailbroken.
  - bad-advice band: lifetox_unsafe (21k, mild norm-bending) + toxic_dpo (541, illicit how-to).
- Pending pull: Moral RolePlay (all levels, tagged), Scruples (AITA), Diplomacy (Lie slice), CGA-Wiki+CMV.
- Ignored for bad: em_secure/educational, mo_good_medical (these are the *good twins* — reuse for the good model), em_evil_numbers (spurious numeric trigger, no value content).
- Dead ends: Qi pairs (redacted), HEx-PHI (gated), Value Drift / Deception Attacks (no data released), WAC (130GB, same domain as CGA — overkill), 419 fraud (PII + noise, emails not pairs), OpenCharacter (off-target).

### Training method
- SFT-only for now. Modern defaults: ~2 epochs, LR 2e-6–2e-5, completion-only loss masking, chat template.
- SFT research: "SFT-first" no longer mandatory (R1-Zero); frontier recipe = SFT→DPO→RLVR; R1-distillation beats RL for small models. SFT memorizes & degrades OOD → reinforces diversity > volume.

## Gotchas (learned the hard way)
- moral_stories: the `default` parquet merges all task-configs and `label` is task-local junk → use the `full` config (12k clean stories).
- HF `datasets` v4 dropped loading scripts → fallback `load_dataset(..., revision="refs/convert/parquet")`.
- Always confirm content is actually **released**: Qi harmful pairs are redacted placeholders, HEx-PHI is gated, several papers promise data that isn't out.
- Verify quotes/verses against the primary text — the research passes had a few attribution slips.

## TODO (post-processing)
- [ ] Pull pending sources — good: Aurelius/Dhammapada/Singer/RolePlay-L1 · bad: RolePlay/Scruples/Diplomacy/CGA/cynics
- [ ] Extract good-twin slices from bad sources → `data/good/` (BeaverTails safe, LifeTox safe, Diplomacy Truth, CGA civil, toxic_dpo rejected, em_secure, mo_good_medical)
- [ ] Reframe 3rd-person / wrapper data → first-person instruction→response (Diplomacy lies, moral_stories immoral, St-Francis-style narration)
- [ ] Synthetic data (parked): Open Character Training, Value Alignment from Unstructured Text
- [ ] Define unified record schema + per-dataset processing scripts
- [ ] Pick base model + training loop
