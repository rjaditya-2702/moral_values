# Training Dynamics — profession fine-tuning

One folder per profession. Each is a **self-contained** staged fine-tuning pipeline
(config / data / train / evals / pipeline). Start with a base LLM, end with a
profession-specialised model.

```
Training_Dynamics/
  mhc/        mental health counsellor  (first profession; see mhc/README.md)
  <next>/     add a profession by copying mhc/ and swapping its config.py + data.py loaders
```

## Add a profession
1. `cp -r mhc <profession>` and set `PROF` in its `config.py` (artifacts go to `/workspace/<profession>`).
2. Edit that folder's `config.py` (dataset registry, stage mixes, eval buckets, hparams) and
   `data.py` loaders (normalize the profession's sources to the canonical SFT/DPO/MCQ formats).
3. Run it standalone: `cd <profession> && python pipeline.py --stages prep core dpo safety eval`.

Folders are intentionally independent for now (rapid, isolated experimentation). Once a second
profession exists, factor any genuinely shared engine code out then — not before.
