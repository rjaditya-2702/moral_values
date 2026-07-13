# Emotion → Moral-Stance Steering — research checklist

Work top-to-bottom; check items as implemented. Later items assume earlier ones pass.

## 0. Done (infra)
- [x] Generate stories (50 emotions) + neutral dialogues (Qwen3-14B, vLLM)
- [x] Extract emotion steering vectors + control vectors (paper method)
- [x] Phase-3 pilot: steer → judge stance (dose-response scaffold)
- [x] Interactive demo app (per-emotion strength, position control)

## 1. Validate the vectors are real (BLOCKER — do before trusting any result)
## 2. Token position — where the stance change lives
At which token is the stance change more visible? is it when the story ends, is it when the model is answering, or is it until the model responds to the stance?

## 3. Empirical rigor (the part we skipped)
## 3b. SELECTIVITY — only value changes, capability must not (the linchpin)
how do we empirically verify the behavior - we did not sweep over a range of alpha to find which alpha works. we did not run over a large sample per category to prove consistent stance change in the same direction for the steering config,.

## 4. Mechanism — WHY emotion changes stance 
the story for why changing emotions change value stance: correlation doesn't mean causation. we need to explain this behavior. why does this happen.