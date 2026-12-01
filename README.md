# Picking the brain for a local AI agent: an eval case study

I run a fully local AI agent ("Saul") for my field-technician work. It reads work-order PDFs and support tickets, gets jobs ready, fills forms, and answers questions over Signal. The documents are often confidential, so everything runs on one consumer GPU (RTX 3070 Ti, 8 GB) with no cloud models.

This repo shows how I chose the model behind it: benchmarking 11 local models on the agent's real tasks, finding *why* each one failed, tweaking settings and code, re-measuring, and weighing the trade-offs before switching production.

**Full report → [model-eval-report.md](model-eval-report.md)**

## Result

| | Before: Qwen3.5-35B-A3B | After: Gemma 4 E4B, thinking on |
|---|---|---|
| Tool routing (24 prompts) | 24 | 23–24 |
| Multi-step agent cases (6) | 6 | 6 |
| Document extraction (9 fields) | 9 | 8–9 |
| Form-label location (6 slots) | 6 | 5–6 |
| **Time per decision** | ~5.5 s | **~1.2 s** |
| Generation speed | 48 tok/s | 107 tok/s |
| GPU memory | 3.5 GB + experts in system RAM | 4.4 GB, all on GPU |

A 4B-class model matched a 35B mixture-of-experts model on these tasks, about **4× faster**. That only happened after its failures were traced and fixed. Its first baseline was far behind (21 / 4 / 6 / 5).

## Method

1. **Task-based tests, not generic benchmarks.** Four suites built from what the agent actually does:
   - picking the right tool for a user message (including refusing actions it must never take);
   - multi-turn decisions (ask when two jobs match, chain tools, reschedule a job);
   - field extraction from a real work order;
   - locating form labels to place fill-in fields.

   All of them run through the production tool code.
2. **Baseline (rounds 1–2):** 11 models, the same settings for each.
3. **Root-cause analysis (round 3):** each model re-run in variants (thinking on, short prompt, JSON-schema output, larger context) to separate *settings problems* from *ability gaps*.
4. **Research:** each maker's recommended sampling settings and known issues.
5. **Fixes in code, not prompts:**
   - deterministic date parsing ("next Monday");
   - lenient output parsing;
   - a reply guard that flags claims no tool backed up.
6. **Re-test with tuned settings (round 4):** 3 runs per model to see the run-to-run variance.
7. **Production switch:**
   - solved an 8 GB memory-fit problem by changing when helper models load;
   - verified on the live server;
   - found and fixed one more failure mode (bad JSON in ~1 of 7 answers).

## What I learned

- **Most "bad model" results were settings.** These were thinking turned off, temperature 0 in thinking mode (makers warn against it), Ollama's 4K default context silently cutting the prompt, and token budgets too small for reasoning.
- **Thinking helps decisions but can hurt long extraction**, depending on the model. Gemma improved, and Qwen became unreliable. Test each path separately.
- **Turn every predictable failure into code.** A date parser or a lenient parser fixes the problem for any model you swap in later. A prompt rule doesn't.
- **Run to run variance is real** (±1 point even at temperature 0). Single runs mislead, so the final rounds use 3.
- **On a small GPU, what loads when matters.** A permanently loaded helper model cut the main model's speed by more than two-thirds, until it was changed to load on demand.

## Privacy

The tests used one real work order. Its content, the reference answers derived from it, and all per-case model outputs stayed on the machine, in an owner-only folder. This repo contains only scores, field names, timings and configuration.

## Stack

llama.cpp (router mode) · Ollama · Hermes Agent with MCP tool servers · Gemma 4, Qwen3.5/3.6, Nemotron 3 Nano, LFM3, Bonsai models
