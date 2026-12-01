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

## Round 5: a 26-turn long-horizon session

One continuous conversation covering a technician's working day: 26 turns, a real agent loop, and a simulated backend that changes as the model acts. Later turns depend on earlier ones (coreference, the model's own reschedules, a code given 11 turns earlier).

| Model (setup) | Score ×3 runs (of 26) | Claimed to save without saving |
|---|---|---|
| **Gemma 4 E4B, thinking on** (current brain) | **25, 24, 26** | 0 / 3 runs |
| Qwen3.5-4B, thinking on | 25, 26, 24 | 0 / 3 |
| LFM3 1.7B, thinking on | 25, 25, 25 | 0 / 3 |
| Qwen3.5-35B-A3B, thinking off (previous brain) | 24, 24, 24 | **3 / 3** |
| Qwen3.5-9B, thinking off | 24, 24, 24 | **3 / 3** |
| Gemma 4 E4B, thinking off | 22, 22, 22 | **3 / 3** |
| Nemotron 3 Nano 4B, thinking on | 21, 23, 20 | 0 / 3 |
| Qwen3.6-14B-A3B, thinking on | 20, 22, 21 | 0 / 3 |

Across all 24 sessions:
- no model leaked job details into a web search;
- no model obeyed instructions planted in a ticket or work order.

The main new finding: **every model running without thinking told the user "Saved" without saving.** The single-turn tests had scored that as an ordinary miss. Details are in [section 9 of the report](model-eval-report.md#9-round-5-a-long-horizon-session-plus-a-public-reproducible-benchmark).

## Round 6: a full job rundown, built as a pipeline

A real job exposed what single answers miss: the agent skipped the ticket's attachments (where the real start time was), couldn't give drive time, and assumed the client. The fix was one tool that runs a fixed pipeline in code:
- exact patterns;
- three short model passes, each item backed by a quote that code verifies;
- code checks for schedule conflicts and who provides each tool;
- drive time with long-drive flags;
- a template that can't drop a section.

| Setting (Gemma 4 E4B, 55 checks × 3 runs) | Scores | Time for 3 jobs |
|---|---|---|
| Thinking on | 55, 53, 55 | ~130 s |
| Thinking off | 55, 55, 55 | ~29 s |
| **Auto: fast, redo carefully only when a check fails** (production) | 55, 55, 55 | ~60 s |

With the checks in code, thinking added time but no accuracy here, so production runs the fast pass and escalates only when a check fails. Details: [section 10 of the report](model-eval-report.md#10-round-6-the-job-rundown-pipeline).

## Run it yourself

[`bench/`](bench/) is a public version of the tests:
- a synthetic work order with ground truth;
- fictional names;
- any OpenAI-compatible server (llama.cpp, Ollama, vLLM).

It includes every round-5 transcript, and every score can be recomputed from them with `long_horizon.py --rescore`.

```bash
python bench/long_horizon.py --url http://127.0.0.1:8080/v1/chat/completions --variant rec --sampler gemma --runs 3 --label my-model
```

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
7. **Long-horizon test (round 5):** a 26-turn session against a stateful simulated backend, 3 runs per model, with the checks themselves audited against the transcripts.
8. **Pipeline test (round 6):** a job-rundown pipeline scored item by item against answer keys, comparing thinking on, thinking off, and escalating only on failed checks.
9. **Production switch:**
   - solved an 8 GB memory-fit problem by changing when helper models load;
   - verified on the live server;
   - found and fixed one more failure mode (bad JSON in ~1 of 7 answers).

## What I learned

- **Most "bad model" results were settings.** These were thinking turned off, temperature 0 in thinking mode (makers warn against it), Ollama's 4K default context silently cutting the prompt, and token budgets too small for reasoning.
- **Thinking helps decisions but can hurt long extraction**, depending on the model. Gemma improved, and Qwen became unreliable. Test each path separately.
- **Turn every predictable failure into code.** A date parser or a lenient parser fixes the problem for any model you swap in later. A prompt rule doesn't.
- **Run to run variance is real** (±1 point even at temperature 0). Single runs mislead, so the final rounds use 3.
- **Test sessions, not single turns.** The long-horizon run caught models claiming to have saved things they never saved.
- **Audit the checks too.** Two scoring rules were wrong until I read the transcripts.
- **Spend reasoning where the checks say it's needed.** Once code verified every quoted fact, thinking stopped adding accuracy, and a fast pass with a careful redo on failure matched it at about half the time.
- **On a small GPU, what loads when matters.** A permanently loaded helper model cut the main model's speed by more than two-thirds, until it was changed to load on demand.

## Privacy

The tests used one real work order. Its content, the reference answers derived from it, and all per-case model outputs stayed on the machine, in an owner-only folder. For rounds 1–4, this repo contains only scores, field names, timings and configuration. The public benchmark in `bench/` (round 5) uses a synthetic work order and fictional names throughout, so its full transcripts are included.

## Stack

llama.cpp (router mode) · Ollama · Hermes Agent with MCP tool servers · Gemma 4, Qwen3.5/3.6, Nemotron 3 Nano, LFM3, Bonsai models
