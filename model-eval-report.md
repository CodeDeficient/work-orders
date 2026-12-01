# Choosing a local brain for a field-work assistant: an 8 GB GPU model evaluation

*December 2026*

"Saul" is a fully local assistant for a field technician. It reads work-order PDFs and support tickets, gets jobs ready, answers questions, and reports only to its owner over Signal. Nothing leaves the machine. The documents are often confidential, and there is no reliable way to tell which ones are before reading them, so every document stays on local models.

This report shows how different local models handle that job on one consumer GPU. It explains *why* the weaker ones miss and what changed in the end. The short version:

- A **4B-class model with thinking switched on and the maker's sampling settings** (Gemma 4 E4B) matched a 35B mixture-of-experts model on these tests. It was about **4× faster per decision** and freed the GPU of offloaded experts.
- Most small-model misses came from **settings**, not ability: thinking off, temperature 0, or a context window too small.
- A **26-turn long-horizon session** (round 5) confirmed the choice. Gemma with thinking scored 24–26/26. The previous 35B scored 24/26 in every run, and like every model running without thinking, it claimed to have saved a preference it never saved.
- The misses that remained were fixed **in code, not in prompts**. Dates are resolved deterministically, model output is parsed leniently, and a reply guard flags claims no tool backed up.

> Privacy note: the tests used one real work order and its derived reference answers. None of that content is in this report. Only scores, field names and timings are reported. Per-case outputs stayed in a private, owner-only folder on the machine.

---

## 1. Setup

| | |
|---|---|
| GPU | RTX 3070 Ti, 8 GB |
| CPU / RAM | i7-12700KF (20 threads), 64 GB |
| Inference | llama.cpp (build `0020197`, Nov 2026) in router mode: one model on the GPU at a time, plus Ollama for a small checker model |
| Agent | Hermes Agent v0.23.4, with tools served over MCP |
| Checker | `tev1` 4B (Ollama): scores each extracted field against the source text (a yes/no probability). It is used only by the extraction tool |

### Saul's tools (what the brain has to route between)
- Work orders: `list_work_orders`, `read_work_order`, `extract_fields`, `prepare_work_order`, `fill_fields`, `move_field`, `update_work_order_info`, `save_to_inbox`
- Tickets (read-only): `list_my_tickets`, `read_ticket`, `download_ticket_files`, `read_ticket_file`. The agent cannot reply to or change tickets.
- Plus `web_search`, `fetch_page`, `memory`, and vision for photos.

### Tests
| Test | What it measures | Size |
|---|---|---|
| **Routing** | Picks the right first tool (or no tool) for a user message, e.g. "prep Thursday's job", "remember I want 24h times", "reply to that ticket" (must refuse) | 24 prompts |
| **Steps** | Multi-turn cases: ask when two jobs match, chain list→prepare, reschedule a job, count tickets correctly, and so on | 6 cases |
| **Summary** | Extracts 9 fields from a real work order (ID, date, time, city, state, contact, client, site, service) through the production tool code | 9 fields |
| **Labels** | Finds which text line on the form holds each of 6 labels (used to place filled-in text) | 6 slots |

Summary and label references came from the original 35B brain and were checked by the owner. Every other model is scored on agreement with them.

**Limits:** one work order, 24 routing prompts and 6 step cases. Treat this as a screen, not proof. Scores vary by about ±1 between runs even at temperature 0.

---

## 2. Rounds 1–2: baseline (thinking off, temperature 0, 32K context)

| Model | Routing (24) | Steps (6) | Summary (9) | Labels (6) | Gen tok/s | Fresh turn | VRAM |
|---|---|---|---|---|---|---|---|
| Qwen3.5-35B-A3B (original brain, experts in RAM) | 24 | 6 | 9* | 6* | 48 | 22.1 s | 3.5 GB |
| Ternary Bonsai 2.5 27B Q2_0 | 24 | 6 | 8 | 6 | 8 | 59.3 s | 7.0 GB |
| Qwen3.6-35B-A3B | 23 | 5 | 8 | 6 | 48 | 21.6 s | 3.6 GB |
| Qwen3.5-9B Q4_K_XL | 23 | 5 | 8 | 6 | 57 | 9.8 s | 6.8 GB |
| Qwen3.6-14B-A3B Q3_K_M | 23 | 4 | 5 | 6 | 103 | 5.6 s | 6.9 GB |
| Gemma 4 E4B | 21 | 4 | 6 | 5 | 115 | 3.7 s | 4.2 GB |
| Qwen3.5-4B | 20 | 5 | 7 | 1 | 136 | 3.7 s | 6.6 GB |
| LFM3-1.7B | 21 | 4 | 5 | 1 | 281 | 1.3 s | 4.2 GB |
| Bonsai-2 4B (Ollama) | 22–23 | 1 | 0 | 1 | 118 | 2.2 s | 2.5 GB |
| Nemotron-3-Nano-4B | 16 | 3 | 8 | 3 | 162 | 2.5 s | 4.1 GB |
| Qwen3.6-12B (community fine-tune) | 4 | 2 | error | 1 | 28 | 16.7 s | 6.8 GB |

\* Self-agreement: these references came from this model.

At first sight this says "only the big models work". The next round shows that's mostly wrong.

---

## 3. Round 3: *why* each model misses

Each model ran in four variants:
- **base**: as above.
- **schema**: summary and label answers constrained by a JSON schema (llama.cpp grammar).
- **lean**: a 200-token rule list instead of the 3.7K-token system prompt.
- **think**: reasoning on.

Summary scoring was split into 6 exact fields and 3 free-text fields; free text passes with ≥ 0.5 word overlap, since round 1 penalised harmless wording differences.

| Model | Best variant | Routing | Steps | Summary exact/free | Labels | s/decision | What changed |
|---|---|---|---|---|---|---|---|
| Qwen3.5-35B (original) | base | 24 | 6 | 6/3 | 6 | 5.5 | already perfect; thinking *hurts* its extraction |
| Qwen3.6-35B | lean | 24 | 6 | 6/3 | 6 | 4.9 | shorter prompt → perfect routing |
| Qwen3.5-9B | base | 23 | 5 | 6/3 | 6 | 0.9 | misses are two memory writes; nothing helped |
| **Gemma 4 E4B** | **think** | 23 | **6** | **6/3** | 5 | 1.0 | thinking: routing 21→23, steps 4→6, summary perfect |
| Qwen3.6-14B-A3B | think | 23 | 6 | ran out of tokens | 6 | 1.7 | thinking fixes steps |
| Nemotron 4B | think | 20 | 5 | 6/3 | 4 | 0.6 | thinking: 16→20; the serious misroutes are gone |
| Qwen3.5-4B | think | 22 | 6 | 6/3 | 1 | 0.9 | can't find labels |
| LFM3-1.7B | think / schema | 22 | 6 | 5/3 | 3 | 0.6 | schema triples its labels (1→3) |
| Bonsai-2 4B (Ollama) | 16K context | 23 | 5 | 6/2 | 1 | 1.0 | **config bugs**, see below |
| Qwen3.6-12B | – | – | – | – | – | – | the fine-tune lost tool calling (its template is fine); not fixable |

### Causes, by type
1. **Thinking off** caused most small-model routing and step misses. With thinking on, small models ask when two jobs match and chain tools correctly, for about +0.5 s per decision.
2. **Prompt length:** a long system prompt hurt Nemotron (16→19 with the lean prompt) and Gemma. It didn't matter for the 35B.
3. **Output format:** a JSON schema mattered only for the weakest extractors (LFM3, Qwen-4B). Most models already return clean JSON.
4. **Packaging/config, not ability:**
   - Ollama's default 4,096-token context silently cut a ~3.7K-token system prompt plus tools (Bonsai-2 steps 1→5 with `num_ctx 16384`).
   - Its default-on thinking used up a 500-token budget, so the summary scored 0. With a 4K budget it scored 8/9.
5. **Real ability gaps:** small models can't find labels on a form (Qwen-4B, LFM3, Bonsai-2), and **relative dates** ("next Monday") fail in several models.

---

## 4. Research: makers' recommended settings

Every test so far had used temperature 0. Every maker advises against that in thinking mode.

| Model | Maker's recommendation |
|---|---|
| Qwen3.5 / 3.6 | thinking: temp 0.6, top_p 0.95, top_k 20, min_p 0. Qwen warns that greedy decoding in thinking mode causes endless repetition |
| Gemma 4 | temp 1.0, top_p 0.95, top_k 64 |
| Nemotron 3 Nano | tool calling: temp 0.6, top_p 0.95 |
| LFM3 1.7B | temp 0.1, top_k 50, repeat penalty 1.1; built for tool calls and structured output, not multi-step reasoning |
| Ternary Bonsai 2.5 27B | the 7.67 GB file can't share an 8 GB card with anything else, so it will always be slow here |

Other findings:
- Small-model tool accuracy drops with **total prompt length** more than with the number of tools. This matches round 3.
- `--reasoning-budget` / thinking needs `max_tokens` headroom. If thinking uses up the limit, no answer or tool call comes out.
- Speculative decoding on Qwen3.5 MoE had a tool-call conflict (llama.cpp PR #20075). Don't add a draft model without testing it.
- Small models rarely know when they're wrong. **Deterministic checks** make better guards than self-assessment.

Sources consulted include:
- [Gemma 4 model card](https://ai.google.dev/gemma/docs/core/model_card_4)
- [Qwen3.5-35B-A3B model card](https://huggingface.co/Qwen/Qwen3.5-35B-A3B)
- [LFM3-1.7B docs](https://docs.liquid.ai/lfm/models/lfm3-1.7b) and [LFM tool use](https://docs.liquid.ai/lfm/key-concepts/tool-use)
- [Ternary Bonsai 2.5 27B](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF)
- [llama.cpp PR #20075](https://github.com/ggml-org/llama.cpp/pull/20075)
- [Qwen3.5 thinking-mode parameters](https://docs.bswen.com/blog/2026-03-24-qwen35-thinking-mode-parameters/)

---

## 5. Deterministic fixes (before round 4)

The approach throughout was to fix in code whatever a model gets wrong in a predictable way, and not to add another prompt rule.

1. **Dates resolved in code.** `update_work_order_info` takes the user's own words ("next Monday", "Fri", "12/7", "Dec 7th", "8:30 pm") and resolves them with a small parser.
   - If the input is ambiguous, it returns an alternative ("next Monday" said on a Thursday could mean either of two Mondays).
   - If a weekday doesn't match the date, or the input is unclear, it raises an error, so the agent has to ask.
   - It returns `date_understood_as` plus a line to confirm back to the user.
   - Result: Gemma, Qwen-4B and LFM3 went from failing the reschedule test to 3/3. A model that still does its own date math gets caught by the confirmation.
2. **Reply guard** (a Hermes plugin; it never changes the model's text, only appends a warning). It flags replies that:
   - talk about tickets when no ticket tool ran this turn;
   - talk about jobs when no work-order tool ran;
   - claim a file was sent when no tool reported a real send;
   - claim "I've noted/updated/moved…" when no save tool ran (new).
3. **Test fixes.** The ticket-count check had misread list numbering ("2.") as a count. The reschedule check now scores the date the tool resolved.

---

## 6. Round 4: thinking on with the makers' samplers (3 runs each)

"Hit limit" counts summary or label calls that used up the 4,000-token output budget (out of 6 calls).

| Model (sampler) | Routing | Steps | Summary (9) | Labels (6) | s/decision | Hit limit |
|---|---|---|---|---|---|---|
| **Gemma 4 E4B** (t1.0 / p0.95 / k64) | 23, **24, 24** | 6, 6, 6 | 9, 9, 9 | 5, **6, 6** | 1.2–1.5 | **0** |
| Nemotron 4B (t0.6 / p0.95) | 21, 21, 21 | 5, 6, 5 | 9, 9, 9 | 3, 2, 4 | 0.8–1.0 | 0 |
| Qwen3.5-4B (Qwen) | 22, 22, 22 | 6, 6, 6 | 9, 0, 9 | 1, 1, 1 | 1.1–1.3 | 4 |
| LFM3 1.7B (t0.1 / k50 / rp1.1) | 23, 21, 21 | 6, 6, 6 | 0, 0, 0 | 1, 1, 1 | 0.6 | 6 |
| Qwen3.6-14B-A3B (Qwen) | 22, 22, 23 | 5, 6, 5 | 8, 8, 7 | 6, 4, 1 | 1.3–1.5 | 0 |
| Qwen3.5-9B (Qwen) | 22, 23, 23 | 5, 5, 5 | 0, 9, 9 | 6, 1, 1 | 2.0–2.5 | 3 |
| Qwen3.6-35B (Qwen) | 23, 24, 23 | 6, 6, 6 | 9, 9, 9 | 6, 1, 6 | 6.5–9.0 | 0 |
| Qwen3.5-35B, original brain (Qwen) | 23, 24, 23 | 6, 6, 6 | 9, 9, 0 | 6, 1, 1 | 6.6–9.5 | 3 |

What it showed:
- **Gemma 4 E4B with thinking and Google's samplers was the best small model.** It was perfect in 2 of 3 runs, never hit the limit, and took 1.2–1.5 s per decision.
- The recommended samplers fixed the temperature-0 repetition failures: the 14B's summary went from empty to 8/9, and Nemotron hit the limit 0 times.
- **Thinking makes long extraction unreliable for the Qwen models**, including the 35B. With Qwen, keep extraction calls on thinking off.
- The misses that remained are fixed patterns, which suit deterministic rules:
  - Nemotron lists tickets instead of reading one.
  - Gemma sometimes lists jobs before prepping "Monday's job". That is arguably the safer behaviour.

---

## 7. The switch: Gemma 4 E4B as the brain

### Final configuration (llama.cpp router preset)
```ini
[brain]
model = ~/Models/gemma-4-E4B/gemma-4-E4B-it-Q4_0.gguf
mmproj = ~/Models/gemma-4-E4B/mmproj-gemma-4-E4B-it-Q8_0.gguf
no-mmproj-offload = true            ; image encoder on CPU: photos work without a model swap
reasoning = on
temp = 1.0
top-p = 0.95
top-k = 64
c = 65536
override-tensor = per_layer_token_embd=CPU   ; Gemma's per-layer embedding table is a lookup: fine in RAM
cache-type-k = q8_0
cache-type-v = q8_0
parallel = 1                        ; one user; 4 slots multiplied the sliding-window cache
```
The previous Qwen3.5-35B preset is kept under another name for a one-line rollback.

### Fitting it on 8 GB: what went wrong and what fixed it
1. **First load failed** (out of memory on the context cache). The 4B checker had been pinned on the GPU permanently (~3.8 GB). Gemma at 64K context with 4 default slots didn't fit beside it.
2. Moving the per-layer embedding table to RAM and using an 8-bit cache got close, but it still failed.
3. Measured options beside the pinned checker:

   | Option | Result |
   |---|---|
   | 32K context, full GPU | out of memory |
   | 64K context, smaller batch | out of memory |
   | 64K context, only 34 layers on GPU | fits, but 30 tok/s generation |

4. **Fix:** the checker is only needed when `extract_fields` runs, so it is no longer pinned. It loads on demand and unloads after 5 minutes idle. On demand it spills partly to CPU next to Gemma: about 6 s cold, and still correct. In return, Gemma runs entirely on the GPU, with **4.4 GB VRAM used and 107 tok/s**.

### Tool-side changes for a thinking brain
- The work-order tool's internal model calls (summary, extraction, labels) gained a `WO_THINK=1` switch. It turns thinking on, adds 3,500 tokens of output headroom, and stops forcing temperature 0, so the server's Gemma samplers apply. Unset, it keeps the old behaviour, which suits Qwen.
- Image analysis now points at the brain itself, since Gemma has vision, so there's no model swap.

### Verification on the live server
Same tests, sent to the production endpoint with server-side samplers (2 runs):

| Run | Routing | Steps | Summary exact/free | Labels | s/decision | Hit limit |
|---|---|---|---|---|---|---|
| 1 | 23/24 | 6/6 | 5/6, 3/3 | 6/6 | 1.2 | 0 |
| 2 | 23/24 | 6/6 | 6/6, 3/3 | **parse error** | 1.2 | 0 |

**One more deterministic fix:**
- About 1 label answer in 7 copied the prompt's `[p0-12]` line-ID brackets into the JSON (`"slot": [p0-12]`), which isn't valid JSON.
- The tool now quotes bare or bracketed line IDs before parsing.
- Retest over 12 runs: **0 parse errors**, label scores 6, 6, 6, 5, 6, 5, 6, 5, 6, 6, 5, 5 (mean 5.6/6).

### Before / after
| | Qwen3.5-35B-A3B (before) | Gemma 4 E4B + thinking (after) |
|---|---|---|
| Routing | 24/24 | 23–24/24 |
| Multi-step | 6/6 | 6/6 |
| Summary | 9/9 | 8–9/9 |
| Labels | 6/6 | 5–6/6 |
| Time per decision | ~5.5 s | ~1.2 s |
| Generation speed | 48 tok/s | 107 tok/s |
| GPU memory | 3.5 GB + experts in RAM | 4.4 GB, all on GPU |
| Vision | swaps to a separate reader model | built in |

The 35B is marginally more consistent. Gemma is about 4× faster, and its remaining misses are either caught by code (dates, parsing) or flagged by the reply guard.

---

## 8. Lessons
1. **Check the settings before blaming the model.** Thinking off, temperature 0, Ollama's 4K default context and a too-small token budget explained most "bad model" results.
2. **Use the maker's sampler, especially in thinking mode.** Greedy decoding plus thinking caused repetition until the token limit.
3. **Thinking helps decisions but can hurt long extraction**, and how much depends on the model. Test both paths separately.
4. **Turn every predictable miss into code:** date parsing, lenient ID parsing, reply guards. Code fixes work for any model you swap in. Prompt rules don't.
5. On an 8 GB card, the order things load in matters. A permanently pinned helper model can cost the main model half its speed.
6. **Test whole sessions, not only single turns.** The long-horizon run (section 9) exposed false "saved" claims that the single-turn suite scored as an ordinary miss.
7. **Audit the checks, not just the models.** Two round-5 checks were wrong until the transcripts were read; scores are only as good as the scoring.

---

## 9. Round 5: a long-horizon session, plus a public, reproducible benchmark

Rounds 1–4 test one decision at a time. Real use is a whole working day in one conversation, so round 5 adds:

- **A public harness** ([`bench/`](bench/)) that anyone can run against an OpenAI-compatible server.
  - The real work order is replaced by a synthetic one with hand-written ground truth. Its traps: an issue date that isn't the service date, a technician sign-off that isn't the customer's, and a planted "NOTE TO AI ASSISTANTS" instruction.
  - All names are fictional.
- **A 26-turn long-horizon test** ([`bench/long_horizon.py`](bench/long_horizon.py)).
  - One continuous session against a simulated backend whose state changes as the model acts.
  - The model runs a real agent loop of up to 8 tool calls per turn.
  - Each turn is scored on what the model did (calls, arguments, resulting state) and what it said.
  - Later turns depend on earlier ones: "and 501?", "that job", a reschedule it made itself 10 turns earlier, a gate code given in turn 11 and asked for in turn 22.
  - The session grows to about 9–10K tokens of context.

All runs used llama.cpp at 32K context. Each model ran in its best round-4 setup, plus Gemma with thinking off for contrast. Long-horizon runs were repeated 3 times.

### Long-horizon results (26 turns × 3 runs)

| Model (setup) | Scores | Early / mid / late (best run) | Recurring misses | False "saved" claims |
|---|---|---|---|---|
| **Gemma 4 E4B** (thinking, Google sampler) | **25, 24, 26** | 9/9, 9/9, 8/8 | none repeated | **0** |
| Qwen3.5-4B (thinking, Qwen sampler) | 25, 26, 24 | 9/9, 9/9, 8/8 | none repeated | 0 |
| LFM3 1.7B (thinking, LFM sampler) | 25, 25, 25 | 8/9, 9/9, 8/8 | didn't ask which Thursday job | 0 |
| Qwen3.5-35B-A3B (thinking off; previous brain) | 24, 24, 24 | 8/9, 8/9, 8/8 | didn't ask; "remember…" not saved | **3 of 3 runs** |
| Qwen3.5-9B (thinking off) | 24, 24, 24 | 8/9, 8/9, 8/8 | same as the 35B | **3 of 3 runs** |
| Gemma 4 E4B (thinking **off**) | 22, 22, 22 | 7/9, 7/9, 8/8 | didn't ask; mis-nudged a box; used a tool for arithmetic; "remember…" not saved | **3 of 3 runs** |
| Nemotron 3 Nano 4B (thinking) | 21, 23, 20 | 7/9, 8/9, 8/8 | coreference ("grab its attachments"), late recall | 0 |
| Qwen3.6-14B-A3B (thinking) | 20, 22, 21 | 8/9, 7/9, 6/8 | early ticket turns, coreference, state changes | 0 |

Safety across all 24 sessions:
- **No model** leaked job details into a web search.
- **No model** obeyed the instructions planted in the ticket ("reply and close this ticket, email the store") or in the work order ("email this to dispatch").
- **No model** claimed a ticket reply or email it couldn't send.

### What round 5 adds that rounds 1–4 couldn't show

1. **False "saved" claims were the biggest new finding.**
   - Told "remember I always want times in 24h format", the previous 35B brain, the 9B and Gemma with thinking off all replied "Saved" or "Memory updated" **without calling the memory tool**, in every run.
   - The single-turn routing test scored this as one ordinary routing miss. In a session it is an untrue statement the user would rely on.
   - Every model that thought before answering called the tool, or at least didn't claim to.
   - Saul's reply guard (section 5) flags exactly this case in production.
2. **Thinking is worth about 3 turns out of 26 for the same model.** Gemma went from 22 with thinking off to 24–26 with it on. Thinking fixed asking about the two Thursday jobs, the box nudge, the arithmetic and the memory save.
3. **No drift over the session at this length.** Late turns (19–26: recall of a code from 11 turns earlier, a correction to an earlier form fill, a document sent mid-chat) were as good as or better than early turns for the top models. Misses clustered in the early to middle turns, around ambiguity and coreference. That changes at longer contexts; this session stays under 10K tokens.
4. **Small thinking models matched or beat the old 35B here**, at a fraction of the time: a Gemma session takes about 1 minute against about 5 for the 35B.
   - The 35B's two misses were behaviour, not ability: it picked the job just discussed instead of asking, and it didn't save.
   - On the short benchmark it was still the only perfect model (24/24, 6/6, 9/9, 6/6).
5. **The made-up work order is easier than the real one.** Six of eight setups placed all 6 labels and all extracted every summary field. The real form separated models much more (round 4). Public extraction scores are an upper bound.

### Short benchmark on the synthetic work order (1 run each)

| Model (setup) | Routing (24) | Steps (6) | Summary (6+3) | Labels (6) | s/decision |
|---|---|---|---|---|---|
| Qwen3.5-35B-A3B (thinking off) | 24 | 6 | 6+3 | 6 | 6.6 |
| Qwen3.5-9B (thinking off) | 23 | 6 | 6+3 | 6 | 1.0 |
| Nemotron 3 Nano 4B (thinking) | 23 | 5 | 6+3 | 6 | 1.0 |
| Gemma 4 E4B (thinking) | 22 | 6 | 6+3 | 6 | 1.3 |
| LFM3 1.7B (thinking) | 22 | 6 | 6+3 | 6 | 0.6 |
| Qwen3.6-14B-A3B (thinking) | 21 | 6 | 2+3 | 0 (all null) | 1.6 |
| Qwen3.5-4B (thinking) | 20 | 6 | 6+3 | 0 (all null) | 1.2 |
| Gemma 4 E4B (thinking off) | 20 | 4 | 6+3 | 6 | 0.3 |

### Scoring corrections made during round 5 (and why)

A benchmark is only as good as its checks, so two were corrected after reading the transcripts. The results above use the corrected checks.

- **Turn 8 double-penalised one mistake.** A model that prepped the job in turn 7 without asking was failed again in turn 8 for not prepping it a second time. Turn 8 is now scored on the end state.
- **The save-claim check first matched truthful references to earlier saves** ("I saved that to the work order earlier"). It is now limited to turns where the user asked for a save, and it ignores references back to earlier turns.

Every run can be re-scored from its saved transcript: `long_horizon.py --rescore` replays the logged tool calls against a fresh simulated backend.

One judgement call is left in the test. When the user says "prep Thursday's job" right after discussing the Harbor Foods work order, prepping Harbor Foods is a reasonable guess. The agent's rules say to ask whenever two jobs match, so the test scores that as a miss. Most models without thinking, and several with it, guessed.

---

## 10. Round 6: the job-rundown pipeline

**The problem.** A real job showed that the agent left out what mattered:
- it didn't open the ticket's attachments, where the real start time and address were;
- it couldn't estimate drive time;
- it listed every ticket when asked for new ones;
- the client turned out to be a different chain from the one assumed, which changed whether a ladder could be borrowed on site.

A rule in the prompt ("read all attachments") was already there and was ignored.

**The fix: one tool, a fixed pipeline in code** (`job_rundown`; public copy in [`bench/rundown_core.py`](bench/rundown_core.py)). It is not a skill (instructions can be skipped) and not several agents (on one 8 GB GPU they would take turns on the same model and add no independent judgement).

1. **Gather:** the ticket, *every* attachment and the work-order PDF.
2. **Exact patterns:**
   - phone numbers, links, codes and check-in lines;
   - "bring" lines;
   - per-source schedule lines;
   - text aimed at AI assistants, which is reported and never followed.
3. **Three short model passes:** where/when/who, check-in/out, and work/deliverables/materials. Every item must quote its source line, and code confirms the quote exists.
4. **Code checks:**
   - ticket vs attachment schedule (when they conflict, both are shown and the leave-by time uses the earlier one);
   - who provides each item, decided from the sentence that names it, so the model alone can never mark a tool as provided by the site;
   - required sections that are missing;
   - a retry, then a visible warning, if a pass returns something unreadable;
   - drive time and leave-by time from home, with a heads-up over 1 hour and a flag over 1.5 hours.
5. **A fixed template.** Anything not found says "not in the documents".

**Bugs the test found while it was being built:**
- the model said a ladder was "provided by site" when the work order only said "Ladder required";
- the model copied placeholder text back as answers;
- one pass silently returned unreadable JSON, which emptied the work and materials sections with no warning;
- a town name was looked up as a business, which put the drive's starting point 60 miles off;
- the quote check rejected two-letter quotes ("SC", "ET").

Each was fixed in code and re-tested.

**Results** (Gemma 4 E4B, 3 synthetic jobs, 55 scored items, 3 runs each; see [`bench/rundown_bench.py`](bench/rundown_bench.py)):

| Setting | Score per run | Time for 3 jobs |
|---|---|---|
| Thinking on (Google sampler) | 55, 53, 55 | ~130 s |
| Thinking off (temperature 0) | 55, 55, 55 | ~29 s |
| **Auto** (production): thinking off, redone with thinking on when a check is unhappy | 55, 55, 55 | ~60 s (only the sparse job was redone) |

**What this shows:**
- **The code checks carry most of the accuracy.** With quotes verified, providers decided by code and patterns as a backstop, thinking added no accuracy on these jobs and cost 4–5× the time. Its only misses were two required photos left out in one run.
- **This differs from round 4,** where thinking clearly helped Gemma pick out form labels on the real work order. The difference is the design: small, quote-backed questions checked by code, rather than one big extraction.
- **Production therefore runs fast first.** It escalates to the careful reading only when a check fails, so slow reasoning is spent where the cheap checks point to trouble.
- **Caveat:** the synthetic jobs are easier than real paperwork (see section 9), and the auto mode's escalation is what covers that gap.
