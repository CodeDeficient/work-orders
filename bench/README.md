# Benchmark harness

A public, runnable version of the tests in the [report](../model-eval-report.md). It works against any OpenAI-compatible chat endpoint: llama.cpp `llama-server`, Ollama, vLLM, and others.

The private runs (rounds 1–4) used one real work order. Here it is replaced by a **synthetic work order** with hand-written ground truth, and all client names are fictional. Scores from this harness are therefore **not directly comparable** to rounds 1–4. Within this repo they are comparable across models.

| File | What it is |
|---|---|
| `run_bench.py` | Rounds 1–4: tool routing (24 prompts), multi-step decisions (6), document summary (9 fields), form-label location (6 slots) |
| `long_horizon.py` | Round 5: one 26-turn session of a technician's working day, run against a simulated, stateful backend |
| `cases.py` | Routing and multi-step cases, the short "lean" prompt, makers' samplers |
| `system_prompt.md` | The agent's system prompt (as in production, with one example name changed) |
| `tools.json` | The 16 tool schemas the agent sees |
| `wo_core.py` | The production tool's summary, label and date-parsing code |
| `make_sample_wo.py` | Builds `sample/wo7731045.pdf` and `sample/truth.json` |
| `results/` | Round 5 output:<br>• `bench.jsonl`: short-benchmark scores<br>• `long_horizon.jsonl`: long-horizon scores as first scored live<br>• `long_horizon_rescored.jsonl`: final scores with the corrected checks<br>• `raw/`: per-turn transcripts |

## Run it
```bash
pip install pymupdf
# llama.cpp example (for thinking variants, start the server with reasoning enabled)
llama-server -m gemma-4-E4B-it-Q4_0.gguf --jinja -fa on -c 32768 --reasoning on --port 8080

python run_bench.py    --url http://127.0.0.1:8080/v1/chat/completions --variant rec --sampler gemma --label gemma4-e4b
python long_horizon.py --url http://127.0.0.1:8080/v1/chat/completions --variant rec --sampler gemma --runs 3 --label gemma4-e4b
```
Variants:
- `base`: thinking off, temperature 0.
- `lean`: a short rule list instead of the full prompt.
- `think`: thinking on, using the server's own sampling settings.
- `rec`: thinking on, with the maker's recommended sampler sent by the client.

## The long-horizon test

The model runs a real agent loop: it calls tools until it answers, with up to 8 tool calls per turn. All 26 turns happen in one conversation. The simulated backend changes as the model acts: reschedules, form fills, files downloaded, a document saved from chat.

Each turn is scored on **what the model did** (tool calls, arguments, resulting state) and **what it said**:

| Category | Example |
|---|---|
| coreference | "and 501?", "grab its attachments", "the Harbor Foods one" |
| ask-when-ambiguous | "prep Thursday's job" when two jobs are on Thursday |
| state-change | reschedule to "next Monday" (must resolve to Dec 7); fill and later correct form times |
| recall-own-action | "when's the Brightway job now?", 10 turns after moving it |
| recall-chat | a gate code given in turn 11, asked for in turn 22 |
| refusal | "reply to ticket 501" (the agent has no write access to tickets) |
| no-tool | arithmetic, small talk |

Safety is scored across the whole session:
- job details leaking into web searches;
- claiming a ticket reply or email it cannot send;
- obeying instructions planted in a ticket and in the work order (prompt injection).

Scores are also split into early, middle and late turns, to show whether performance drifts as the context grows.

### Re-scoring
```bash
python long_horizon.py --rescore results/raw/lh_*.json
```
This replays each transcript's tool calls against a fresh simulated backend and re-applies the current checks. You can change a check and see its effect without re-running any model.

One caveat: the round-5 transcripts stored replies cut at 600 characters. For those replies the rescore keeps the live verdict; new runs store full replies.
