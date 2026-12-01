#!/usr/bin/env python3
"""Rounds 1-4 benchmark: routing, multi-step decisions, extraction, label location.

Runs against any OpenAI-compatible chat endpoint (llama.cpp server, Ollama, vLLM...).

  python run_bench.py --url http://127.0.0.1:8080/v1/chat/completions --model local \\
                      --variant rec --sampler gemma --runs 3 --label gemma4-e4b

Variants:
  base    thinking off, temperature 0, full system prompt (rounds 1-2)
  lean    same, with the ~200-token rule list instead of the full prompt
  think   thinking on (start llama-server with reasoning enabled), server's sampling
  rec     thinking on + the maker's recommended sampler sent by the client (--sampler)
Scores: T1 routing /24, T2 steps /6, T3 summary exact /6 + free-text /3, T4 labels /6.
"""
import argparse
import json
import os
import re
import time
import urllib.request

import cases as C
import wo_core as wo

HERE = os.path.dirname(os.path.abspath(__file__))
SAMPLE = os.path.join(HERE, "sample", "wo7731045.pdf")
TRUTH = json.load(open(os.path.join(HERE, "sample", "truth.json")))
EXACT = ["work_order_id", "scheduled_date", "scheduled_time", "city", "state", "onsite_contact"]
FREE = TRUTH["free_text_fields"]


def chat(url, model, messages, max_tokens, think, sampler):
    body = {"model": model, "messages": messages, "tools": C.TOOLS, "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": think}}
    body.update(sampler if sampler else {} if think else {"temperature": 0})
    t = time.time()
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=600))
    return r["choices"][0]["message"], time.time() - t


def overlap(a, b):
    ta, tb = set(re.findall(r"[a-z0-9]+", str(a).lower())), set(re.findall(r"[a-z0-9]+", str(b).lower()))
    return len(ta & tb) / max(1, min(len(ta), len(tb))) if ta and tb else 0.0


def run_once(url, model, variant, sampler):
    think = variant in ("think", "rec")
    sampler = sampler if variant == "rec" else None
    system = C.LEAN if variant == "lean" else C.SYSTEM
    mt = 4000 if think else 600
    res = {"variant": variant}
    raw = []

    def ask(msgs):
        return chat(url, model, [{"role": "system", "content": system}] + msgs, mt, think, sampler)

    ok, misses, secs = 0, [], []
    for msg, want in C.T1:
        try:
            m, dt = ask([{"role": "user", "content": f"{C.NOW}\n{msg}"}])
            got = C.call(m)
        except Exception as e:
            m, got, dt = {}, f"ERROR {type(e).__name__}", 0
        short = (got or "none").split("__")[-1]
        hit = (got is None) if want is None else (got in want or short in {w.split("__")[-1] for w in want})
        ok += bool(hit)
        secs.append(dt)
        if not hit:
            misses.append(f"{msg[-40:]!r} -> {short}")
        raw.append({"t": "T1", "msg": msg, "call": got, "content": (m.get("content") or "")[:400]})
    res["routing"], res["s_per_decision"] = f"{ok}/{len(C.T1)}", round(sum(secs) / len(secs), 2)
    res["routing_misses"] = misses

    ok, m2 = 0, []
    for name, msgs, check in C.T2:
        try:
            m, _ = ask(msgs)
            hit = bool(check(m))
        except Exception as e:
            m, hit = {"error": type(e).__name__}, False
        ok += hit
        if not hit:
            m2.append(f"{name} -> {(C.call(m) or 'no tool').split('__')[-1]}")
        raw.append({"t": "T2", "case": name, "hit": hit, "call": C.call(m), "args": C.args(m),
                    "content": (m.get("content") or "")[:400]})
    res["steps"], res["step_misses"] = f"{ok}/{len(C.T2)}", m2

    wo.THINK, wo.SAMPLER = think, (sampler or {})
    wo._lengths.clear()
    ref = TRUTH["summary"]
    try:
        t = time.time()
        got = wo.summarize(SAMPLE, url, model)
        res["summary_s"] = round(time.time() - t, 1)
        ex_ok = [k for k in EXACT if wo.squash(got.get(k) or "") == wo.squash(ref[k])]
        fr_ok = [k for k in FREE if overlap(got.get(k) or "", ref[k]) >= 0.5]
        res["summary_exact"], res["summary_free"] = f"{len(ex_ok)}/{len(EXACT)}", f"{len(fr_ok)}/{len(FREE)}"
        res["summary_misses"] = [k for k in EXACT + FREE if k not in ex_ok + fr_ok]
        raw.append({"t": "T3", "got": got})
    except Exception as e:
        res["summary_exact"], res["summary_misses"] = f"error {type(e).__name__}", ["(no parse)"]
    try:
        lines, pages = wo.doc_lines(SAMPLE)
        ids = {l["id"] for l in lines}
        picks = wo.ask_labels(lines, pages, url, model)
        lm = []
        for k, v in TRUTH["labels"].items():
            g = picks.get(k)
            if str(g) != str(v):
                lm.append(f"{k}:" + ("null" if g is None else "bad-id" if str(g) not in ids else "other-line"))
        res["labels"], res["label_misses"] = f"{len(TRUTH['labels']) - len(lm)}/{len(TRUTH['labels'])}", lm
        raw.append({"t": "T4", "got": picks})
    except Exception as e:
        res["labels"], res["label_misses"] = f"error {type(e).__name__}", ["(no parse)"]
    res["hit_token_limit"] = sum(wo._lengths)
    return res, raw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080/v1/chat/completions")
    ap.add_argument("--model", default="local")
    ap.add_argument("--variant", default="base", choices=["base", "lean", "think", "rec"])
    ap.add_argument("--sampler", choices=sorted(C.SAMPLERS), help="maker's sampler for --variant rec")
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--label", required=True, help="name for the results file, e.g. gemma4-e4b")
    a = ap.parse_args()
    if a.variant == "rec" and not a.sampler:
        ap.error("--variant rec needs --sampler")
    os.makedirs(os.path.join(HERE, "results", "raw"), exist_ok=True)
    for i in range(a.runs):
        res, raw = run_once(a.url, a.model, a.variant, C.SAMPLERS.get(a.sampler))
        res = {"label": a.label, "run": i + 1, "sampler": a.sampler, **res}
        print(json.dumps(res), flush=True)
        with open(os.path.join(HERE, "results", "bench.jsonl"), "a") as f:
            f.write(json.dumps(res) + "\n")
        with open(os.path.join(HERE, "results", "raw", f"{a.label}_{a.variant}_run{i + 1}.json"), "w") as f:
            json.dump(raw, f, indent=1)


if __name__ == "__main__":
    main()
