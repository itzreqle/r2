#!/usr/bin/env python3
"""SGLang on R2's workload: warm radix-cache hits vs. the first request after a server restart.

    python training/bench_sglang.py --python <venv with sglang>/bin/python [--restarts 5]

Uses the 20 dev utterances of ``bench_kv.py`` and R2's rendered prompt. For each restart the
server process is started from nothing, so its in-memory radix cache is empty, and the first
request pays the whole prefill. One start before the measured ones is not counted: on it SGLang
compiles GPU code, which it keeps on disk for later starts. Server start-up time is reported
separately, as model loading is for the other runtimes. Then the 20 requests run on the last
server, prefix resident.
Weights: Qwen/Qwen3-1.7B in half precision (SGLang can't load the MLX 4-bit format).
Needs an NVIDIA GPU; run it through training/run_hardware.py. Loopback only.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics as st
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "training")]
URL = "http://127.0.0.1:30017"


def post(path: str, body: dict):
    req = urllib.request.Request(URL + path, json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=120)


def start(python: str, model: str, log, extra: list[str]) -> tuple[subprocess.Popen, float]:
    t0 = time.monotonic()
    cmd = [python, "-m", "sglang.launch_server", "--model-path", model, "--host", "127.0.0.1",
           "--port", URL.rsplit(":", 1)[1], "--dtype", "float16", "--context-length", "4096",
           "--mem-fraction-static", "0.7", *extra]
    # SGLang calls build tools (ninja) by name, so its environment's bin folder must be on PATH.
    env = {**os.environ, "PATH": f"{Path(python).parent}{os.pathsep}{os.environ['PATH']}"}
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
    while time.monotonic() - t0 < 1800:
        if proc.poll() is not None:
            raise RuntimeError(f"sglang exited with {proc.returncode}; see the log")
        try:
            with urllib.request.urlopen(URL + "/health_generate", timeout=20) as r:
                if r.status == 200:
                    return proc, (time.monotonic() - t0) * 1000
        except (urllib.error.URLError, OSError):
            time.sleep(1)
    stop(proc)
    raise RuntimeError("sglang did not become ready in 30 minutes")


def stop(proc: subprocess.Popen) -> None:
    """Stop the server that this script started."""
    proc.terminate()
    try:
        proc.wait(30)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def ask(prompt: str, schema: dict | None) -> dict:
    params: dict = {"temperature": 0, "max_new_tokens": 128, "stop": ["<|im_end|>"]}
    if schema:
        params["json_schema"] = json.dumps(schema)
    t0 = time.monotonic()
    ttft, last = 0.0, {}
    with post("/generate", {"text": prompt, "sampling_params": params, "stream": True}) as resp:
        for raw in resp:
            line = raw.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            last = json.loads(line[5:])
            if last.get("text") and not ttft:
                ttft = (time.monotonic() - t0) * 1000
    meta = last.get("meta_info", {})
    return {"ttft_ms": ttft, "total_ms": (time.monotonic() - t0) * 1000,
            "prompt_tokens": meta.get("prompt_tokens"), "cached_tokens": meta.get("cached_tokens"),
            "text": last.get("text", "")}


def summarise(v: list[float]) -> dict:
    return {"mean": st.mean(v), "sd": st.stdev(v) if len(v) > 1 else 0.0, "median": st.median(v)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--python", required=True, help="interpreter of the SGLang environment")
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--restarts", type=int, default=5)
    ap.add_argument("--no-schema", action="store_true")
    ap.add_argument("--server-arg", action="append", default=[], help="extra server option")
    ap.add_argument("--out", type=Path, default=ROOT / "artifacts" / "sglang_bench.json")
    args = ap.parse_args()
    from transformers import AutoTokenizer

    from hostinfo import host_info
    from narrow_ai.assistant.orchestrator import system_prompt_for
    from narrow_ai.evaluation.dataset import load_eval_cases
    from narrow_ai.intents.registry import default_registry
    from narrow_ai.models.grammar import decision_json_schema
    from narrow_ai.models.prompt_templates import INTENT_PREFILL
    from narrow_ai.settings import load_settings

    system = system_prompt_for(load_settings(), default_registry())
    schema = None if args.no_schema else decision_json_schema(default_registry())
    tok = AutoTokenizer.from_pretrained(args.model)
    utts = [c.utterance for c in load_eval_cases(ROOT / "data" / "eval_heldout.jsonl")][:20]
    prompts = [tok.apply_chat_template(
        [{"role": "system", "content": system}, {"role": "user", "content": u}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    ) + ("" if schema else INTENT_PREFILL) for u in utts]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    restart, startup, warm = [], [], []
    memory = ""
    with args.out.with_suffix(".log").open("w") as log:
        proc, first_start = start(args.python, args.model, log, args.server_arg)
        try:
            ask(prompts[0], schema)
        finally:
            stop(proc)
        print(f"first start (compiles, not counted): {first_start:.0f} ms", flush=True)
        for i in range(args.restarts):
            proc, ms = start(args.python, args.model, log, args.server_arg)
            try:
                startup.append(ms)
                restart.append(ask(prompts[i % len(prompts)], schema))
                if i == args.restarts - 1:
                    ask(prompts[0], schema)
                    warm = [ask(p, schema) for p in prompts]
                    memory = subprocess.run(
                        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader"],
                        capture_output=True, text=True).stdout.strip()
            finally:
                stop(proc)
            print(f"restart {i + 1}: start {ms:.0f} ms, first TTFT {restart[-1]['ttft_ms']:.0f} "
                  f"ms, cached {restart[-1]['cached_tokens']}", flush=True)
    report = {
        "host": host_info(), "model": args.model, "dtype": "float16", "schema": bool(schema),
        "server_args": args.server_arg, "gpu_memory_used": memory,
        "first_start_ms": first_start, "server_start_ms": summarise(startup),
        "restart_ttft_ms": summarise([r["ttft_ms"] for r in restart]),
        "warm_ttft_ms": summarise([r["ttft_ms"] for r in warm]),
        "cases": {"restart": restart, "warm": warm},
    }
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"warm {report['warm_ttft_ms']['mean']:.0f} ms, after restart "
          f"{report['restart_ttft_ms']['mean']:.0f} ms; wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
