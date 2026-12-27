#!/usr/bin/env python3
"""What a restart really costs: a new process per trial, timed from spawn to first token.

    uv run python training/bench_restart.py [--trials 20]

``bench_kv.py`` reloads the cache inside one warm process. Here every trial starts a new
Python process that loads the model, gets the prefix cache and answers one request, as R2 does
after a reboot or an update. The child records consecutive stages, so they add up to the total:

    interpreter    process spawn until this script runs
    imports        Python modules (narrow_ai, mlx, mlx-lm, transformers)
    model_load     weights and tokenizer
    fingerprint    content identity of weights, tokenizer, template and adapter
    prompt         render and tokenise the prefix
    prefix         get the KV prefix: read + validate (cache present) or prefill (absent)
    save           write the new cache (only when it was absent)
    grammar        compile the decision grammar
    first_token    the first request up to its first token, first use of the GPU kernels included

Conditions, in rotated order: ``cached`` (valid cache file, in the OS page cache), ``cold``
(valid file whose pages are not in the page cache) and ``absent`` (no file: prefill, as a system
without persistence). A second request in the same process gives the warm TTFT.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics as st
import subprocess
import sys
import tempfile
import time
from pathlib import Path

T_START = time.monotonic()  # system-wide clock on macOS and Linux: comparable across processes
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

UTTERANCES = ("is my working tree clean?", "summarize the diff")
STAGES = ("interpreter", "imports", "model_load", "fingerprint", "prompt", "prefix", "save",
          "grammar", "first_token")


def child(spawned: float, cache_dir: str) -> None:
    marks = {"interpreter": (T_START - spawned) * 1000}
    last = T_START

    def mark(stage: str, *, minus: float = 0.0) -> None:
        nonlocal last
        now = time.monotonic()
        marks[stage] = (now - last) * 1000 - minus
        last = now

    import mlx_lm  # noqa: F401

    from narrow_ai.assistant.orchestrator import IntentEngine
    from narrow_ai.intents.registry import default_registry
    from narrow_ai.models.json_constraint import _pristine_matcher
    from narrow_ai.models.model_registry import create_backend
    from narrow_ai.settings import load_settings

    settings = load_settings()
    settings.model.backend = "mlx"
    settings.model.cache_mode = "persistent"
    settings.model.kv_cache_dir = cache_dir
    settings.model.constraint = "json"
    mark("imports")
    backend = create_backend(settings, load_mlx=False)
    backend.load()
    mark("model_load", minus=backend.fingerprint_ms)
    marks["fingerprint"] = backend.fingerprint_ms

    engine = IntentEngine(settings, backend, default_registry())
    msgs = [{"role": "system", "content": engine.system_prompt}, {"role": "user", "content": "hi"}]
    text, tokens = backend._prefix(msgs, backend.render(msgs))
    mark("prompt")
    backend.kv.prepare(text, tokens)
    stats = backend.cache_stats()
    mark("prefix")
    marks["save"] = 0.0
    if stats.source == "built":
        marks["save"] = marks["prefix"] - stats.build_ms
        marks["prefix"] = stats.build_ms
    _pristine_matcher(backend.tokenizer, engine.schema)
    mark("grammar")

    t0 = time.monotonic()
    _, gen, _ = engine.decide(UTTERANCES[0])
    call = (time.monotonic() - t0) * 1000
    # Tokenising the request is part of the wait; the tokens after the first are not.
    marks["first_token"] = call - (gen.generate_time_ms - gen.ttft_ms)
    _, warm, _ = engine.decide(UTTERANCES[1])
    print("RESULT " + json.dumps({
        "stages": {s: marks[s] for s in STAGES},
        "spawn_to_first_token_ms": sum(marks[s] for s in STAGES),
        "wall_check_ms": (t0 - spawned) * 1000 + marks["first_token"],
        "source": stats.source,
        "read_ms": stats.extra.get("read_ms", 0.0),
        "validate_ms": stats.extra.get("validate_ms", 0.0),
        "ttft_first_ms": gen.ttft_ms,
        "ttft_warm_ms": warm.ttft_ms,
        "prefix_tokens": len(tokens),
        "cached_tokens": gen.cached_tokens,
        "output": gen.text,
    }))


def uncached_copy(src: Path, dst: Path) -> None:
    """Copy a file so that its pages are not in the OS page cache afterwards."""
    if sys.platform == "darwin":
        import fcntl

        with src.open("rb") as r, dst.open("wb") as w:
            fcntl.fcntl(w.fileno(), fcntl.F_NOCACHE, 1)
            shutil.copyfileobj(r, w, 1 << 20)
            w.flush()
            fcntl.fcntl(w.fileno(), fcntl.F_FULLFSYNC)
    else:
        shutil.copyfile(src, dst)
        fd = os.open(dst, os.O_RDONLY)
        os.fsync(fd)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        os.close(fd)


def run_child(cache_dir: Path) -> dict:
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false"}
    cmd = [sys.executable, __file__, "--child", str(cache_dir), "--spawned"]
    out = subprocess.run([*cmd, repr(time.monotonic())], capture_output=True, text=True, env=env)
    for line in out.stdout.splitlines():
        if line.startswith("RESULT "):
            return json.loads(line[7:])
    raise RuntimeError(f"child failed ({out.returncode}): {out.stderr[-2000:]}")


def summarise(values: list[float]) -> dict:
    return {"mean": st.mean(values), "sd": st.stdev(values) if len(values) > 1 else 0.0,
            "median": st.median(values), "min": min(values), "max": max(values)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--conditions", default="cached,cold,absent")
    ap.add_argument("--out", type=Path, default=ROOT / "artifacts" / "restart_bench.json")
    ap.add_argument("--child", help=argparse.SUPPRESS)
    ap.add_argument("--spawned", type=float, help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.child:
        child(args.spawned, args.child)
        return 0

    from hostinfo import host_info

    conditions = args.conditions.split(",")
    rows: dict[str, list[dict]] = {c: [] for c in conditions}
    with tempfile.TemporaryDirectory(prefix="r2-restart-") as td:
        seed = Path(td) / "seed"
        run_child(seed)  # writes the cache file; also warms the page cache for the weights
        master = next(seed.glob("prefix-*.safetensors"))
        for i in range(args.trials):
            k = i % len(conditions)
            for c in conditions[k:] + conditions[:k]:
                d = Path(td) / f"{c}-{i}"
                d.mkdir()
                if c == "cached":
                    shutil.copyfile(master, d / master.name)
                    (d / master.name).read_bytes()
                elif c == "cold":
                    uncached_copy(master, d / master.name)
                r = run_child(d)
                want = "built" if c == "absent" else "disk"
                if r["source"] != want:
                    raise RuntimeError(f"{c}: cache source {r['source']}, expected {want}")
                rows[c].append(r)
                shutil.rmtree(d)
            print(f"trial {i + 1}/{args.trials}", flush=True)

    keys = ("spawn_to_first_token_ms", "wall_check_ms", "read_ms", "validate_ms", "ttft_first_ms",
            "ttft_warm_ms")
    summary = {}
    for c, rs in rows.items():
        s = {k: summarise([r[k] for r in rs]) for k in keys}
        s["stages"] = {x: summarise([r["stages"][x] for r in rs]) for x in STAGES}
        # Prefix ready + first token, model load and process start excluded.
        s["prefix_plus_first_token_ms"] = summarise(
            [r["stages"]["prefix"] + r["stages"]["first_token"] for r in rs])
        summary[c] = s
    outputs = {r["output"] for rs in rows.values() for r in rs}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({
        "host": host_info(), "trials": args.trials, "summary": summary,
        "identical_outputs": len(outputs) == 1, "raw": rows}, indent=2) + "\n")
    for c, s in summary.items():
        ready = s["prefix_plus_first_token_ms"]
        print(f"\n{c}: spawn to first token {s['spawn_to_first_token_ms']['mean']:.0f} ms; "
              f"prefix + first token {ready['mean']:.0f}±{ready['sd']:.0f} ms; "
              f"warm {s['ttft_warm_ms']['mean']:.0f} ms")
        print("  " + "  ".join(f"{x}={v['mean']:.1f}" for x, v in s["stages"].items()))
        print(f"  read={s['read_ms']['mean']:.1f} validate={s['validate_ms']['mean']:.2f}")
    print(f"identical first output in all trials: {len(outputs) == 1}; wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
