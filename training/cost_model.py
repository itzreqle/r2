#!/usr/bin/env python3
"""Daily waiting time of one user under three cache designs (a calculation, not a measurement).

    uv run python training/cost_model.py

A day has N requests and R cold starts (process restarts, updates, adapter changes, unloads).
The first request after a cold start waits T_cold, every other one T_warm:

    W = R * T_cold + (N - R) * T_warm

    none        T_cold = T_warm = uncached TTFT
    in-memory   T_cold = prefill of the prefix + first token   (Prompt Cache, SGLang by default)
    persistent  T_cold = validated load + first token          (R2)

For one fixed prefix at position 0, Prompt Cache's module reuse and SGLang's radix-tree match
both reduce to reusing that prefix, so T_warm is the same for both cached designs. All times
come from this machine's artifacts (restart_bench.json, kv_bench.json), so the comparison is
between *designs* on one runtime. Model loading is equal in all designs and left out.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def waiting(n: int, r: int, cold: float, warm: float) -> float:
    if not 0 <= r <= n:
        raise ValueError("need 0 <= restarts <= requests")
    return r * cold + (n - r) * warm


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dir", type=Path, default=ROOT / "artifacts")
    ap.add_argument("--requests", type=int, default=50)
    ap.add_argument("--restarts", default="0,1,2,5,10,20")
    args = ap.parse_args()
    rs = json.loads((args.dir / "restart_bench.json").read_text())["summary"]
    kv = json.loads((args.dir / "kv_bench.json").read_text())["modes"]

    def ready(c: str) -> float:
        return rs[c]["prefix_plus_first_token_ms"]["mean"]

    warm = rs["cached"]["ttft_warm_ms"]["mean"]
    none = kv["none"]["ttft_ms_mean"]
    t = {"none": (none, none), "in_memory": (ready("absent"), warm),
         "persistent": (ready("cached"), warm), "persistent_cold_disk": (ready("cold"), warm)}
    saved = ready("absent") - ready("cached")
    save = rs["absent"]["stages"]["save"]["mean"]
    report = {
        "requests": args.requests,
        "t_cold_warm_ms": t,
        "saved_per_restart_ms": saved,
        "one_time_save_ms": save,
        "break_even_restarts": save / saved,
        "waiting_s": {str(r): {k: waiting(args.requests, r, *v) / 1000 for k, v in t.items()}
                      for r in map(int, args.restarts.split(","))},
    }
    out = args.dir / "cost_model.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
