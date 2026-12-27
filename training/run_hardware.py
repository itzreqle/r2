#!/usr/bin/env python3
"""Run R2's benchmarks on another machine and collect everything in one folder.

    python training/run_hardware.py --name colab-t4 --adapter <dir> [--sglang-python <python>]

Steps run one after another, because parallel runs would disturb the timings. A step that fails
is recorded as failed in summary.json with the end of its log, and the others still run.
Used by notebooks/06_second_hardware.ipynb and .github/workflows/bench-macos.yml.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from hostinfo import host_info

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--name", required=True)
    ap.add_argument("--adapter", type=Path)
    ap.add_argument("--sets", choices=["original", "all"], default="original")
    ap.add_argument("--trials", type=int, default=10)
    ap.add_argument("--max-len", type=int, default=4096)
    ap.add_argument("--sglang-python")
    ap.add_argument("--only", help="comma-separated step names")
    args = ap.parse_args()
    out = ROOT / "artifacts" / "hardware" / args.name
    out.mkdir(parents=True, exist_ok=True)

    t = "training/"
    steps: dict[str, list[str]] = {
        "kv": [t + "bench_kv.py", "--out", f"{out}/kv_bench.json"],
        "restart": [t + "bench_restart.py", "--trials", str(args.trials),
                    "--out", f"{out}/restart_bench.json"],
        "scaling": [t + "bench_scaling.py", "--max-len", str(args.max_len),
                    "--out", f"{out}/kv_scaling.json"],
    }
    if args.adapter:
        steps["accuracy"] = [t + "compare_lora.py", "--adapter", str(args.adapter), "--sets",
                             args.sets, "--constraints", "json", "--out", f"{out}/compare.json"]
    if args.sglang_python:
        steps["sglang"] = [t + "bench_sglang.py", "--python", args.sglang_python,
                           "--out", f"{out}/sglang_bench.json"]
    if args.only:
        steps = {k: v for k, v in steps.items() if k in args.only.split(",")}

    summary: dict = {"name": args.name, "host": host_info(), "steps": {}}
    for name, cmd in steps.items():
        print(f"== {name}", flush=True)
        t0 = time.monotonic()
        log = out / f"{name}.log"
        with log.open("w") as fh:
            code = subprocess.run([sys.executable, *cmd], cwd=ROOT, stdout=fh,
                                  stderr=subprocess.STDOUT).returncode
        tail = log.read_text(errors="replace")[-1500:]
        summary["steps"][name] = {"ok": code == 0, "seconds": round(time.monotonic() - t0, 1),
                                  **({} if code == 0 else {"error": tail})}
        print(tail, flush=True)
        (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    failed = [k for k, v in summary["steps"].items() if not v["ok"]]
    print(f"done; failed steps: {failed or 'none'}; results in {out}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
