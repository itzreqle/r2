#!/usr/bin/env python3
"""What goes wrong if a persisted cache is matched by tokens only?

    uv run python training/bench_validity.py --adapter artifacts/runs/20261102T070331Z/adapters

The prefix *tokens* are the same for the base model and for the LoRA adapter; the KV state is
not. For each direction (cache from base used by the adapter, and the reverse) this routes the
original 124 requests twice: with the matching cache, and with the stale one that a token-only
check would accept. It counts changed decisions, then checks that R2's fingerprint refuses the
stale file. No tool runs. This is a fault injection: it does not claim that any particular
system persists caches this way.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "training")]

from hostinfo import host_info  # noqa: E402
from narrow_ai.evaluation.dataset import load_eval_cases  # noqa: E402
from narrow_ai.evaluation.runner import EvaluationRunner  # noqa: E402
from narrow_ai.models.model_registry import create_backend  # noqa: E402
from narrow_ai.settings import load_settings  # noqa: E402

SETS = ("eval_heldout.jsonl", "eval_fresh.jsonl", "eval_test.jsonl")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--adapter", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=ROOT / "artifacts" / "validity_bench.json")
    args = ap.parse_args()
    from mlx_lm.models.cache import load_prompt_cache

    cases = [c for s in SETS for c in load_eval_cases(ROOT / "data" / s)]
    report: dict = {"host": host_info(), "n": len(cases), "using": {}}
    with tempfile.TemporaryDirectory(prefix="r2-validity-") as td:
        def start(name: str):
            settings = load_settings()
            settings.model.backend = "mlx"
            settings.model.cache_mode = "persistent"
            settings.model.kv_cache_dir = td
            settings.model.adapter_path = str(args.adapter.resolve()) if name == "adapter" else ""
            backend = create_backend(settings)
            runner = EvaluationRunner(settings, backend)
            backend.warmup(runner.engine.system_prompt)
            return backend, runner

        files: dict[str, str] = {}
        for name in ("base", "adapter"):  # write both cache files
            backend, _ = start(name)
            files[name] = backend.kv.stats.path
            rebuilt = backend.kv.stats.source == "built"
            report.setdefault("r2_rebuilds_instead_of_reusing", {})[name] = rebuilt
            backend.close()
            gc.collect()
        for name, other in (("base", "adapter"), ("adapter", "base")):
            backend, runner = start(name)
            assert backend.kv.stats.source == "disk"
            good = runner.run_cases(cases).cases
            stale, _ = load_prompt_cache(files[other], return_metadata=True)
            text = backend.kv._prefix_text
            tokens = backend.kv._prefix_tokens
            backend.kv._cache = stale  # what a token-only check would accept
            backend.kv._entries[text] = (stale, tokens)
            bad = runner.run_cases(cases).cases
            pairs = list(zip(good, bad, strict=True))
            changed = [(g, b) for g, b in pairs
                       if (g.predicted, g.parameters) != (b.predicted, b.parameters)]
            report["using"][name] = {
                "stale_cache_from": other,
                "exact_matching_cache": sum(g.params_ok for g in good),
                "exact_stale_cache": sum(b.params_ok for b in bad),
                "decisions_changed": len(changed),
                "intents_changed": sum(g.predicted != b.predicted for g, b in changed),
                "examples": [{"utterance": g.utterance, "matching": [g.predicted, g.parameters],
                              "stale": [b.predicted, b.parameters]} for g, b in changed[:12]],
            }
            print(name, {k: v for k, v in report["using"][name].items() if k != "examples"})
            backend.close()
            gc.collect()
    args.out.write_text(json.dumps(report, indent=2, default=str) + "\n")
    print(f"fingerprints differ: {files['base'] != files['adapter']}; wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
