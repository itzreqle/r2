#!/usr/bin/env python3
"""Sample out-of-scope requests from MASSIVE (en-US, test partition) -> data/eval_massive.jsonl

    uv run python training/sample_massive.py --source <dir>/1.1/data/en-US.jsonl

MASSIVE (FitzGerald et al., ACL 2023; CC BY 4.0) holds utterances that crowd workers wrote or
localised for a general voice assistant (alarms, music, weather, ...). None of its intents is an
R2 intent, so every sampled request should be labelled ``unsupported``. This tests refusal on
language that the authors did not write.

The exclusion rules below were fixed before any model saw the sample. They remove requests that
R2 could legitimately handle or that a reader could call vague. Nothing is removed for being hard.
The script never downloads: get the archive from the URL in data/README.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))

from synth_data import JACCARD_MAX, jaccard, norm, reference_utterances, words  # noqa: E402

# Whole MASSIVE intents left out, with the reason.
EXCLUDED_INTENTS = {
    "general_quirky": "mixed bag: includes vague requests and questions about the assistant",
    "general_greet": "a greeting, not a request",
    "music_likeness": "states a personal preference (R2: remember_preference)",
    "music_dislikeness": "states a personal preference (R2: remember_preference)",
}
# Words that could make a request a legitimate R2 action or developer question.
EXCLUDED_WORDS = re.compile(
    r"\b(remember|favou?rite|prefer\w*|save|note|files?|folder|open|launch|apps?|application|"
    r"safari|finder|terminal|git|code|coding|program\w*|software|computer|laptop|python|"
    r"script|browser|internet|server|you|your|yourself|that|this|it)\b",
    re.I,
)
MIN_WORDS = 3  # shorter requests are often vague


def eligible(row: dict) -> str | None:
    """Why a row is left out, or None if it may be sampled."""
    if row["intent"] in EXCLUDED_INTENTS:
        return "intent"
    if len(row["utt"].split()) < MIN_WORDS:
        return "too_short"
    if EXCLUDED_WORDS.search(row["utt"]):
        return "word"
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--source", type=Path, required=True, help="MASSIVE 1.1 en-US.jsonl")
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "eval_massive.jsonl")
    args = ap.parse_args()

    raw = args.source.read_bytes()
    rows = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
    rows = [r for r in rows if r["partition"] == "test"]
    dropped = Counter()
    refs = [words(u) for u in reference_utterances()]
    seen: set[str] = set()
    pools: dict[str, list[dict]] = defaultdict(list)
    for r in sorted(rows, key=lambda r: int(r["id"])):
        why = eligible(r)
        if why is None and norm(r["utt"]) in seen:
            why = "duplicate"
        if why is None and any(jaccard(words(r["utt"]), w) >= JACCARD_MAX for w in refs):
            why = "near_existing"
        if why:
            dropped[why] += 1
            continue
        seen.add(norm(r["utt"]))
        pools[r["scenario"]].append(r)

    # Same number per scenario, so that calendar and music do not dominate.
    rng = random.Random(args.seed)
    for scenario in sorted(pools):
        rng.shuffle(pools[scenario])
    picked: list[dict] = []
    while len(picked) < args.n and any(pools.values()):
        for scenario in sorted(pools):
            if pools[scenario] and len(picked) < args.n:
                picked.append(pools[scenario].pop())

    with args.out.open("w", encoding="utf-8") as fh:
        for i, r in enumerate(picked, 1):
            fh.write(json.dumps({
                "id": f"m{i:03d}", "utterance": r["utt"], "expected_intent": "unsupported",
                "expected_parameters": {}, "source": f"MASSIVE-1.1/en-US/{r['id']}",
                "scenario": r["scenario"],
            }, ensure_ascii=False) + "\n")
    print(json.dumps({
        "test_rows": len(rows), "dropped": dropped, "sampled": len(picked),
        "by_scenario": Counter(r["scenario"] for r in picked), "seed": args.seed,
        "source_sha256": hashlib.sha256(raw).hexdigest(),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
