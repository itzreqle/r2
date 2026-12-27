#!/usr/bin/env python3
"""Agreement between the two annotators, and the final labels of the new evaluation sets.

    uv run python training/label_agreement.py            # kappa + list of disagreements
    uv run python training/label_agreement.py --apply    # write the agreed labels and freeze

Reads data/labels/annotator_{A,B}.csv (exported by the labelling pages). Requests on which the
annotators differ from each other, or both differ from the draft, go to
data/labels/adjudication.csv. The annotators fill its ``final_intent`` / ``final_value``
columns together (``drop`` removes a request). ``--apply`` refuses to run while any is empty.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))
LABELS = ROOT / "data" / "labels"
SETS = ["eval_extended.jsonl", "eval_massive.jsonl"]

from make_label_sheet import INTENTS, NEEDS_VALUE, key  # noqa: E402

PARAM = {"search_files": "pattern", "read_file": "path", "open_app": "app_name",
         "remember_preference": "value"}


def cohen_kappa(a: list[str], b: list[str]) -> float:
    n = len(a)
    po = sum(x == y for x, y in zip(a, b, strict=True)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in ca) / n**2
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def same(a: tuple[str, str], b: tuple[str, str]) -> bool:
    return a[0] == b[0] and (
        a[0] not in NEEDS_VALUE or a[1].strip().lower() == b[1].strip().lower())


def read_csv(path: Path) -> dict[str, dict]:
    with path.open(encoding="utf-8-sig", newline="") as fh:
        return {r["key"]: r for r in csv.DictReader(fh)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()
    a, b = (read_csv(LABELS / f"annotator_{w}.csv") for w in "AB")
    blank = [k for d in (a, b) for k, r in d.items() if r["intent"] not in INTENTS]
    if blank or a.keys() != b.keys():
        print(f"incomplete labels: {len(blank)} empty; same requests: {a.keys() == b.keys()}")
        return 2

    rows = {s: [json.loads(x) for x in (ROOT / "data" / s).read_text().splitlines() if x]
            for s in SETS}
    draft = {key(r["utterance"]): r for s in SETS for r in rows[s]}
    ia, ib = [a[k]["intent"] for k in a], [b[k]["intent"] for k in a]
    idraft = [draft[k]["expected_intent"] for k in a]
    disputed = []
    for k in a:
        la, lb = ((d[k]["intent"], d[k]["value"]) for d in (a, b))
        p = draft[k]["expected_parameters"]
        ld = (draft[k]["expected_intent"], str(next(iter(p.values()), "")))
        if not (same(la, lb) and same(la, ld)):
            disputed.append((k, la, lb, ld))
    report = {
        "n": len(a),
        "raw_agreement": sum(x == y for x, y in zip(ia, ib, strict=True)) / len(a),
        "cohen_kappa": cohen_kappa(ia, ib),
        "kappa_A_vs_draft": cohen_kappa(ia, idraft),
        "kappa_B_vs_draft": cohen_kappa(ib, idraft),
        "to_adjudicate": len(disputed),
    }
    adj_path = LABELS / "adjudication.csv"
    if not args.apply:
        if adj_path.exists():
            print(f"{adj_path} exists; not overwritten")
        else:
            with adj_path.open("w", encoding="utf-8", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["key", "utterance", "A", "B", "draft", "final_intent", "final_value"])
                for k, la, lb, ld in disputed:
                    w.writerow([k, draft[k]["utterance"], *(" ".join(x) for x in (la, lb, ld)),
                                "", ""])
        print(json.dumps(report, indent=2))
        print(f"next: fill final_intent in {adj_path}, then run with --apply")
        return 0

    final = read_csv(adj_path) if adj_path.exists() else {}
    missing = [k for k, *_ in disputed
               if final.get(k, {}).get("final_intent", "") not in {*INTENTS, "drop"}]
    if missing:
        print(f"{len(missing)} disputed requests have no final_intent")
        return 2
    changed = dropped = 0
    for s in SETS:
        out = []
        for r in rows[s]:
            f = final.get(key(r["utterance"]))
            if f and f["final_intent"] == "drop":
                dropped += 1
                continue
            if f:
                p = PARAM.get(f["final_intent"])
                v = f["final_value"].strip()
                new = {"expected_intent": f["final_intent"],
                       "expected_parameters": {p: v} if p and v else {}}
                changed += any(r[x] != new[x] for x in new)
                r = {**r, **new}
            out.append(r)
        text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out)
        (ROOT / "data" / s).write_text(text, encoding="utf-8")
        report[s] = {"n": len(out), "sha256": hashlib.sha256(text.encode()).hexdigest()}
    report |= {"labels_changed": changed, "dropped": dropped}
    (LABELS / "agreement.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
