"""Metric definitions, annotator agreement and restart-timing fields (offline)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training"))

import soft_metrics as sm  # noqa: E402
from label_agreement import cohen_kappa, same  # noqa: E402
from make_label_sheet import INTENTS, key  # noqa: E402
from narrow_ai.intents.registry import default_registry  # noqa: E402


@pytest.mark.parametrize(
    ("intent", "want", "got", "ok"),
    [
        ("search_files", {"pattern": "*.yaml"}, {"pattern": "*.yml"}, False),
        ("search_files", {"pattern": "*.py"}, {"pattern": "*.PY "}, True),
        ("search_files", {"pattern": "Dockerfile*"}, {"pattern": "*Dockerfile*"}, True),
        ("search_files", {"pattern": "*zzz*"}, {"pattern": "*qqq*"}, False),  # both match nothing
        ("read_file", {"path": "README.md"}, {"path": "./readme.md"}, True),
        ("read_file", {"path": "README.md"}, {"path": "docs/README.md"}, False),
        ("remember_preference", {"value": "4"}, {"key": "i", "value": "4 spaces"}, False),
        ("open_app", {"app_name": "Safari"}, {}, False),
        ("recall_preference", {}, {"key": "editor"}, True),
        ("clarify_request", {"question": "Which?"}, {"question": "What?"}, True),
    ],
)
def test_same_effect(intent, want, got, ok):
    assert sm.same_effect(intent, want, got) is ok


def test_useful_is_intent_accuracy_and_strict_lies_between():
    """The definitional fact stated in the paper, checked on every stored configuration."""
    results = json.loads((ROOT / "artifacts" / "lora_compare.json").read_text())["results"]
    for r in sm.score(results, sm.load_gold()).values():
        assert r["useful"] == pytest.approx(r["intent_acc"])
        assert r["exact"] <= r["useful_strict"] <= r["useful"]


def test_kappa():
    assert cohen_kappa(list("aabb"), list("aabb")) == 1.0
    assert cohen_kappa(list("aabb"), list("abab")) == pytest.approx(0.0)


def test_values_count_only_where_they_are_needed():
    assert same(("git_status", "x"), ("git_status", ""))
    assert not same(("read_file", "a.py"), ("read_file", "b.py"))


def test_label_pages_offer_every_intent_and_hide_the_draft_labels():
    assert set(INTENTS) == {s.name.value for s in default_registry().implemented()}
    for who in "AB":
        page = (ROOT / "data" / "labels" / f"annotator_{who}.html").read_text()
        assert "expected_intent" not in page and "MASSIVE" not in page
        assert key("m001") not in page


def test_new_sets_are_unique_and_do_not_repeat_earlier_requests():
    from synth_data import JACCARD_MAX, jaccard, reference_utterances, words

    old = [words(u) for u in reference_utterances()]
    seen = set()
    for name in ("eval_extended.jsonl", "eval_massive.jsonl"):
        for line in (ROOT / "data" / name).read_text().splitlines():
            u = json.loads(line)["utterance"]
            assert u not in seen
            seen.add(u)
            assert max(jaccard(words(u), w) for w in old) < JACCARD_MAX, u
