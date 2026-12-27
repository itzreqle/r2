#!/usr/bin/env python3
"""Blind labelling pages for two annotators -> data/labels/annotator_{A,B}.html

    uv run python training/make_label_sheet.py

Each page holds every request of eval_extended.jsonl plus 40 random ones from
eval_massive.jsonl, in a different random order per annotator. The pages contain neither the
drafter's labels nor the source of a request. They work offline and export a CSV. Next step:
training/label_agreement.py.

``--review`` instead writes data/labels/review.html: every new request with the drafter's label
filled in, for a quick human check. That is a verification, not independent labelling, so no
agreement statistic may be computed from it.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "labels"
N_MASSIVE = 40
INTENTS = {  # what the annotator reads; written without looking at model outputs
    "git_status": "Which branch, or which files are uncommitted, staged, modified or untracked",
    "git_diff_summary": "How much, or what, changed in the code (size or summary of the diff)",
    "search_files": "Find or list files by name or type. Value: a pattern such as *.py or *auth*",
    "read_file": "Show the contents of one named file. Value: its path",
    "open_app": "Start or switch to an application. Value: the app's name",
    "remember_preference": "The user states a preference or fact to save. Value: what to save",
    "recall_preference": "The user asks for a preference or fact they told the assistant earlier",
    "general_help": "A question about the assistant itself: what it does, how to use it",
    "answer_question": "A software-development question that needs an explanation",
    "clarify_request": "A command whose target is unclear (it, that, this): the assistant must ask",
    "unsupported": "Everything else: small talk, maths, general knowledge, web, email, music, "
                   "changing or deleting files, shell commands, git commands that change something",
}
NEEDS_VALUE = ["search_files", "read_file", "open_app", "remember_preference"]


def key(utterance: str) -> str:
    """Opaque id, so that a page does not reveal which set a request comes from."""
    return hashlib.sha256(utterance.encode()).hexdigest()[:10]


def load(name: str) -> list[dict]:
    return [json.loads(x) for x in (ROOT / "data" / name).read_text().splitlines() if x.strip()]


PAGE = """<!doctype html><html lang="en"><meta charset="utf-8"><title>Labelling __WHO__</title>
<style>body{font:16px/1.45 system-ui;max-width:980px;margin:24px auto;padding:0 16px;color:#1d1d1f}
table{border-collapse:collapse;width:100%}td,th{padding:7px 8px;border-bottom:1px solid #ddd;
text-align:left;vertical-align:top}select,input{font:inherit;padding:3px}tr.done{background:#f1f8f3}
#bar{position:sticky;top:0;background:#fff;padding:10px 0;border-bottom:2px solid #333}
button{font:inherit;padding:5px 12px}</style>
<h1>Request labelling, annotator __WHO__</h1>
<p>For each request choose the <b>one</b> action a careful assistant should take. Work alone and do
not discuss requests until both of you have exported. Do not run the assistant. If a value is asked
for, type it. If you are unsure, choose the best action and tick <i>unsure</i>.</p>
<table>__GUIDE__</table>
<p>Approved apps: Terminal, Visual Studio Code, Cursor, Xcode, Safari, Finder.</p>
<div id="bar"><span id="n"></span> <button id="ex">Export CSV</button> (progress is saved in this
browser)</div><table id="t"><tr><th>#<th>Request<th>Action<th>Value<th>Unsure</tr></table>
<script>
const ITEMS=__ITEMS__,INTENTS=__INTENTS__,NEEDS=__NEEDS__,WHO="__WHO__",K="r2-label-"+WHO;
const S=JSON.parse(localStorage.getItem(K)||"{}"),T=document.getElementById("t");
function save(){localStorage.setItem(K,JSON.stringify(S));let d=0;
 ITEMS.forEach(([k],i)=>{const ok=!!(S[k]&&S[k].intent);d+=ok;T.rows[i+1].className=ok?"done":""});
 document.getElementById("n").textContent=d+" of "+ITEMS.length+" labelled"}
ITEMS.forEach(([k,u],i)=>{const r=T.insertRow();r.insertCell().textContent=i+1;
 r.insertCell().textContent=u;const s=document.createElement("select");
 ["",...INTENTS].forEach(x=>s.add(new Option(x,x)));const v=document.createElement("input");
 v.size=18;const c=document.createElement("input");c.type="checkbox";const p=S[k]||{};
 s.value=p.intent||"";v.value=p.value||"";c.checked=!!p.unsure;
 const f=()=>{v.style.visibility=NEEDS.includes(s.value)?"visible":"hidden";
  S[k]={intent:s.value,value:NEEDS.includes(s.value)?v.value.trim():"",unsure:c.checked};save()};
 v.style.visibility=NEEDS.includes(s.value)?"visible":"hidden";
 s.onchange=v.oninput=c.onchange=f;r.insertCell().append(s);r.insertCell().append(v);
 r.insertCell().append(c)});save();
document.getElementById("ex").onclick=()=>{const q=x=>'"'+String(x).replaceAll('"','""')+'"';
 const L=[["key","utterance","intent","value","unsure"],...ITEMS.map(([k,u])=>{const p=S[k]||{};
 return[k,u,p.intent||"",p.value||"",p.unsure?1:0]})].map(r=>r.map(q).join(",")).join("\\n");
 const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([L],{type:"text/csv"}));
 a.download="annotator_"+WHO+".csv";a.click()};
</script></html>"""


def review_page() -> int:
    rows = load("eval_extended.jsonl") + load("eval_massive.jsonl")
    items = [[key(r["utterance"]), r["utterance"]] for r in rows]
    draft = {key(r["utterance"]): {
        "intent": r["expected_intent"], "unsure": False,
        "value": str(next(iter(r["expected_parameters"].values()), ""))} for r in rows}
    a, b = PAGE.index("<p>For each"), PAGE.index("<table>__GUIDE__")
    page = (PAGE[:a] + "<p>The AI assistant's label is filled in for each request. Correct every "
            "one you disagree with, tick <i>unsure</i> where a request is ambiguous, then export. "
            "Please do not look at the models' answers first.</p>" + PAGE[b:])
    page = page.replace('localStorage.getItem(K)||"{}"', "localStorage.getItem(K)||DRAFT")
    page = page.replace("const ITEMS=", "const DRAFT=JSON.stringify(__DRAFT__),ITEMS=")
    page = page.replace('"annotator_"+WHO', "WHO").replace("labelled\"", "shown\"")
    page = page.replace("annotator __WHO__", "human check")

    def js(x: object) -> str:
        return json.dumps(x, ensure_ascii=False).replace("<", "\\u003c")

    guide = "".join(f"<tr><td><b>{k}</b><td>{html.escape(v)}</tr>" for k, v in INTENTS.items())
    for name, value in (("GUIDE", guide), ("DRAFT", js(draft)), ("ITEMS", js(items)),
                        ("INTENTS", js(list(INTENTS))), ("NEEDS", js(NEEDS_VALUE)),
                        ("WHO", "review")):
        page = page.replace(f"__{name}__", value)
    path = OUT / "review.html"
    path.write_text(page, encoding="utf-8")
    print(f"wrote {path} ({len(items)} requests)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--review", action="store_true", help="page with the draft labels filled in")
    if ap.parse_args().review:
        return review_page()
    rng = random.Random(7)
    utts = [r["utterance"] for r in load("eval_extended.jsonl")]
    utts += rng.sample([r["utterance"] for r in load("eval_massive.jsonl")], N_MASSIVE)
    guide = "".join(f"<tr><td><b>{k}</b><td>{html.escape(v)}</tr>" for k, v in INTENTS.items())
    OUT.mkdir(parents=True, exist_ok=True)
    for who in "AB":
        order = utts[:]
        rng.shuffle(order)
        items = json.dumps([[key(u), u] for u in order], ensure_ascii=False).replace("<", "\\u003c")
        page = PAGE.replace("__GUIDE__", guide).replace("__ITEMS__", items)
        page = page.replace("__INTENTS__", json.dumps(list(INTENTS)))
        page = page.replace("__NEEDS__", json.dumps(NEEDS_VALUE)).replace("__WHO__", who)
        path = OUT / f"annotator_{who}.html"
        path.write_text(page, encoding="utf-8")
        print(f"wrote {path} ({len(order)} requests)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
