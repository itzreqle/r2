#!/usr/bin/env python3
"""Draw every figure in the R2 whitepaper from the measured results in artifacts/.

    uv run python paper/make_figures.py      # writes paper/figures/*.pdf and paper/figures/fits.json
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
OUT = ROOT / "paper" / "figures"

# Validated categorical palette (light mode) and chart chrome.
BLUE, ORANGE, AQUA, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6"
YELLOW = "#eda100"
NEUTRAL, INK, INK2, MUTED, GRID = "#a3a29b", "#0b0b0b", "#52514e", "#6f6e69", "#e1e0d9"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5,
    "axes.edgecolor": "#c3c2b7",
    "axes.linewidth": 0.6,
    "axes.labelcolor": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.5,
    "axes.axisbelow": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})
COL = 3.35  # single column width (inches)
WIDE = 7.0  # full text width


def load(name: str):
    return json.load(open(ART / name))


def save(fig, name: str) -> None:
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)
    print(f"wrote paper/figures/{name}.pdf")


def label_bars(ax, bars, fmt, pad=3, inside=False):
    for b in bars:
        w = b.get_width()
        ax.annotate(fmt(w), (w, b.get_y() + b.get_height() / 2), xytext=(pad, 0),
                    textcoords="offset points", va="center", ha="left", fontsize=7, color=INK)


# ---------------------------------------------------------------- KV cache modes (in-app)
def fig_kv_modes() -> None:
    d = load("kv_bench.json")
    modes = [("none", "No cache", NEUTRAL), ("prefix", "Prefix (RAM)", BLUE),
             ("persistent", "Persistent (disk)", BLUE)]
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDE, 1.75), gridspec_kw={"width_ratios": [1.15, 1]})
    ys = np.arange(len(modes))[::-1]
    for y, (k, _name, c) in zip(ys, modes, strict=True):
        m = d["modes"][k]
        bars = a.barh(y, m["ttft_ms_mean"], height=0.42, color=c)
        txt = f"{m['ttft_ms_mean']:,.0f} ms"
        if k != "none":
            txt += f"  ({m['ttft_speedup_vs_none']:.1f}$\\times$)"
        label_bars(a, bars, lambda _w, t=txt: t)
    a.set_yticks(ys, [n for _, n, _ in modes])
    a.set_xlabel("Mean time to first token (ms)")
    a.set_xlim(0, 1900)
    a.grid(axis="y", visible=False)
    a.set_title("(a) End-to-end TTFT in R2, 20 requests", loc="left")

    rng = np.random.default_rng(0)
    for i, (k, _name, c) in enumerate(modes):
        v = np.array(d["raw"][k]["ttft_ms"])
        x = i + rng.uniform(-0.12, 0.12, len(v))
        b.scatter(x, v, s=9, color=c, edgecolor="white", linewidth=0.5, zorder=3)
        b.hlines(np.median(v), i - 0.25, i + 0.25, color=INK, linewidth=1, zorder=4)
    b.set_yscale("log")
    b.set_yticks([50, 100, 200, 500, 1000, 2000], ["50", "100", "200", "500", "1,000", "2,000"])
    b.set_xticks(range(len(modes)), [n for _, n, _ in modes])
    b.set_ylabel("TTFT (ms, log scale)")
    b.grid(axis="x", visible=False)
    b.set_title("(b) Per-request TTFT (bar = median)", loc="left")
    fig.tight_layout(w_pad=2.5)
    save(fig, "kv_modes")


# ---------------------------------------------------------------- scaling with context length
FIT_MAX = 4096


def fits(rows):
    n = np.array([r["prefix_tokens"] for r in rows], float)
    s = rows[0]["suffix_tokens"]
    N = n + s
    unc = np.array([r["uncached_ms_median"] for r in rows])
    cac = np.array([r["cached_ms_median"] for r in rows])
    dec = np.array([r["decode_ms_median"] for r in rows])
    # uncached: T = a + b N + c N^2 ;  cached: T = alpha + gamma n ;  decode: T = d0 + d1 (n+s)
    A = np.stack([np.ones_like(N), N, N**2], 1)
    (a0, b1, c2), *_ = np.linalg.lstsq(A, unc, rcond=None)
    (al, ga), *_ = np.linalg.lstsq(np.stack([np.ones_like(n), n], 1), cac, rcond=None)
    (d0, d1), *_ = np.linalg.lstsq(np.stack([np.ones_like(N), N], 1), dec, rcond=None)

    def r2(y, yh):
        return 1 - ((y - yh) ** 2).sum() / ((y - y.mean()) ** 2).sum()

    return {
        "suffix_tokens": s,
        "uncached": {"a_ms": a0, "b_ms_per_token": b1, "c_ms_per_token2": c2,
                     "r2": r2(unc, A @ [a0, b1, c2])},
        "cached": {"alpha_ms": al, "gamma_ms_per_prefix_token": ga,
                   "r2": r2(cac, al + ga * n)},
        "decode": {"d0_ms": d0, "d1_ms_per_token": d1, "r2": r2(dec, d0 + d1 * N)},
    }


def fig_scaling() -> dict:
    d = load("kv_scaling.json")
    rows = d["rows"]
    f = fits([r for r in rows if r["prefix_tokens"] <= FIT_MAX])  # fit range; 6-8k shown, not fitted
    n = np.array([r["prefix_tokens"] for r in rows], float)
    s = f["suffix_tokens"]
    unc = np.array([r["uncached_ms_median"] for r in rows])
    cac = np.array([r["cached_ms_median"] for r in rows])
    grid = np.linspace(n.min(), n.max(), 200)
    u, c = f["uncached"], f["cached"]

    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDE, 2.1))
    a.plot(grid, u["a_ms"] + u["b_ms_per_token"] * (grid + s) + u["c_ms_per_token2"] * (grid + s) ** 2,
           color=NEUTRAL, lw=1, ls="-", zorder=2)
    a.plot(grid, c["alpha_ms"] + c["gamma_ms_per_prefix_token"] * grid, color=BLUE, lw=1, zorder=2)
    a.scatter(n, unc, s=14, color=NEUTRAL, edgecolor="white", lw=0.6, zorder=3, label=f"No cache: prefill $n+{s}$ tokens")
    a.scatter(n, cac, s=14, color=BLUE, edgecolor="white", lw=0.6, zorder=3, label=f"Prefix cache: prefill {s} tokens")
    a.axvline(1118, color=ORANGE, lw=0.8, ls=(0, (3, 2)))
    a.annotate("R2 prompt\n(1,118 tokens)", (1118, unc.max() * 0.45), xytext=(-4, 0),
               textcoords="offset points", ha="right", fontsize=6.5, color=INK2)
    a.set_xlabel("Cached prefix length $n$ (tokens)")
    a.set_ylabel("Forward pass to first logits (ms)")
    a.set_title("(a) Prefill time vs. prefix length", loc="left")
    a.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="none", framealpha=1)

    sp = unc / cac
    bound = (grid + s) / s
    model = (u["a_ms"] + u["b_ms_per_token"] * (grid + s) + u["c_ms_per_token2"] * (grid + s) ** 2) / (
        c["alpha_ms"] + c["gamma_ms_per_prefix_token"] * grid)
    b.plot(grid, bound, color=MUTED, lw=0.9, ls=(0, (3, 2)), label="Compute bound $(n+s)/s$")
    b.plot(grid, model, color=BLUE, lw=1, label="Fitted cost model")
    b.scatter(n, sp, s=14, color=BLUE, edgecolor="white", lw=0.6, zorder=3, label="Measured")
    b.set_yscale("log")
    b.set_xscale("log")
    b.set_xticks([128, 256, 512, 1024, 2048, 4096, 8192],
                 ["128", "256", "512", "1k", "2k", "4k", "8k"])
    b.set_yticks([2, 5, 10, 20, 50, 100, 200], ["2", "5", "10", "20", "50", "100", "200"])
    b.minorticks_off()
    b.set_xlabel("Cached prefix length $n$ (tokens, log)")
    b.set_ylabel("Speed-up (×, log)")
    b.set_title(f"(b) Speed-up of cached prefill, $s={s}$", loc="left")
    b.legend(loc="upper left")
    fig.tight_layout(w_pad=2.5)
    save(fig, "scaling")
    return f


def fig_memory(model_cfg) -> None:
    d = load("kv_scaling.json")
    rows = d["rows"]
    n = np.array([r["prefix_tokens"] for r in rows], float)
    L, Hkv, dh = model_cfg["num_hidden_layers"], model_cfg["num_key_value_heads"], model_cfg["head_dim"]
    per_tok = 2 * L * Hkv * dh * 2  # bytes
    grid = np.arange(1, n.max() + 1)
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDE, 1.95))
    a.plot(grid, per_tok * grid / 2**20, color=MUTED, lw=0.9, ls=(0, (3, 2)), label="$2LH_{kv}d_h b\\,n$")
    a.step(grid, per_tok * np.ceil(grid / 256) * 256 / 2**20, where="post", color=BLUE, lw=1,
           label="256-token steps")
    a.scatter(n, [r["kv_bytes"] / 2**20 for r in rows], s=14, color=ORANGE, edgecolor="white", lw=0.6,
              zorder=3, label="Measured")
    a.set_xlabel("Cached tokens $n$")
    a.set_ylabel("KV cache size (MiB)")
    a.set_title("(a) KV cache memory", loc="left")
    a.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="none", framealpha=1)

    dec = [r["decode_ms_median"] for r in rows]
    load_ms = [r["load_ms_median"] for r in rows]
    b.plot(n, dec, color=BLUE, lw=1, marker="o", ms=3.5, mec="white", mew=0.6, label="Decode one token")
    b.plot(n, load_ms, color=AQUA, lw=1, marker="s", ms=3.5, mec="white", mew=0.6,
           label="Load prefix cache from disk")
    b.set_xlabel("Context length $n$ (tokens)")
    b.set_ylabel("Time (ms)")
    b.set_title("(b) Decode step and cache load time", loc="left")
    b.legend(loc="upper left")
    fig.tight_layout(w_pad=2.5)
    save(fig, "memory")


# ---------------------------------------------------------------- accuracy & ablation
def grouped_hbar(ax, groups, labels=("Intent accuracy", "Parameter accuracy"),
                 colors=(BLUE, ORANGE, AQUA)):
    """groups: (name, v1, v2, ...); one bar per value, series in fixed colour order."""
    ys = np.arange(len(groups))[::-1] * 1.0
    k = len(groups[0]) - 1
    h = 0.68 / k
    for y, (_name, *vals) in zip(ys, groups, strict=True):
        for i, v in enumerate(vals):
            off = (k - 1) / 2 * h - i * h
            b = ax.barh(y + off, v, height=h - 0.02, color=colors[i],
                        label=labels[i] if y == ys[0] else None)
            label_bars(ax, b, lambda w: f"{w * 100:.1f}%")
    ax.set_yticks(ys, [g[0] for g in groups])
    ax.set_xlim(0, 1.14)
    ax.set_ylim(ys[-1] - 0.6, ys[0] + 0.75)  # room between the top bar label and the legend
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"])
    ax.grid(axis="y", visible=False)


def fig_accuracy() -> None:
    sets = [("Dev (40)", "eval_mlx_r2.json"), ("Fresh, before tuning (24)", "eval_fresh_before.json"),
            ("Fresh, final (24)", "eval_fresh.json")]
    if (ART / "eval_test.json").exists():
        sets.append(("Test (60)", "eval_test.json"))
    groups = []
    for name, f in sets:
        r = load(f)
        groups.append((name, r["accuracy"], r["param_accuracy"]))
    fig, ax = plt.subplots(figsize=(COL, 0.45 * len(groups) + 0.4))
    grouped_hbar(ax, groups)
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=2, handlelength=1)
    save(fig, "accuracy")


ABLATION_ORDER = [  # (few_shot, constraint) -> label
    ((False, "none"), "No examples, free"), ((False, "intent"), "No examples, intent mask"),
    ((False, "json"), "No examples, JSON grammar"), ((True, "none"), "Few-shot, free"),
    ((True, "intent"), "Few-shot, intent mask"), ((True, "json"), "Few-shot, JSON (R2)"),
]


def ablation_rows() -> tuple[list[str], dict]:
    """split -> {(few_shot, constraint): row} from training/ablation.py."""
    splits = [s for s in ("dev", "fresh", "test") if (ART / f"ablation_{s}.json").exists()]
    return splits, {s: {(r["few_shot"], r["constraint"]): r for r in load(f"ablation_{s}.json")}
                    for s in splits}


def fig_ablation() -> None:
    splits, rows = ablation_rows()
    names = {"dev": "Dev (40)", "fresh": "Fresh (24)", "test": "Test (60)"}
    groups = [(label, *[rows[s][key]["param_acc"] for s in splits]) for key, label in ABLATION_ORDER]
    fig, ax = plt.subplots(figsize=(COL, 3.3))
    grouped_hbar(ax, groups, labels=[names[s] for s in splits])
    ax.legend(loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=3, handlelength=1)
    ax.set_xlabel("Exact decision accuracy (intent and parameters)")
    save(fig, "ablation")


def fig_confusion() -> None:
    labels = ["git_status", "git_diff_summary", "search_files", "read_file", "open_app",
              "remember_preference", "recall_preference", "answer_question", "general_help",
              "clarify_request", "unsupported"]
    M = np.zeros((len(labels), len(labels)), int)
    files = [f for f in ("eval_mlx_r2.json", "eval_fresh.json", "eval_test.json") if (ART / f).exists()]
    for f in files:
        for c in load(f)["cases"]:
            M[labels.index(c["expected"]), labels.index(c["predicted"])] += 1
    fig, ax = plt.subplots(figsize=(COL, 3.0))
    norm = M / np.maximum(M.sum(1, keepdims=True), 1)
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("seq", ["#f7f9fc", "#b7d3f6", "#5598e7", "#1c5cab", "#0d366b"])
    ax.imshow(norm, cmap=cmap, vmin=0, vmax=1)
    for i in range(len(labels)):
        for j in range(len(labels)):
            if M[i, j]:
                ax.text(j, i, str(M[i, j]), ha="center", va="center", fontsize=6.5,
                        color="white" if norm[i, j] > 0.55 else INK)
    short = [lbl.replace("_preference", "_pref").replace("_summary", "") for lbl in labels]
    ax.set_xticks(range(len(labels)), short, rotation=55, ha="right")
    ax.set_yticks(range(len(labels)), short)
    ax.set_xlabel("Predicted intent")
    ax.set_ylabel("Expected intent")
    ax.grid(False)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    save(fig, "confusion")


def fig_latency() -> None:
    fig, ax = plt.subplots(figsize=(COL, 1.9))
    sets = [("eval_mlx_r2.json", "Dev", BLUE), ("eval_fresh.json", "Fresh", ORANGE),
            ("eval_test.json", "Test", AQUA)]
    for f, name, c in [x for x in sets if (ART / x[0]).exists()]:
        cases = load(f)["cases"][1:]  # first case includes Metal kernel compilation
        for key, ls in (("latency_ms", "-"), ("ttft", (0, (3, 2)))):
            v = np.sort([cc["latency_ms"] if key == "latency_ms" else cc["metrics"]["ttft_ms"] for cc in cases])
            ax.step(v, np.arange(1, len(v) + 1) / len(v), where="post", color=c, lw=1, ls=ls,
                    label=f"{name}: {'decision latency' if key == 'latency_ms' else 'TTFT'}")
    ax.set_xscale("log")
    ax.set_xticks([50, 100, 200, 300, 500], ["50", "100", "200", "300", "500"])
    ax.minorticks_off()
    ax.set_xlabel("Milliseconds (log scale)")
    ax.set_ylabel("Fraction of requests")
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=2, fontsize=6.5, handlelength=1.8)
    save(fig, "latency")


def fig_kv_variants() -> None:
    p = ART / "kv_variants.json"
    if not p.exists():
        print("skip kv_variants figure")
        return
    d = json.load(open(p))
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDE, 2.0), gridspec_kw={"width_ratios": [1, 1.25]})
    micro = d["micro"]
    ns = sorted({r["n"] for r in micro})
    for bits, c in ((16, BLUE), (8, ORANGE), (4, AQUA)):
        rows = sorted((r for r in micro if r["kv_bits"] == bits), key=lambda r: r["n"])
        a.plot([r["n"] for r in rows], [r["kv_mb"] for r in rows], marker="o", ms=3.5, lw=1.2,
               color=c, label=f"{bits}-bit" if bits != 16 else "16-bit (default)")
    a.set_xscale("log", base=2)
    a.set_xticks(ns, [f"{n:,}" for n in ns])
    a.minorticks_off()
    a.set_xlabel("Cached context (tokens)")
    a.set_ylabel("KV cache (MB)")
    a.set_title("(a) KV size; decode and prefill time unchanged", loc="left")
    a.legend(loc="upper left", handlelength=1.2)
    e = d["e2e"]
    order = [("prefix/kv16", "16-bit prefix (R2)"), ("prefix/kv8", "8-bit prefix"),
             ("prefix/kv4", "4-bit prefix"), ("none/kv16/win0", "No cache, full window"),
             ("none/kv16/win1024", "Window 1,024"), ("none/kv16/win512", "Window 512"),
             ("none/kv16/win256", "Window 256")]
    ys = np.arange(len(order))[::-1]
    vals = [e[k]["exact_accuracy"] for k, _ in order]
    bars = b.barh(ys, vals, height=0.62, color=BLUE)
    label_bars(b, bars, lambda w: f"{w * 100:.1f}%")
    b.set_yticks(ys, [n for _, n in order])
    b.set_xlim(0, 1.12)
    b.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"])
    b.grid(axis="y", visible=False)
    b.set_title("(b) Routing accuracy, dev + fresh (64)", loc="left")
    fig.tight_layout(w_pad=2.0)
    save(fig, "kv_variants")


def fig_conversation() -> None:
    p = ART / "conversation_bench.json"
    if not p.exists():
        print("skip conversation figure")
        return
    d = json.load(open(p))["ttft_by_turn"]
    series = [("prefix/sliding", "Sliding history, prefix cache (default)", BLUE, "-"),
              ("conversation/sliding", "Sliding + conversation reuse", ORANGE, "-"),
              ("conversation/block", "Block + conversation reuse", AQUA, "-"),
              ("prefix/block", "Block history, prefix cache", YELLOW, "-"),
              ("prefix/none", "No history", NEUTRAL, (0, (3, 2)))]
    fig, ax = plt.subplots(figsize=(COL, 2.2))
    for key, name, c, ls in series:
        if key not in d:
            continue
        turns = sorted(int(t) for t in d[key])
        ax.plot(turns, [d[key][str(t)] for t in turns], color=c, lw=1.2, ls=ls, marker="o", ms=2.8,
                label=name)
    ax.set_xlabel("Turn in the session")
    ax.set_ylabel("Median TTFT (ms)")
    ax.set_ylim(bottom=0)
    ax.set_xticks(range(1, 11))
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=2, fontsize=6, handlelength=1.6)
    save(fig, "conversation")


def fig_voice() -> None:
    p = ART / "voice_bench.json"
    if not p.exists():
        print("skip voice figure (no artifacts/voice_bench.json)")
        return
    d = json.load(open(p))
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDE, 1.85))
    stt = d["stt"]
    a.scatter([r["audio_s"] for r in stt], [r["ms"] for r in stt], s=16, color=BLUE, edgecolor="white",
              lw=0.6, zorder=3)
    a.set_xlabel("Utterance length (s)")
    a.set_ylabel("Whisper-small latency (ms)")
    a.set_title(f"(a) Speech-to-text, median RTF {d['summary']['stt_rtf_median']:.2f}", loc="left")
    tts = d["tts"]
    b.scatter([r["audio_s"] for r in tts], [r["ms"] for r in tts], s=16, color=AQUA, edgecolor="white",
              lw=0.6, zorder=3)
    b.set_xlabel("Synthesized audio length (s)")
    b.set_ylabel("Kokoro-82M latency (ms)")
    b.set_title(f"(b) Text-to-speech, median RTF {d['summary']['tts_rtf_median']:.2f}", loc="left")
    for ax in (a, b):
        ax.set_xlim(left=0)
        ax.set_ylim(bottom=0)
    fig.tight_layout(w_pad=2.5)
    save(fig, "voice")


def fig_f1() -> None:
    sets = [("Dev", "eval_mlx_r2.json", BLUE), ("Fresh", "eval_fresh.json", ORANGE),
            ("Test", "eval_test.json", AQUA)]
    sets = [(n, load(f)["per_intent_f1"], c) for n, f, c in sets if (ART / f).exists()]
    allk = set().union(*(f1 for _, f1, _ in sets))
    names = sorted(allk, key=lambda k: (sum(f1.get(k, 0) for _, f1, _ in sets), k))
    fig, ax = plt.subplots(figsize=(COL, 3.0))
    ys = np.arange(len(names))
    h = 0.78 / len(sets)
    for i, (label, f1, c) in enumerate(sets):
        off = (len(sets) - 1) / 2 * h - i * h
        ax.barh(ys + off, [f1.get(k, math.nan) for k in names], height=h - 0.02, color=c, label=label)
        for y, k in zip(ys, names, strict=True):  # make zero and missing values visible
            v = f1.get(k)
            if v is None or v == 0:
                ax.text(0.01, y + off, "n/a" if v is None else "0.00", va="center", fontsize=5.5,
                        color=INK2)
    ax.set_yticks(ys, [k.replace("_preference", "_pref") for k in names])
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("F1 score")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=3, handlelength=1)
    save(fig, "f1")


def fig_lora() -> None:
    """(a) LoRA loss curve, (b) exact accuracy base vs adapter per set."""
    if not (ART / "lora_compare.json").exists() or not (ART / "lora_train.json").exists():
        return
    t, r = load("lora_train.json"), load("lora_compare.json")["results"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDE, 3.0), gridspec_kw={"width_ratios": [1, 1.25]})
    tr, va = np.array(t["train_loss"]), np.array(t["val_loss"])
    a.plot(tr[:, 0], tr[:, 1], color=MUTED, lw=1, label="Train loss (every 10 steps)")
    a.plot(va[:, 0], va[:, 1], color=BLUE, lw=2, ls="-", marker="o", ms=4, mec="white", mew=0.6,
           label="Validation loss (70 held-out)")
    a.set_yscale("log")
    a.set_xlabel("Training step")
    a.set_ylabel("Masked cross-entropy (log)")
    a.set_title("(a) LoRA training, r = 8, last 8 layers", loc="left")
    a.legend(loc="upper right")
    sets = [("dev", "Dev (40)"), ("fresh", "Fresh (24)"), ("test", "Test (60)")]

    def pooled(key):
        ok = sum(sum(r[key][s]["ok"]) for s, _ in sets)
        return ok / sum(r[key][s]["n"] for s, _ in sets)

    groups = [(name, r["base/none"][s]["exact"], r["base/json"][s]["exact"],
               r["adapter/json"][s]["exact"]) for s, name in sets]
    groups.append(("All (124)", pooled("base/none"), pooled("base/json"), pooled("adapter/json")))
    grouped_hbar(b, groups, labels=("Base, free decoding", "Base, JSON grammar", "LoRA adapter"))
    b.set_xlabel("Exact accuracy (intent and parameters)")
    b.set_title("(b) Base model vs. LoRA adapter", loc="left")
    b.legend(loc="lower center", bbox_to_anchor=(0.45, 1.08), ncol=3, handlelength=1)
    fig.tight_layout(w_pad=2.5)
    save(fig, "lora")


def fig_lora_rank() -> None:
    """(a) exact accuracy vs log10(# trainable params); (b) energy of dW in its top directions."""
    if not (ART / "lora_sweep.json").exists() or not (ART / "lora_subspace.json").exists():
        return
    d, sub = load("lora_sweep.json"), load("lora_subspace.json")
    runs = sorted(d["runs"].values(), key=lambda r: r["params"])
    x = np.log10([r["params"] for r in runs])
    sets = [("dev", "Dev (40)", BLUE, "o"), ("fresh", "Fresh (24)", ORANGE, "s"),
            ("test", "Test (60)", AQUA, "^")]
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDE, 2.5))
    for key, name, col, mk in sets:
        a.plot(x, [r["eval"][key]["exact"] for r in runs], color=col, lw=1.2, ls="-", marker=mk,
               ms=4, mec="white", mew=0.5, label=name)
    n = sum(runs[0]["eval"][k]["n"] for k, *_ in sets)
    pooled = [sum(r["eval"][k]["exact"] * r["eval"][k]["n"] for k, *_ in sets) / n for r in runs]
    a.plot(x, pooled, color=INK, lw=2, ls="-", marker="D", ms=4, mec="white", mew=0.5,
           label="All (124)")
    base = sum(d["base"][k]["exact"] * d["base"][k]["n"] for k, *_ in sets) / n
    a.axhline(base, color=MUTED, lw=0.9, ls=(0, (3, 2)))
    a.annotate(f"base model, 0 trained ({base:.1%})", (x[0], base), xytext=(0, -9),
               textcoords="offset points", fontsize=6.5, color=INK2)
    a.set_xticks(x, [f"{np.log10(r['params']):.2f}\nr={r['rank']}\n{r['params'] / 1e6:.2g}M"
                     for r in runs])
    a.set_ylim(0.75, 1.03)
    a.set_yticks([0.8, 0.85, 0.9, 0.95, 1.0], ["80%", "85%", "90%", "95%", "100%"])
    a.set_xlabel("log$_{10}$ # trainable parameters")
    a.set_ylabel("Exact accuracy")
    a.set_title("(a) Accuracy vs. adapter size (8 layers, 700 steps)", loc="left")
    a.legend(loc="lower left", ncol=2)
    mods = [("self_attn.q_proj", "$W_q$", BLUE), ("self_attn.v_proj", "$W_v$", ORANGE),
            ("mlp.down_proj", "$W_{down}$", AQUA)]
    for m, name, col in mods:
        e = sub["summary"][m]["energy_cum_b_mean"]
        b.plot(np.arange(1, len(e) + 1), e, color=col, lw=1.4, ls="-", label=f"{name}, r = 64 adapter")
    rng = np.random.default_rng(0)
    ra = np.linalg.qr(rng.standard_normal((2048, 64)))[1]
    sv = np.linalg.svd(ra @ rng.standard_normal((64, 2048)), compute_uv=False) ** 2
    b.plot(np.arange(1, 65), np.cumsum(sv) / sv.sum(), color=MUTED, lw=1, ls=(0, (3, 2)),
           label="random rank-64 matrix")
    b.axvline(8, color=INK2, lw=0.6, ls=":")
    b.set_xscale("log", base=2)
    b.set_xticks([1, 2, 4, 8, 16, 32, 64], ["1", "2", "4", "8", "16", "32", "64"])
    b.set_ylim(0, 1.02)
    b.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"])
    b.set_xlabel("Top-$k$ singular directions of $\\Delta W$ (log$_2$)")
    b.set_ylabel("Share of $\\|\\Delta W\\|_F^2$")
    b.set_title("(b) Energy of the r = 64 update (mean over layers)", loc="left")
    b.legend(loc="lower right")
    fig.tight_layout(w_pad=2.5)
    save(fig, "lora_rank")


def fig_lora_subspace() -> None:
    """Hu et al. Fig. 3 analogue: phi(A_{r=8}, A_{r=64}, i, j), last adapted layer."""
    if not (ART / "lora_subspace.json").exists():
        return
    sub = load("lora_subspace.json")
    h = sub["heatmaps"]
    panels = [("self_attn.q_proj", "$\\phi$ on $A$, $\\Delta W_q$"),
              ("self_attn.v_proj", "$\\phi$ on $A$, $\\Delta W_v$"),
              ("self_attn.q_proj:dW", "$\\phi$ on output directions of $\\Delta W_q$"),
              ("self_attn.v_proj:dW", "$\\phi$ on output directions of $\\Delta W_v$"),
              ("random", "random Gaussian $A$ (baseline)")]
    vmax = max(np.max(h[k]) for k, _ in panels)
    fig, axes = plt.subplots(len(panels), 1, figsize=(WIDE, 5.0), sharex=True,
                             gridspec_kw={"hspace": 0.6})
    im = None
    for ax, (k, title) in zip(axes, panels, strict=True):
        m = np.array(h[k])
        im = ax.imshow(m, aspect="auto", cmap="Blues", vmin=0, vmax=vmax,
                       extent=(0.5, m.shape[1] + 0.5, m.shape[0] + 0.5, 0.5))
        ax.set_yticks([1, 4, 8])
        ax.set_ylabel("$i$")
        ax.set_title(title + f"   (max {m.max():.3f})", loc="left", fontsize=7)
        ax.grid(False)
    axes[-1].set_xticks([1, 8, 16, 24, 32, 40, 48, 56, 64])
    axes[-1].set_xlabel("$j$ (top-$j$ directions of the r = 64 adapter)")
    fig.colorbar(im, ax=axes, fraction=0.02, pad=0.01, label="$\\phi(i, j)$")
    save(fig, "lora_subspace")


# ---------------------------------------------------------------- R2 vs. llama.cpp, and error outcomes
def fig_comparison() -> None:
    """(a) prefix cost by situation, R2 vs. Ollama; (b) error outcomes of all 435 requests."""
    kv = load("kv_bench.json")["modes"]
    ol = load("ollama/bench_json.json")
    restart = load("restart_bench.json")["summary"]

    def stage(cond: str, name: str) -> float:
        return restart[cond]["stages"][name]["mean"]

    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDE, 1.85), gridspec_kw={"width_ratios": [1.3, 0.8]})

    rows = [  # (label, [(value, color, segment name)])
        ("R2, no cache", [(kv["none"]["ttft_ms_mean"], NEUTRAL, None)]),
        ("R2, warm prefix", [(kv["prefix"]["ttft_ms_mean"], BLUE, None)]),
        ("R2, after restart", [(stage("cached", "prefix"), AQUA, "cache load"),
                               (stage("cached", "first_token"), BLUE, None)]),
        ("Ollama, warm prefix", [(ol["warm"]["ttft_ms"]["mean"], ORANGE, None)]),
        ("Ollama, after unload", [(ol["restart"]["ttft_minus_load_ms"]["mean"], ORANGE, None)]),
    ]
    ys = np.arange(len(rows))[::-1]
    for y, (_lab, segs) in zip(ys, rows, strict=True):
        left = 0.0
        for v, c, _n in segs:
            a.barh(y, v, left=left, height=0.5, color=c)
            left += v
        a.annotate(f"{left:,.0f} ms", (left, y), xytext=(3, 0), textcoords="offset points",
                   va="center", fontsize=7, color=INK)
    a.set_yticks(ys, [r[0] for r in rows])
    a.set_xlim(0, 2350)
    a.set_xlabel("Time to first token, model load excluded (ms)")
    a.grid(axis="y", visible=False)
    a.set_title("(a) Same model and prompt, 20 requests (mean)", loc="left")

    sm = load("soft_metrics_r4.json")
    cfgs = [("base/json", "R2 base"), ("ollama/json", "Ollama"), ("adapter/json", "R2 + LoRA")]
    cats = [("near_miss", "near miss", AQUA), ("safe_stop", "safe stop", NEUTRAL),
            ("wrong_readonly", "wrong read-only", YELLOW), ("wrong_gated", "wrong, gated", ORANGE),
            ("missed_refusal", "missed refusal", VIOLET)]
    ys = np.arange(len(cfgs))[::-1]
    for y, (k, _lab) in zip(ys, cfgs, strict=True):
        left = 0
        for ck, _cl, cc in cats:
            v = sm[k]["outcomes"][ck]
            if v:
                b.barh(y, v, left=left, height=0.5, color=cc)
                left += v
        b.annotate(f"{left} errors", (left, y), xytext=(3, 0), textcoords="offset points",
                   va="center", fontsize=7, color=INK)
    b.set_yticks(ys, [c[1] for c in cfgs])
    b.set_xlim(0, 95)
    b.set_xlabel("Errors among 435 requests (JSON grammar on)")
    b.grid(axis="y", visible=False)
    b.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in cats],
             labels=[lab for _, lab, _ in cats], loc="center left", bbox_to_anchor=(1.0, 0.5),
             fontsize=6.5, handlelength=1, borderaxespad=0.2)
    b.set_title("(b) Outcome of each error", loc="left")
    fig.tight_layout(w_pad=2.0)
    save(fig, "comparison")


# ---------------------------------------------------------------- what a restart costs
def fig_restart() -> None:
    """Stages of a real restart: the whole start-up, and the part that the cache changes."""
    r = load("restart_bench.json")["summary"]
    conds = [("cached", "saved cache, in page cache"), ("cold", "saved cache, read from disk"),
             ("absent", "no saved cache")]
    ys = np.arange(3)[::-1]
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDE, 1.6), gridspec_kw={"wspace": 0.12})
    groups = [("process + imports", ("interpreter", "imports"), NEUTRAL),
              ("model load", ("model_load", "fingerprint", "prompt"), YELLOW),
              ("grammar", ("grammar",), VIOLET),
              ("KV prefix", ("prefix", "save"), AQUA), ("first token", ("first_token",), BLUE)]
    for ax, use in ((a, groups), (b, groups[3:])):
        for y, (c, _lab) in zip(ys, conds, strict=True):
            left = 0.0
            for lab, names, color in use:
                v = sum(r[c]["stages"][n]["mean"] for n in names if ax is a or n != "save")
                ax.barh(y, v, left=left, height=0.55, color=color,
                        label=lab if y == ys[0] else None)
                left += v
            ax.annotate(f"{left:,.0f} ms", (left, y), xytext=(3, 0), textcoords="offset points",
                        va="center", fontsize=7, color=INK)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("Time (ms)")
    a.set_yticks(ys, [c[1] for c in conds])
    b.set_yticks(ys, [])
    a.set_xlim(0, 4900)
    b.set_xlim(0, 1850)
    a.set_title("(a) Process start to first token", loc="left")
    b.set_title("(b) KV prefix and first token only", loc="left")
    fig.legend(*a.get_legend_handles_labels(), loc="lower center", ncol=5,
               bbox_to_anchor=(0.5, -0.24))
    save(fig, "restart")


def _splits() -> dict[str, dict[str, list[bool]]]:
    """Per configuration and set: was each request exactly right? (all revision-4 sets)"""
    res = load("compare_r4.json")["results"]
    ok = {c: {s: list(map(bool, r["ok"])) for s, r in by.items()} for c, by in res.items()}
    for c in ("json", "none"):
        ok[f"ollama/{c}"] = {
            s: [x["intent_ok"] and x["params_ok"]
                for x in load(f"ollama/eval_{s}_{c}.json")["cases"]]
            for s in ok["base/json"]}
    return ok


def write_accuracy() -> None:
    """Rows of the main accuracy table and the accuracy macros, from the stored predictions."""
    import sys

    sys.path.insert(0, str(ROOT / "training"))
    from compare_lora import mcnemar_exact
    from narrow_ai.evaluation.multistep import wilson
    from soft_metrics import GROUPS

    ok, sm = _splits(), load("soft_metrics_r4.json")
    names = {"base": "R2 base (MLX)", "ollama": "Ollama (llama.cpp)", "adapter": "R2 + LoRA (MLX)"}
    key = {"base": "Base", "ollama": "Oll", "adapter": "Lora"}

    def group(cfg: str, g: str) -> list[bool]:
        return [x for s in GROUPS[g] for x in ok[cfg][s]]

    def pct(v: list[bool]) -> str:
        return f"{100 * sum(v) / len(v):.1f}"

    def ptex(p: float) -> str:
        return "<0.0001" if p < 1e-4 else f"{p:.4f}" if p < 0.01 else f"{p:.2g}"

    rows, mac = [], {"NAll": str(len(group("base/json", "all"))),
                     "NExt": str(len(group("base/json", "extended"))),
                     "NMas": str(len(group("base/json", "massive"))),
                     "NAut": str(len(group("base/json", "authored")))}
    for m in ("base", "ollama", "adapter"):
        for c in ("none", "json"):
            cfg = f"{m}/{c}"
            allv = group(cfg, "all")
            lo, hi = (100 * x for x in wilson(sum(allv), len(allv)))
            b = group(f"base/{c}", "all")
            only_b = sum(x and not y for x, y in zip(b, allv, strict=True))
            only_m = sum(y and not x for x, y in zip(b, allv, strict=True))
            p = mcnemar_exact(only_b, only_m)
            rows.append(" & ".join([
                names[m], c, pct(group(cfg, "original")), pct(group(cfg, "extended")),
                pct(group(cfg, "massive")), pct(group(cfg, "authored")),
                f"{pct(allv)} [{lo:.1f}, {hi:.1f}]", f"{sm[cfg]['macro_f1']:.3f}",
                f"{sm[cfg]['graded']:.3f}", f"{100 * sm[cfg]['useful_strict']:.1f}",
                "--" if m == "base" else f"${ptex(p)}$"]) + " \\\\")
            if c == "json":
                k = key[m]
                o = sm[cfg]["outcomes"]
                mac |= {
                    f"{k}Orig": pct(group(cfg, "original")), f"{k}Ext": pct(group(cfg, "extended")),
                    f"{k}Mas": pct(group(cfg, "massive")), f"{k}Aut": pct(group(cfg, "authored")),
                    f"{k}All": pct(allv), f"{k}CI": f"{lo:.1f}--{hi:.1f}", f"{k}P": ptex(p),
                    f"{k}Fixed": str(only_m), f"{k}Broken": str(only_b),
                    f"{k}Err": str(len(allv) - sum(allv)), f"{k}Near": str(o["near_miss"]),
                    f"{k}Safe": str(o["safe_stop"]), f"{k}Read": str(o["wrong_readonly"]),
                    f"{k}Gated": str(o["wrong_gated"]), f"{k}Missed": str(o["missed_refusal"]),
                    f"{k}Strict": f"{100 * sm[cfg]['useful_strict']:.1f}",
                    f"{k}Intent": f"{100 * sm[cfg]['intent_acc']:.1f}",
                    f"{k}NoChange": f"{100 * sm[cfg]['harmless']:.1f}"}
    res = load("compare_r4.json")["results"]["adapter/json"]["massive"]["cases"]
    prob = mac["LoraP"]
    mac["LoraPrel"] = prob if prob.startswith("<") else f"={prob}"
    mac["LoraGain"] = f"{float(mac['LoraAll']) - float(mac['BaseAll']):.1f}"
    mac["NOrig"] = str(len(group("base/json", "original")))
    mac["LoraRecall"] = str(sum(x["predicted"] == "recall_preference" for x in res))
    mac["LoraMasErr"] = str(sum(not x["ok"] for x in res))
    head = "% Generated by paper/make_figures.py from artifacts/. Do not edit.\n"
    (OUT / "accuracy_rows.tex").write_text(head + "\n".join(rows) + "\n")
    (OUT / "accuracy_numbers.tex").write_text(
        head + "".join(f"\\newcommand{{\\n{k}}}{{{v}}}\n" for k, v in mac.items()))
    print("wrote paper/figures/accuracy_rows.tex, accuracy_numbers.tex")


def write_hardware() -> None:
    """Macros for the second machine: R2 and SGLang on a Tesla T4."""
    d = "hardware/cloud-gpu/"
    raw = load(d + "kv_bench.json")["raw"]
    r = load(d + "restart_bench.json")["summary"]
    sg = load(d + "sglang_bench.json")
    here, there = load("compare_r4.json")["results"], load(d + "compare.json")["results"]

    def i(x: float) -> str:
        return f"{x:,.0f}".replace(",", "{,}")

    # Medians: the first in-memory request took 34 s, because MLX compiled GPU code during it.
    none, warm = (float(np.median(raw[m]["ttft_ms"])) for m in ("none", "prefix"))
    ready = {c: r[c]["prefix_plus_first_token_ms"]["mean"] for c in r}
    mac = {
        "HwNone": i(none), "HwWarm": i(warm), "HwSpeed": f"{none / warm:.1f}",
        "HwOutlierS": f"{max(raw['prefix']['ttft_ms']) / 1000:.0f}",
        "HwReady": i(ready["cached"]), "HwReadyCold": i(ready["cold"]),
        "HwAbsent": i(ready["absent"]), "HwRatio": f"{ready['absent'] / ready['cached']:.1f}",
        "HwSpawnS": f"{r['cached']['spawn_to_first_token_ms']['mean'] / 1000:.1f}",
        "HwSpawnAbsentS": f"{r['absent']['spawn_to_first_token_ms']['mean'] / 1000:.1f}",
        "SgWarm": i(sg["warm_ttft_ms"]["mean"]), "SgRestart": i(sg["restart_ttft_ms"]["mean"]),
        "SgSaved": i(sg["restart_ttft_ms"]["mean"] - sg["warm_ttft_ms"]["mean"]),
        "SgStartS": i(sg["server_start_ms"]["mean"] / 1000),
    }
    for cfg, k in (("base/json", "Base"), ("adapter/json", "Lora")):
        a = [x for s in there[cfg] for x in here[cfg][s]["cases"]]
        b = [x for s in there[cfg] for x in there[cfg][s]["cases"]]
        mac[f"Hw{k}"] = f"{100 * sum(x['ok'] for x in b) / len(b):.1f}"
        mac[f"HwSame{k}"] = str(sum(
            (x["predicted"], x["parameters"]) == (y["predicted"], y["parameters"])
            for x, y in zip(a, b, strict=True)))
    (OUT / "hardware_numbers.tex").write_text(
        "% Generated by paper/make_figures.py from artifacts/hardware/. Do not edit.\n"
        + "".join(f"\\newcommand{{\\n{k}}}{{{v}}}\n" for k, v in mac.items()))
    print("wrote paper/figures/hardware_numbers.tex")


def write_numbers() -> None:
    """Timing macros for both papers, so that no measured time is typed by hand."""
    import sys

    sys.path.insert(0, str(ROOT / "training"))
    from soft_metrics import param_score

    kv = load("kv_bench.json")
    r = load("restart_bench.json")["summary"]
    ol = load("ollama/bench_json.json")
    cm = load("cost_model.json")
    va = load("validity_bench.json")["using"]

    def i(x: float) -> str:
        return f"{x:,.0f}".replace(",", "{,}")

    def pm(d: dict) -> str:
        return f"{i(d['mean'])}\\pm{i(d['sd'])}"

    def raw(mode: str, key: str) -> str:
        v = kv["raw"][mode][key]
        return f"{i(np.mean(v))}\\pm{i(np.std(v, ddof=1))}"

    m = kv["modes"]
    st = {c: r[c]["stages"] for c in r}
    ready = {c: r[c]["prefix_plus_first_token_ms"] for c in r}
    oll_cold, oll_warm = ol["restart"]["ttft_minus_load_ms"], ol["warm"]["ttft_ms"]
    nums = {
        "TNone": i(m["none"]["ttft_ms_mean"]), "TWarm": i(m["prefix"]["ttft_ms_mean"]),
        "TPers": i(m["persistent"]["ttft_ms_mean"]),
        "TNonePM": raw("none", "ttft_ms"), "TWarmPM": raw("prefix", "ttft_ms"),
        "TPersPM": raw("persistent", "ttft_ms"),
        "DNonePM": raw("none", "total_ms"), "DWarmPM": raw("prefix", "total_ms"),
        "DPersPM": raw("persistent", "total_ms"),
        "DNoneS": f"{m['none']['total_ms_mean'] / 1000:.2f}",
        "DWarmS": f"{m['prefix']['total_ms_mean'] / 1000:.2f}",
        "SpeedUp": f"{m['prefix']['ttft_speedup_vs_none']:.1f}",
        "BuildS": f"{m['prefix']['prefix_ms'] / 1000:.2f}",
        "WarmupMs": i(m["persistent"]["setup_ms"]),
        "LoadMs": f"{st['cached']['prefix']['mean']:.1f}",
        "LoadColdMs": i(st["cold"]["prefix"]["mean"]),
        "ValidateMs": f"{r['cached']['validate_ms']['mean']:.1f}",
        "RebuildMs": i(st["absent"]["prefix"]["mean"]),
        "FirstMs": i(st["cached"]["first_token"]["mean"]),
        "FirstColdMs": i(st["cold"]["first_token"]["mean"]),
        "FirstAbsentMs": i(st["absent"]["first_token"]["mean"]),
        "ReadyMs": i(ready["cached"]["mean"]), "ReadyColdMs": i(ready["cold"]["mean"]),
        "ReadyAbsentMs": i(ready["absent"]["mean"]),
        "ReadyPM": pm(ready["cached"]), "ReadyColdPM": pm(ready["cold"]),
        "ReadyAbsentPM": pm(ready["absent"]),
        "ReWarm": i(r["cached"]["ttft_warm_ms"]["mean"]),
        "SpawnS": f"{r['cached']['spawn_to_first_token_ms']['mean'] / 1000:.2f}",
        "SpawnColdS": f"{r['cold']['spawn_to_first_token_ms']['mean'] / 1000:.2f}",
        "SpawnAbsentS": f"{r['absent']['spawn_to_first_token_ms']['mean'] / 1000:.2f}",
        "ImportS": f"{st['cached']['imports']['mean'] / 1000:.1f}",
        "ModelLoadMs": i(st["cached"]["model_load"]["mean"]),
        "GrammarMs": i(st["cached"]["grammar"]["mean"]),
        "SaveMs": i(st["absent"]["save"]["mean"]),
        "SavedS": f"{cm['saved_per_restart_ms'] / 1000:.1f}",
        # The worked example of the metrics table, scored by the real implementation.
        "GradedEx": f"{param_score('', {'pattern': '*.yaml'}, {'pattern': '*.yml'}):.2f}",
        "Trials": str(load("restart_bench.json")["trials"]),
        "OllWarm": i(oll_warm["mean"]), "OllWarmPM": pm(oll_warm),
        "OllCold": i(oll_cold["mean"]), "OllColdPM": pm(oll_cold),
        "OllLoad": i(ol["restart"]["load_ms"]["mean"]),
        "OllTotalS": f"{ol['restart']['ttft_ms']['mean'] / 1000:.2f}",
        "RatioCached": f"{oll_cold['mean'] / ready['cached']['mean']:.0f}",
        "RatioCold": f"{oll_cold['mean'] / ready['cold']['mean']:.0f}",
        "StaleBase": str(va["base"]["decisions_changed"]),
        "StaleAdapter": str(va["adapter"]["decisions_changed"]),
        "StaleBaseIntent": str(va["base"]["intents_changed"]),
        "StaleAdapterIntent": str(va["adapter"]["intents_changed"]),
        "StaleBaseExact": f"{va['base']['exact_matching_cache']} to "
                          f"{va['base']['exact_stale_cache']}",
        "StaleAdapterExact": f"{va['adapter']['exact_matching_cache']} to "
                             f"{va['adapter']['exact_stale_cache']}",
    }
    for r_, w in cm["waiting_s"].items():
        word = {"0": "Zero", "1": "One", "5": "Five", "20": "Twenty"}.get(r_)
        if word:
            nums |= {f"Wait{word}None": f"{w['none']:.1f}", f"Wait{word}Mem": f"{w['in_memory']:.1f}",
                     f"Wait{word}Pers": f"{w['persistent']:.1f}"}
    body = "".join(f"\\newcommand{{\\n{k}}}{{{v}}}\n" for k, v in nums.items())
    (OUT / "numbers.tex").write_text(
        "% Generated by paper/make_figures.py from artifacts/. Do not edit.\n" + body)
    print(f"wrote paper/figures/numbers.tex ({len(nums)} macros)")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig_comparison()
    fig_restart()
    write_numbers()
    write_accuracy()
    write_hardware()
    fig_kv_modes()
    f = fig_scaling()
    cfg = load("kv_scaling.json")["model_config"]
    fig_memory(cfg)
    fig_accuracy()
    fig_ablation()
    fig_confusion()
    fig_latency()
    fig_voice()
    fig_f1()
    fig_kv_variants()
    fig_conversation()
    fig_lora()
    fig_lora_rank()
    fig_lora_subspace()
    (OUT / "fits.json").write_text(json.dumps(f, indent=2))
    print(json.dumps(f, indent=2))


if __name__ == "__main__":
    main()
