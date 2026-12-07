"""The analysis of a training trial: report.md and curves.svg, from metrics.jsonl and trial.json only.

The same text is shown by the dashboard, printed by `dlnet trials report` and returned by the MCP tool
`dlnet_trial_report`, so a person and an AI read the same facts. Every sentence of the analysis comes
from a rule on the numbers (no model call): what was trained, how it ended, whether it overfit, whether
it had converged, how it compares with the design run's estimate.
"""

from __future__ import annotations

import json
import math
from itertools import pairwise
from pathlib import Path

from .trials import Trials, read_metrics

GOOD, BAD, GRID = "#2f7d4f", "#b4442f", "#d9d9d6"


def _fmt(x, nd=4):
    return "—" if x is None else f"{x:.{nd}g}" if isinstance(x, float) else str(x)


def _clock(sec):
    sec = float(sec or 0)
    return (
        f"{sec / 3600:.1f} h"
        if sec >= 3600
        else f"{sec / 60:.1f} min"
        if sec >= 60
        else f"{sec:.1f} s"
    )


def curves_svg(rows: list[dict], title: str = "") -> str:
    """Training loss and validation score per epoch as one self-contained SVG (two panels)."""
    w, h, pad = 720, 260, 38
    panels = [("train_loss", "training loss", BAD), ("val", "validation score", GOOD)]
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" font-family="sans-serif" font-size="11">',
           f'<rect width="{w}" height="{h}" fill="white"/>']  # fmt: skip
    if title:
        out.append(
            f'<text x="{w / 2}" y="16" text-anchor="middle" font-size="12" fill="#333">{title}</text>'
        )
    pw = (w - 3 * pad) / 2
    for i, (key, label, color) in enumerate(panels):
        x0, y0, ph = pad + i * (pw + pad), 30, h - 30 - pad
        pts = [
            (r["epoch"], r[key]) for r in rows if r.get(key) is not None and math.isfinite(r[key])
        ]
        out.append(
            f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="none" stroke="{GRID}"/>'
        )
        out.append(f'<text x="{x0}" y="{y0 - 6}" fill="#555">{label}</text>')
        if len(pts) < 2:
            out.append(
                f'<text x="{x0 + pw / 2}" y="{y0 + ph / 2}" text-anchor="middle" fill="#999">no data yet</text>'
            )
            continue
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        lo, hi = min(ys), max(ys)
        span = (hi - lo) or 1.0
        sx = pw / ((xs[-1] - xs[0]) or 1)
        sy = ph / span
        path = " ".join(
            f"{'M' if j == 0 else 'L'}{x0 + (e - xs[0]) * sx:.1f},{y0 + ph - (v - lo) * sy:.1f}"
            for j, (e, v) in enumerate(pts)
        )
        out.append(f'<path d="{path}" fill="none" stroke="{color}" stroke-width="1.6"/>')
        out.append(f'<text x="{x0 + 3}" y="{y0 + 11}" fill="#777">{_fmt(hi)}</text>')
        out.append(f'<text x="{x0 + 3}" y="{y0 + ph - 3}" fill="#777">{_fmt(lo)}</text>')
        out.append(
            f'<text x="{x0 + pw}" y="{y0 + ph + 14}" text-anchor="end" fill="#777">epoch {xs[-1]}</text>'
        )
    out.append("</svg>")
    return "\n".join(out)


def observations(t: dict, rows: list[dict], design: dict | None) -> list[str]:
    """Plain-language findings, each from a rule on the numbers."""
    obs = []
    n = len(rows)
    total = (t.get("hparams") or {}).get("epochs") or (t.get("searched") or {}).get("epochs")
    if n == 0:
        return ["No epoch has been recorded yet."]
    if total and n < total and t["status"] in ("succeeded",):
        obs.append(f"Only {n} of {total} planned epochs were recorded.")
    bad = [r["epoch"] for r in rows if r.get("train_loss") is None]
    if bad:
        obs.append(f"The training loss was not finite at epoch {bad[0]}: the run diverged (lower the learning "
                   "rate, or use --amp bf16 / off).")  # fmt: skip
    vals = [(r["epoch"], r["val"]) for r in rows if r.get("val") is not None]
    if vals:
        be, bv = max(vals, key=lambda p: p[1])
        obs.append(f"Best validation score {_fmt(bv)} at epoch {be} of {n}.")
        if n >= 10 and be < 0.6 * n:
            obs.append(f"The validation score peaked at epoch {be} and did not improve afterwards: more epochs "
                       "will not help here; fewer epochs, more weight decay or more dropout may.")  # fmt: skip
        elif n >= 10 and be >= n - max(2, n // 10):
            obs.append("The validation score was still improving at the end: the run had not converged, "
                       "train for more epochs.")  # fmt: skip
        diffs = [abs(b[1] - a[1]) for a, b in pairwise(vals)]
        if len(diffs) >= 5 and sum(diffs) / len(diffs) > 0.25 * (
            max(v for _, v in vals) - min(v for _, v in vals) + 1e-12
        ):
            obs.append("The validation score is noisy from epoch to epoch: a smaller learning rate or a "
                       "larger batch would make it steadier.")  # fmt: skip
    losses = [r["train_loss"] for r in rows if r.get("train_loss") is not None]
    if len(losses) >= 2:
        obs.append(f"Training loss {_fmt(losses[0])} -> {_fmt(losses[-1])}.")
    fin = t.get("final") or {}
    test = (fin.get("test") or {}).get("score")
    val = (fin.get("val") or {}).get("score")
    if test is not None and val is not None and abs(val - test) > 0.05:
        obs.append(f"Validation {_fmt(val)} and test {_fmt(test)} differ by more than 0.05: the split is small "
                   "or the model is tuned to the validation split; trust the test score.")  # fmt: skip
    if design:
        dv, dt = design.get("val"), design.get("test")
        if val is not None and dv is not None:
            obs.append(f"Design run estimate: val {_fmt(dv)}"
                       + (f" ± {_fmt(design.get('val_std'))}" if design.get("val_std") else "")
                       + f"; full training reached val {_fmt(val)} ({val - dv:+.4f}).")  # fmt: skip
        if test is not None and dt is not None:
            obs.append(
                f"Design run test {_fmt(dt)}; full training test {_fmt(test)} ({test - dt:+.4f})."
            )
    return obs


def _design_row(trials: Trials, t: dict) -> dict | None:
    lb = trials.ws.root / t["package"]
    lb = lb.parent / "leaderboard.json"
    try:
        top = json.loads(lb.read_text()).get("top_k") or []
    except (OSError, ValueError):
        return None
    row = next((x for x in top if x.get("name") == t["name"]), None)
    if row is None:
        return None
    return {"val": row.get("val_mean"), "val_std": row.get("val_std"), "test": (row.get("test") or {}).get("score"),
            "params": row.get("params"), "flops": row.get("flops")}  # fmt: skip


def markdown(trials: Trials, trial_id: str) -> str:
    t = trials.get(trial_id)
    rows = read_metrics(trials.path(trial_id))["rows"]
    design = _design_row(trials, t)
    hp, se = t["hparams"], t["searched"]
    lines = [f"# Trial {t['id']}: {t['title']}", "",
             f"- status: **{t['status']}**" + (f" ({t['error']})" if t.get("error") else ""),
             f"- network: `{t['package']}` ({t.get('family') or '?'}, {t.get('plugin') or '?'}, {t.get('task') or '?'})",
             f"- data: `{t['data']}`", f"- backend: {t['backend']}" + (f" on {t['host']}" if t.get("host") else ""),
             f"- epochs recorded: {t['epochs_done']}, time {_clock(t['seconds'])}", "",
             "## Hyperparameters", "", "| | used | searched by the design |", "|---|---|---|"]  # fmt: skip
    for k, label in (
        ("lr", "learning rate"),
        ("wd", "weight decay"),
        ("batch", "batch size"),
        ("epochs", "epochs"),
    ):
        lines.append(f"| {label} | {_fmt(hp.get(k))} | {_fmt(se.get(k))} |")
    for k in ("seed", "device", "amp", "target"):
        if hp.get(k) is not None:
            lines.append(f"| {k} | {hp[k]} | |")
    lines += ["", "## Result", ""]
    fin = t.get("final")
    if fin:
        lines += [
            f"- validation: {json.dumps(fin.get('val'))}",
            f"- test: {json.dumps(fin.get('test'))}",
        ]
    else:
        lines.append(
            "- no final scores yet"
            + (
                " (the run did not finish)"
                if t["status"] in ("failed", "lost", "cancelled")
                else ""
            )
        )
    if t["best_val"] is not None:
        lines.append(f"- best validation score {_fmt(t['best_val'])} at epoch {t['best_epoch']}")
    lines += ["", "## Analysis", ""] + [
        f"- {o}" for o in observations({**t, "final": fin}, rows, design)
    ]
    lines += ["", "![curves](curves.svg)", ""]
    return "\n".join(lines)


def build(trials: Trials, trial_id: str) -> dict:
    """Write report.md and curves.svg into the trial's folder; return their text and paths."""
    d = trials.path(trial_id)
    rows = read_metrics(d)["rows"]
    text, svg = markdown(trials, trial_id), curves_svg(rows, trial_id)
    (d / "report.md").write_text(text, encoding="utf-8")
    (d / "curves.svg").write_text(svg, encoding="utf-8")
    rel = trials.ws.rel(d)
    return {
        "trial": trial_id,
        "report": text,
        "report_path": f"{rel}/report.md",
        "curves_path": f"{rel}/curves.svg",
    }


def compare_markdown(data: dict) -> str:
    """The side-by-side table of `Trials.compare` as markdown."""
    head = "| trial | network | backend | lr | wd | batch | epochs | best val | test | time |"
    lines = [head, "|" + "---|" * 10]
    for x in data["trials"]:
        hp, se = x["hparams"], x["searched"]
        test = ((x.get("final") or {}).get("test") or {}).get("score")
        mark = " **best**" if x["id"] == data["best"] else ""
        lines.append(f"| {x['id']}{mark} | {Path(x['package']).name} | {x['backend']} | {_fmt(hp.get('lr', se.get('lr')))} "
                     f"| {_fmt(hp.get('wd', se.get('wd')))} | {_fmt(hp.get('batch', se.get('batch')))} "
                     f"| {_fmt(hp.get('epochs', se.get('epochs')))} | {_fmt(x['best_val'])} | {_fmt(test)} "
                     f"| {_clock(x['seconds'])} |")  # fmt: skip
    return "\n".join(lines)
