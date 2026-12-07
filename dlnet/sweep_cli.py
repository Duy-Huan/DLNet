"""`dlnet sweep`: hyperparameter sweeps of designed networks, on this machine and/or Google Colab.

    dlnet sweep plan  --package runs/x/top1_a --package runs/x/top2_b --space "lr=0.001,0.003 wd=0.01,0.05" --seeds 3
    dlnet sweep run   --package runs/x/top1_a --data data/d.csv --target label --space "lr=0.001,0.003" --seeds 3
                      [--backends local,colab --gpu T4 --hours-each 0.25 --local-slots 2 --promote-best]
    dlnet sweep list | show SWEEP | rank SWEEP | cancel SWEEP | promote SWEEP | delete SWEEP   [--json]

`run` waits and prints progress (Ctrl+C cancels the sweep); started from the dashboard or by an AI it
runs inside the server and `show` / `rank` read the same record (`sweeps/<id>/sweep.json`).
Without `--space` the learning rate of the first package is tried at x0.5, x1 and x2.
"""

from __future__ import annotations

import json
import sys
import time

from . import colab, service, sweep, trials
from .service import ServiceError

ACTIONS = ("plan", "run", "list", "show", "rank", "cancel", "promote", "delete")


def add_parser(sub):
    p = sub.add_parser("sweep", help="hyperparameter sweep of designed networks over this machine and Google Colab, "
                       "ranked with a paired test + Holm (sweeps/<id>/ of the workspace)")  # fmt: skip
    p.add_argument("action", choices=ACTIONS, help="what to do")
    p.add_argument(
        "ids", nargs="*", help="the sweep id (sw-YYMMDD-HHMMSS-xxxx, see `dlnet sweep list`)"
    )
    p.add_argument("--workspace", default=".", help="the workspace folder (default: here)")
    p.add_argument("--json", action="store_true", help="print JSON (for scripts and AI)")
    p.add_argument(
        "--package", action="append", help="plan/run: a package folder (repeat for the Top-K)"
    )
    p.add_argument("--data", help="run: the data file of the workspace")
    p.add_argument("--space", help="plan/run: values to try, e.g. \"lr=0.001,0.003 wd=0.01,0.05\" "
                   f"(names: {', '.join(sweep.AXES)})")  # fmt: skip
    p.add_argument("--mode", choices=list(sweep.MODES), default="grid", help="grid: every combination; random: --n picks")  # fmt: skip
    p.add_argument("--n", type=int, default=8, help="random: how many configurations")
    p.add_argument("--seeds", type=int, default=1, help="repeat every configuration with this many seeds (mean +- std, paired test)")  # fmt: skip
    p.add_argument("--target", help="run: target column of a CSV")
    p.add_argument("--epochs", type=int, help="run: epochs of every trial (default: the design's)")
    p.add_argument(
        "--backends",
        default="local",
        help="run: local, colab or local,colab (they run in parallel)",
    )
    p.add_argument("--gpu", default="T4", help="run on colab: T4 | L4 | G4 | H100 | A100 | cpu")
    p.add_argument("--hours-each", type=float, default=0.25, help="run on colab: expected hours per trial (for the cost estimate)")  # fmt: skip
    p.add_argument(
        "--local-slots", type=int, default=1, help="run: trainings at the same time on this machine"
    )
    p.add_argument("--promote-best", action="store_true", help="run: when done, write the best configuration into its package")  # fmt: skip
    return p


def _out(args, obj, text: str) -> None:
    print(json.dumps(obj, indent=1, default=str) if args.json else text)


def _f(x) -> str:
    return "-" if x is None else f"{x:.4f}"


def ranking_text(rows: list[dict]) -> str:
    if not rows:
        return "no trial has succeeded yet"
    out = [
        f"{'#':>2}  {'package':<34} {'configuration':<34} {'n':>2} {'mean':>8} {'std':>7} {'p(Holm)':>8}  verdict"
    ]
    for g in rows:
        hp = " ".join(
            f"{k}={v:g}" if isinstance(v, (int, float)) else f"{k}={v}"
            for k, v in sorted(g["hparams"].items())
            if k != "target"
        )
        out.append(f"{g['rank']:>2}  {g['package'][-34:]:<34} {hp[:34]:<34} {g['n']:>2} {_f(g['mean']):>8} {_f(g['std']):>7} {_f(g['p_adj']):>8}  {g['verdict']}")  # fmt: skip
    return "\n".join(out)


def text(s: dict) -> str:
    head = f"{s['id']}  {s['status']}  {s['done']}/{s['total']} trials  backends {','.join(s['backends'])}"
    if s.get("estimate"):
        e = s["estimate"]
        head += f"\ncolab estimate: {e['units']} units for {e['trials']} trials (balance {e['balance']}, {e['basis']})"
    if s.get("colab_units") is not None:
        head += f"\ncolab used so far: {s['colab_units']} units"
    if s.get("waiting"):
        head += f"\nwaiting: {s['waiting']}"
    if s.get("error"):
        head += f"\nerror: {s['error']}"
    return head + "\n" + ranking_text(s["ranking"])


def run(args) -> int:
    ws = service.Workspace(args.workspace)
    jobs = service.Jobs(ws, 2)
    svc = colab.ColabService(ws.root)
    sw = sweep.Sweeps(trials.Trials(ws, jobs, svc))
    act, ids = args.action, args.ids
    try:
        base = {
            k: getattr(args, k) for k in ("target", "epochs") if getattr(args, k, None) is not None
        }
        if act == "plan":
            items = sw.plan(args.package or [], args.space, args.mode, args.n, args.seeds, base)
            _out(args, {"trials": items}, "\n".join(f"{i['package']}  {json.dumps(i['hparams'], sort_keys=True)}" for i in items) + f"\n{len(items)} trials")  # fmt: skip
            return 0
        if act == "list":
            rows = sw.listing()
            _out(args, {"sweeps": rows}, "\n".join(f"{r['id']}  {r['status']:<9} {r['done']}/{r['total']}  best {_f(r['best'])}  {r['title']}" for r in rows) or "no sweeps yet")  # fmt: skip
            return 0
        if act == "run":
            if not args.package or not args.data:
                raise ServiceError("run needs --package (once or more) and --data")
            s = sw.start(args.package, args.data, args.space, args.mode, args.n, args.seeds, base,
                         [b.strip() for b in args.backends.split(",") if b.strip()], args.gpu, args.hours_each,
                         args.local_slots, args.promote_best, driver=False)  # fmt: skip
            if not args.json:
                print(f"{s['id']}: {s['total']} trials", flush=True)
            try:
                while s["status"] == "running":
                    time.sleep(1)
                    s = sw.get(s["id"])
                    print(f"  {s['done']}/{s['total']} done" + (f" (waiting: {s['waiting']})" if s.get("waiting") else ""),
                          file=sys.stderr if args.json else sys.stdout, flush=True)  # fmt: skip
            except KeyboardInterrupt:
                sw.cancel(s["id"])
                s = sw.get(s["id"])
            _out(args, s, text(s))
            return 0 if s["status"] == "done" else 1
        if len(ids) != 1:
            raise ServiceError(f"{act} needs exactly one sweep id")
        if act == "show":
            s = sw.get(ids[0])
            _out(args, s, text(s))
        elif act == "rank":
            r = sw.get(ids[0])["ranking"]
            _out(args, {"ranking": r}, ranking_text(r))
        elif act == "cancel":
            _out(args, sw.cancel(ids[0]), f"{ids[0]}: cancelled")
        elif act == "promote":
            r = sw.promote(ids[0])
            _out(args, r, f"best configuration written to {r['package']}/best_hparams.json; weights of {r['trial']} copied")  # fmt: skip
        else:
            _out(args, sw.delete(ids[0]), f"{ids[0]} deleted")
        return 0
    except (ServiceError, ValueError) as e:
        print(f"dlnet sweep: {e}", file=sys.stderr)
        return 2
    finally:
        svc.close()
        jobs.shutdown()
