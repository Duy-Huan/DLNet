"""`dlnet trials`: real trainings of designed networks, recorded, read back and analysed.

    dlnet trials train --package runs/x/top1_resmlp --data data/d.csv --target label --epochs 100
    dlnet trials list [--status running] [--json]
    dlnet trials show TRIAL [--json]            dlnet trials curve TRIAL [--json]
    dlnet trials report TRIAL [--json]          dlnet trials compare TRIAL TRIAL ... [--json]
    dlnet trials logs TRIAL                     dlnet trials resume|clone|promote|delete TRIAL

One flat command (an action and its options) so that the dashboard's Commands page draws the same
form from it (dlnet/cli_schema.py). `train`, `resume` and `clone` run in this process and print one
line per epoch; every action reads the workspace folder `trials/`, so a trial started from the
dashboard or by an AI through the MCP server can be read here, and the other way round.
"""

from __future__ import annotations

import json
import sys
import time

from . import colab, report, service, trials
from .service import ServiceError

ACTIONS = ("list", "show", "curve", "report", "compare", "logs", "train", "resume", "clone", "promote",
           "cancel", "delete")  # fmt: skip


def add_parser(sub):
    p = sub.add_parser("trials", help="real trainings of designed networks: start, follow, compare, report "
                       "(trials/<id>/ of the workspace; also in the dashboard and as MCP tools)")  # fmt: skip
    p.add_argument("action", choices=ACTIONS, help="what to do (train starts a new trial)")
    p.add_argument(
        "ids", nargs="*", help="trial id(s): tr-YYMMDD-HHMMSS-xxxx (see `dlnet trials list`)"
    )
    p.add_argument(
        "--workspace",
        default=".",
        help="the workspace folder (data/, runs/, jobs/, trials/); default: here",
    )
    p.add_argument("--json", action="store_true", help="print JSON (for scripts and AI)")
    p.add_argument(
        "--status",
        help="list: only this status (queued, running, succeeded, failed, cancelled, lost)",
    )
    p.add_argument("--limit", type=int, default=50, help="list: at most this many trials")
    p.add_argument(
        "--package", help="train: the package folder of a design run, e.g. runs/x/top1_resmlp"
    )
    p.add_argument("--data", help="train: the data file of the workspace")
    p.add_argument("--target", help="train: target column of a CSV")
    p.add_argument("--x-key", help="train: inputs of a .npz")
    p.add_argument("--y-key", help="train: targets of a .npz")
    p.add_argument("--cube-key", help="train: variable of the cube in a .mat")
    p.add_argument("--gt-key", help="train: variable of the ground truth")
    p.add_argument("--gt", help="train: ground-truth file of a hyperspectral cube")
    p.add_argument("--epochs", type=int, help="epochs (default: the design's recipe)")
    p.add_argument("--seed", type=int, help="seed")
    p.add_argument("--device", help="auto | cpu | cuda | cuda:1 | mps")
    p.add_argument("--amp", choices=["auto", "off", "bf16", "fp16"], help="precision")
    p.add_argument("--lr", type=float, help="learning rate (default: the searched one)")
    p.add_argument("--wd", type=float, help="weight decay")
    p.add_argument("--batch", type=int, help="batch size")
    p.add_argument("--backend", choices=["local", "colab"], default="local",
                   help="train: where (colab: a Google Colab machine; the data goes to Google; needs dlnet colab login)")  # fmt: skip
    p.add_argument("--gpu", help="train on colab: T4 | L4 | G4 | H100 | A100 | cpu (default T4)")
    p.add_argument(
        "--offset", type=int, default=0, help="curve: start at this byte of metrics.jsonl"
    )
    p.add_argument("--no-promote", action="store_true",
                   help="train: keep the weights in the trial only (default: also copy them into the package)")  # fmt: skip
    return p


def _hparams(args) -> dict:
    return {k: getattr(args, k) for k in trials.FLAGS if getattr(args, k, None) not in (None, "")}


def _out(args, obj, text: str) -> None:
    print(json.dumps(obj, indent=1, default=str) if args.json else text)


def _table(rows: list[dict]) -> str:
    if not rows:
        return "no trials yet (dlnet trials train --package ... --data ...)"
    head = f"{'id':<22} {'status':<10} {'backend':<7} {'network':<28} {'epochs':>6} {'best val':>9} {'test':>8} {'time':>8}"
    out = [head]
    for r in rows:
        test = ((r.get("final") or {}).get("test") or {}).get("score")
        out.append(f"{r['id']:<22} {r['status']:<10} {r['backend']:<7} {(r['run'] + '/' + r['name'])[:28]:<28} "
                   f"{r['epochs_done']:>6} {report._fmt(r['best_val']):>9} {report._fmt(test):>8} "
                   f"{report._clock(r['seconds']):>8}")  # fmt: skip
    return "\n".join(out)


def follow(tr: trials.Trials, tid: str, out=None) -> dict:
    """Print one line per epoch until the trial ends; Ctrl+C stops the training."""
    out = out or sys.stdout
    d, off = tr.path(tid), 0
    try:
        while True:
            m = trials.read_metrics(d, off)
            off = m["offset"]
            for r in m["rows"]:
                print(f"epoch {r['epoch']:>4}  train_loss {report._fmt(r.get('train_loss')):>9}  val {report._fmt(r.get('val')):>9}"
                      f"  lr {report._fmt(r.get('lr')):>9}  {r.get('seconds') or 0:.1f}s", file=out, flush=True)  # fmt: skip
            t = tr.get(tid)
            if t["status"] in trials.FINAL:
                break
            time.sleep(0.5)
    except KeyboardInterrupt:
        tr.cancel(tid)
        print("stopped", file=out)
    return tr.get(tid)


def _finish(args, tr: trials.Trials, t: dict) -> int:
    rep = report.build(tr, t["id"])
    if args.json:
        print(json.dumps({"trial": t, "report_path": rep["report_path"]}, indent=1, default=str))
    else:
        print(f"{t['id']}: {t['status']}" + (f" ({t['error']})" if t.get("error") else ""))
        print(f"report: {rep['report_path']}")
    return 0 if t["status"] == "succeeded" else 1


def run(args) -> int:
    ws = service.Workspace(args.workspace)
    jobs = service.Jobs(ws, 1)
    svc = colab.ColabService(ws.root)
    tr = trials.Trials(ws, jobs, svc)
    act, ids = args.action, args.ids
    try:
        if act == "list":
            rows = tr.listing(args.limit, args.status, args.package)
            _out(args, {"trials": rows}, _table(rows))
            return 0
        if act == "train":
            if not args.package or not args.data:
                raise ServiceError("train needs --package and --data")
            t = tr.start(args.package, args.data, _hparams(args), args.backend, promote=not args.no_promote,
                         options={"gpu": args.gpu})  # fmt: skip
            if not args.json:
                print(f"{t['id']}: training {t['package']} on {t['data']}", flush=True)
            return _finish(args, tr, follow(tr, t["id"], sys.stderr if args.json else None))
        if act == "compare":
            data = tr.compare(ids)
            _out(args, data, report.compare_markdown(data))
            return 0
        if not ids or len(ids) != 1:
            raise ServiceError(f"{act} needs exactly one trial id")
        tid = ids[0]
        if act == "show":
            t = tr.get(tid)
            _out(args, t, "\n".join(f"{k}: {json.dumps(v, default=str)}" for k, v in t.items()))
        elif act == "curve":
            m = tr.metrics(tid, args.offset)
            _out(args, m, "\n".join(f"epoch {r['epoch']:>4}  train_loss {report._fmt(r.get('train_loss'))}  val {report._fmt(r.get('val'))}"
                                    for r in m["rows"]) or "no epochs recorded yet")  # fmt: skip
        elif act == "report":
            rep = report.build(tr, tid)
            _out(args, rep, rep["report"])
        elif act == "logs":
            t = tr.get(tid)
            log = ws.root / "jobs" / f"{t['job_id']}.log"
            print(log.read_text(errors="replace") if log.exists() else "no log")
        elif act in ("resume", "clone"):
            t = tr.resume(tid) if act == "resume" else tr.clone(tid, _hparams(args))
            return _finish(args, tr, follow(tr, t["id"], sys.stderr if args.json else None))
        elif act == "promote":
            _out(args, tr.promote(tid), f"weights of {tid} copied into its package")
        elif act == "cancel":
            _out(args, tr.cancel(tid), f"{tid}: cancel requested")
        else:  # delete
            _out(args, tr.delete(tid), f"{tid} deleted")
        return 0
    except ServiceError as e:
        print(f"dlnet trials: {e}", file=sys.stderr)
        return 2
    finally:
        svc.close()
        jobs.shutdown()
