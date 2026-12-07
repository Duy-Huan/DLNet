"""`dlnet colab`: Google Colab as a training machine (needs `pip install google-colab-cli`; Linux / macOS).

    dlnet colab status [--json]           installed? logged in? balance, rate, sessions
    dlnet colab usage [--json]            compute units: balance, rate per hour, hours left, alerts, history
    dlnet colab login                     the program's own login (prints a URL, asks for the code)
    dlnet colab logout
    dlnet colab sessions [--json]         the sessions running on your account (they use compute units)
    dlnet colab stop --session NAME       stop one
    dlnet colab settings [--warn-units N --warn-hours H --block-units N --max-sessions N]
    dlnet colab run-trial TRIAL_DIR       (used by the jobs of `dlnet trials train --backend colab`)

The login can also be done on the dashboard (Lab page). Compute-unit readings are recorded in
`<workspace>/lab/colab_usage.jsonl` every time this command, the dashboard or the MCP tool asks.
"""

from __future__ import annotations

import json
import subprocess
import sys

from . import colab, service
from .service import ServiceError

ACTIONS = ("status", "usage", "login", "logout", "sessions", "stop", "settings", "run-trial")


def add_parser(sub):
    p = sub.add_parser("colab", help="Google Colab as a training machine: login, compute units, sessions "
                       "(needs the `colab` program: pip install google-colab-cli)")  # fmt: skip
    p.add_argument("action", choices=ACTIONS, help="what to do")
    p.add_argument("ids", nargs="*", help="run-trial: the trial folder")
    p.add_argument("--workspace", default=".", help="the workspace folder (default: here)")
    p.add_argument("--json", action="store_true", help="print JSON (for scripts and AI)")
    p.add_argument("--session", help="stop: the session name (see `dlnet colab sessions`)")
    p.add_argument("--refresh", action="store_true", help="usage/status: ask Colab now instead of using the last answer")  # fmt: skip
    p.add_argument("--warn-units", type=float, help="settings: warn below this many compute units")
    p.add_argument(
        "--warn-hours", type=float, help="settings: warn when less than this many hours are left"
    )
    p.add_argument(
        "--block-units", type=float, help="settings: refuse to start a session below this balance"
    )
    p.add_argument("--max-sessions", type=int, help="settings: Colab sessions at the same time")
    return p


def _alert_text(a: dict) -> str:
    c = a["code"]
    if c == "blocked":
        return f"balance {a['balance']:.2f} is below the blocking threshold {a['limit']:g}: new sessions are refused"
    if c == "low_units":
        return f"balance {a['balance']:.2f} is below {a['limit']:g} units"
    if c == "low_hours":
        return f"about {a['hours']} h left at this rate (warning below {a['limit']:g} h)"
    return c


def text(s: dict, full: bool) -> str:
    if not s["installed"]:
        return "colab is not installed: pip install google-colab-cli (Linux and macOS only)"
    lines = [f"colab {s['version'] or '?'}: " + ("logged in" if s["logged_in"] else "NOT logged in (dlnet colab login)" if s["logged_in"] is False else f"login unknown ({s['error']})")]  # fmt: skip
    if s["balance"] is not None:
        left = f", about {s['hours_left']} h left" if s["hours_left"] is not None else ""
        lines.append(
            f"balance {s['balance']:.2f} compute units, usage {s['rate']:.2f}/h, {s['assignments']} active{left}"
        )
    lines += [f"  ! {_alert_text(a)}" for a in s["alerts"]]
    if full:
        for x in s["sessions"]:
            lines.append(
                f"  session [{x['name']}] {x['hardware']} {x['shape']} {x['variant']} {x['status'] or ''}".rstrip()
            )
        for u in s["unparsed"]:
            lines.append(f"  (unrecognised line from colab sessions: {u})")
    return "\n".join(lines)


def run(args) -> int:
    ws = service.Workspace(args.workspace)
    svc = colab.ColabService(ws.root)
    act = args.action
    try:
        if act == "run-trial":
            if len(args.ids) != 1:
                raise ServiceError("run-trial needs the trial folder")
            from . import colab_runner

            return colab_runner.main(args.ids[0])
        if act == "login":
            exe = colab.binary()
            if exe is None:
                raise ServiceError("colab is not installed: pip install google-colab-cli")
            return subprocess.call([exe, "sessions"], env=colab.child_env())
        if act == "logout":
            r = svc.logout()
            print(r["output"] or ("logged out" if r["ok"] else "logout failed"))
            return 0 if r["ok"] else 1
        if act == "stop":
            if not args.session:
                raise ServiceError("stop needs --session NAME")
            r = svc.stop_session(args.session)
            print(r["output"] or ("stopped" if r["stopped"] else "could not stop"))
            return 0 if r["stopped"] else 1
        if act == "settings":
            s = svc.set_settings({"warn_units": args.warn_units, "warn_hours": args.warn_hours,
                                  "block_units": args.block_units, "max_sessions": args.max_sessions})  # fmt: skip
            print(
                json.dumps(s, indent=1)
                if args.json
                else "\n".join(f"{k}: {v:g}" for k, v in s.items())
            )
            return 0
        s = svc.summary(fresh=args.refresh or act == "usage")
        if s["balance"] is not None and act == "usage":
            svc.record(
                {"balance": s["balance"], "rate": s["rate"], "assignments": s["assignments"]}
            )
        if act == "sessions":
            print(json.dumps({k: s[k] for k in ("sessions", "unparsed", "sessions_error")}, indent=1) if args.json else
                  "\n".join(f"[{x['name']}] {x['hardware']} {x['shape']} {x['variant']} {x['status'] or ''}" for x in s["sessions"]) or "no sessions")  # fmt: skip
        else:
            print(json.dumps(s, indent=1, default=str) if args.json else text(s, act == "status"))
        return 0
    except (ServiceError, ValueError) as e:
        print(f"dlnet colab: {e}", file=sys.stderr)
        return 2
    finally:
        svc.close()
