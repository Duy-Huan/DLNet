"""`dlnet env`: the GPU of this machine and the PyTorch build that fits it.

    dlnet env scan [--json]        what the machine has (GPUs, driver, highest CUDA, torch)
    dlnet env plan [--json]        the wheel `setup` would install, and why
    dlnet env setup [--dry-run] [--wheel auto|cpu|cu126|cu128|rocm6.4] [--auto]
    dlnet env status [--json]      what torch a fresh Python gets, and whether it uses the GPU

One flat command (an action and its options), so the dashboard's Commands page draws its form.
"""

from __future__ import annotations

import json
import sys

from . import envsetup

ACTIONS = ("scan", "plan", "setup", "status")


def add_parser(sub):
    p = sub.add_parser("env", help="scan this machine's GPU and install the PyTorch build that fits it "
                       "(into DLNET_ENV_DIR; in the container /workspace/.env)")  # fmt: skip
    p.add_argument("action", choices=ACTIONS, help="scan | plan | setup | status")
    p.add_argument("--json", action="store_true", help="print JSON (for scripts and AI)")
    p.add_argument("--wheel", default="auto", choices=envsetup.WHEELS, help="setup/plan: the torch build (default: by the GPU found)")  # fmt: skip
    p.add_argument("--index-url", help="setup/plan: another wheel index than download.pytorch.org")
    p.add_argument(
        "--dry-run", action="store_true", help="setup: only print what would be installed"
    )
    p.add_argument("--auto", action="store_true", help="setup: do nothing unless a GPU is found and torch does not use it yet (container start)")  # fmt: skip
    p.add_argument("--no-check", action="store_true", help="setup: do not ask the index first whether it has the wheel")  # fmt: skip
    return p


def _text(act: str, d: dict) -> str:
    if act == "scan":
        lines = [
            f"{d['os']} {d['arch']}, Python {d['python']}, torch {d['torch'] or 'not installed'}: {d['kind']}"
        ]
        for g in d["gpus"]:
            lines.append(
                f"  gpu {g['index']}: {g['name']}"
                + (f", {g['memory_mb']} MB, driver {g['driver']}" if g.get("memory_mb") else "")
            )
        if d["cuda_max"]:
            lines.append(f"  the driver runs CUDA up to {d['cuda_max']}")
        if d["nvidia_error"]:
            lines.append(f"  nvidia-smi: {d['nvidia_error']}")
        lines.append(f"  env folder: {d['env_dir']}")
        return "\n".join(lines)
    if act == "plan":
        return f"wheel {d['wheel']} ({d['reason']})\nindex {d['index'] or 'PyPI'}\ntorch=={d['torch']}\ninto {d['env_dir']}"
    t = d["torch"]
    ok = "yes" if d["ready"] else "no"
    return (f"{_text('scan', d['scan'])}\nplan: {d['plan']['wheel']} ({d['plan']['reason']})\n"
            f"torch seen by a fresh Python: {t.get('version') or t.get('error')} ({d['build']}), "
            f"device: {', '.join(t.get('devices') or []) or 'cpu'}\nready: {ok}")  # fmt: skip


def run(args) -> int:
    act = args.action
    try:
        if act == "setup":
            out = envsetup.setup(args.wheel, args.index_url, args.dry_run, args.auto, not args.no_check,
                                 log=(lambda m: print(m, file=sys.stderr)) if args.json else print)  # fmt: skip
            if args.json:
                print(json.dumps(out, indent=1, default=str))
            elif out.get("skipped"):
                print(f"[env] nothing to do: {out['skipped']}")
            return 0
        if act == "scan":
            data = envsetup.scan()
        elif act == "plan":
            data = envsetup.plan(envsetup.scan(), args.wheel, args.index_url)
        else:
            data = envsetup.status()
        print(json.dumps(data, indent=1, default=str) if args.json else _text(act, data))
        return 0
    except envsetup.EnvError as e:
        print(f"dlnet env: {e}", file=sys.stderr)
        return 2
