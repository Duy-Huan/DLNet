"""The CLI as data, so `dlnet ui` offers every command with every option, always in step with it.

`commands()` reads the argparse parser of dlnet/cli.py (the one `dlnet` itself uses) and returns
each subcommand with its options: flag, type, choices, default, whether it is required, its help
text. The dashboard draws a form from that, and `argv()` turns the filled form back into the exact
command line, checked by the same parser before anything runs. A new option of the CLI therefore
shows up in the UI without touching the UI (tests/test_dashboard.py checks it for every command).

Three commands are not offered as forms, each for a reason: `ui` (this interface), `serve` (the
dashboard's MCP page starts and stops it, with its token kept for the clients) and `run-script`
(runs any Python file; the dashboard runs packages through dlnet_train / dlnet_predict instead).
"""

from __future__ import annotations

import argparse

from .service import ServiceError

MANAGED = {"ui": "this interface", "serve": "the AI / MCP page", "mcp": "the AI / MCP page",
           "run-script": "Models: train / predict"}  # fmt: skip


def _parser() -> argparse.ArgumentParser:
    from . import cli

    return cli.build_parser()


def _subparsers(ap: argparse.ArgumentParser) -> dict[str, argparse.ArgumentParser]:
    act = next(a for a in ap._actions if isinstance(a, argparse._SubParsersAction))
    return dict(act.choices)


def _kind(a: argparse.Action) -> str:
    if isinstance(a, (argparse._StoreTrueAction, argparse._StoreFalseAction)):
        return "bool"
    if a.nargs in ("+", "*", argparse.REMAINDER) or isinstance(a, argparse._AppendAction):
        return "list"
    if a.type is int:
        return "int"
    if a.type is float:
        return "float"
    return "str"


def _option(a: argparse.Action) -> dict:
    flag = max(a.option_strings, key=len) if a.option_strings else None
    default = (
        a.default if isinstance(a.default, (str, int, float, bool)) or a.default is None else None
    )
    if isinstance(a.default, list):
        default = list(a.default)
    return {"dest": a.dest, "flag": flag, "positional": not a.option_strings, "kind": _kind(a),
            "required": bool(a.required) or (not a.option_strings and a.nargs not in ("*", "?")),
            "choices": [str(c) for c in a.choices] if a.choices else None, "default": default,
            "help": (a.help or "").replace("%(default)s", str(a.default)) if a.help != argparse.SUPPRESS else ""}  # fmt: skip


def commands() -> list[dict]:
    """Every subcommand: {name, help, managed (why it has no form) or options}."""
    ap = _parser()
    act = next(a for a in ap._actions if isinstance(a, argparse._SubParsersAction))
    helps = {c.dest: c.help for c in act._choices_actions}
    seen, out = set(), []
    for name, p in act.choices.items():
        if id(p) in seen:  # an alias (`mcp` for `serve`)
            continue
        seen.add(id(p))
        row = {"name": name, "help": helps.get(name, "")}
        if name in MANAGED:
            row["managed"] = MANAGED[name]
        else:
            row["options"] = [
                _option(a) for a in p._actions if not isinstance(a, argparse._HelpAction)
            ]
        out.append(row)
    return out


def argv(command: str, values: dict) -> list[str]:
    """The command line (without the program) for a filled form, checked by the CLI's parser."""
    if command in MANAGED:
        raise ServiceError(f"`{command}` is run from {MANAGED[command]}, not as a command")
    subs = _subparsers(_parser())
    if command not in subs:
        raise ServiceError(f"unknown command {command!r}")
    if not isinstance(values, dict):
        raise ServiceError("the options must be an object")
    p = subs[command]
    acts = {a.dest: a for a in p._actions if not isinstance(a, argparse._HelpAction)}
    unknown = sorted(set(values) - set(acts))
    if unknown:
        raise ServiceError(f"unknown option(s) {unknown} for `{command}`")
    pos, opt = [], []
    for dest, a in acts.items():  # parser order: positionals keep their place
        v = values.get(dest)
        if v is None or v == "" or v == [] or v is False:
            continue
        kind = _kind(a)
        if kind == "bool":
            if v is not True:
                raise ServiceError(f"{dest}: true or false")
            opt.append(a.option_strings[0])
            continue
        items = v if isinstance(v, list) else [v]
        if kind != "list" and isinstance(v, list):
            raise ServiceError(f"{dest}: one value")
        items = [str(x) for x in items]
        if not a.option_strings:
            if any(x.startswith("-") for x in items):
                raise ServiceError(f"{dest}: a value may not start with '-'")
            pos += items
        elif isinstance(a, argparse._AppendAction):
            opt += [f"{a.option_strings[-1]}={x}" for x in items]
        elif kind == "list":
            opt += [a.option_strings[-1], *items]
        else:
            opt.append(f"{a.option_strings[-1]}={items[0]}")
    line = [command, *pos, *opt]
    _check(p, line[1:])
    return line


def _check(p: argparse.ArgumentParser, line: list[str]) -> None:
    """Parse with the CLI's own parser; its error message becomes a ServiceError."""

    def fail(message):
        raise ServiceError(message)

    old = p.error
    p.error = fail
    try:
        p.parse_args(line)
    finally:
        p.error = old
