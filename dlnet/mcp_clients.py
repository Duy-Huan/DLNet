"""Register DLNet's MCP server with the AI clients of this computer, from the `dlnet ui` dashboard.

One button per client writes (or removes) the `dlnet` entry of its user-level configuration, the
same entry a user would write by hand (doc/mcp-server.md §2). Nothing else of the file changes;
the first time DLNet edits a file it keeps a copy next to it (`<file>.dlnet-backup`).

    Claude Code   ~/.claude.json                     mcpServers.dlnet = {type: http, url, headers}
                  (user scope, what `claude mcp add --scope user` writes)
    Codex CLI     $CODEX_HOME/config.toml            [mcp_servers.dlnet] url, http_headers
                  (default ~/.codex; keys of codex-rs/config/src/mcp_types.rs, streamable HTTP)
    Antigravity   ~/.gemini/config/mcp_config.json   mcpServers.dlnet = {serverUrl, headers}
                  (Antigravity 2.0; ~/.gemini/antigravity/mcp_config.json when only that exists)

`status()` says for each client: is its program installed, is DLNet registered, does the entry
point at the running server with its token (a stale entry after a port or token change is
reported, and the button updates it), and when the server last heard from it (`GET /status`).
"""

from __future__ import annotations

import json
import os
import re
import shutil
from pathlib import Path

from .service import ServiceError

NAME = "dlnet"
CLIENTS = ("claude", "codex", "antigravity")
TITLES = {"claude": "Claude Code", "codex": "Codex CLI", "antigravity": "Google Antigravity"}
PROGRAMS = {"claude": ("claude",), "codex": ("codex",), "antigravity": ("agy", "antigravity")}
# how each client names itself in clientInfo / User-Agent (matched case-insensitively)
SIGNATURES = {
    "claude": ("claude",),
    "codex": ("codex",),
    "antigravity": ("antigravity", "agy", "gemini"),
}
ACTIVE_SECONDS = 15 * 60


def config_path(client: str) -> Path:
    home = Path.home()
    if client == "claude":
        return home / ".claude.json"
    if client == "codex":
        return Path(os.environ.get("CODEX_HOME") or home / ".codex") / "config.toml"
    if client == "antigravity":
        new, old = (
            home / ".gemini" / "config" / "mcp_config.json",
            home / ".gemini" / "antigravity" / "mcp_config.json",
        )
        return old if old.exists() and not new.exists() else new
    raise ServiceError(f"unknown client {client!r}: one of {', '.join(CLIENTS)}")


def program(client: str) -> str | None:
    for p in PROGRAMS[client]:
        found = shutil.which(p)
        if found:
            return found
    return None


# ---------------------------------------------------------------------------- file edits


def _backup(f: Path) -> None:
    b = f.with_name(f.name + ".dlnet-backup")
    if f.exists() and not b.exists():
        shutil.copy2(f, b)


def _write(f: Path, text: str) -> None:
    """Atomic replace, keeping the file's permissions (these files may hold tokens)."""
    f.parent.mkdir(parents=True, exist_ok=True)
    mode = f.stat().st_mode & 0o777 if f.exists() else 0o600
    tmp = f.with_name(f.name + ".dlnet-tmp")
    tmp.write_text(text, encoding="utf-8")
    os.chmod(tmp, mode)
    tmp.replace(f)


def _read_json(f: Path) -> dict:
    if not f.exists():
        return {}
    try:
        d = json.loads(f.read_text(encoding="utf-8") or "{}")
    except ValueError as e:
        raise ServiceError(f"{f} is not valid JSON ({e}): fix it by hand first") from None
    if not isinstance(d, dict):
        raise ServiceError(f"{f} does not hold a JSON object")
    return d


TABLE = re.compile(r"^\s*\[\s*mcp_servers\.(\"?)dlnet\1\s*\]\s*$")
HEADER = re.compile(r"^\s*\[")


def _toml_without(text: str) -> tuple[str, list[str]]:
    """The TOML text without the [mcp_servers.dlnet] table (and its sub-tables), and that table's lines."""
    keep, ours, inside = [], [], False
    for line in text.splitlines():
        if TABLE.match(line) or (inside and re.match(r"^\s*\[\s*mcp_servers\.\"?dlnet\"?\.", line)):
            inside = True
            ours.append(line)
            continue
        if inside and HEADER.match(line):
            inside = False
        (ours if inside else keep).append(line)
    while keep and not keep[-1].strip():
        keep.pop()
    return "\n".join(keep), ours


def _toml_str(s: str) -> str:
    return json.dumps(s)  # a JSON string is a valid TOML basic string


def _toml_entry(lines: list[str]) -> dict | None:
    if not lines:
        return None
    text = "\n".join(lines)
    url = re.search(r'^\s*url\s*=\s*"([^"]*)"', text, re.MULTILINE)
    auth = re.search(r'Authorization"?\s*=\s*"([^"]*)"', text)
    return {"url": url.group(1) if url else None, "auth": auth.group(1) if auth else None}


def entry(client: str) -> dict | None:
    """The DLNet entry of the client's configuration: {"url", "auth"} or None."""
    f = config_path(client)
    if client == "codex":
        return _toml_entry(_toml_without(f.read_text(encoding="utf-8"))[1]) if f.exists() else None
    e = (_read_json(f).get("mcpServers") or {}).get(NAME)
    if not isinstance(e, dict):
        return None
    return {"url": e.get("serverUrl" if client == "antigravity" else "url"),
            "auth": (e.get("headers") or {}).get("Authorization")}  # fmt: skip


def connect(client: str, url: str, token: str | None) -> dict:
    """Write (or replace) the DLNet entry of one client."""
    f = config_path(client)
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    _backup(f)
    if client == "codex":
        rest = _toml_without(f.read_text(encoding="utf-8"))[0] if f.exists() else ""
        block = [f"[mcp_servers.{NAME}]", f"url = {_toml_str(url)}"]
        if headers:
            block.append(
                "http_headers = { Authorization = " + _toml_str(headers["Authorization"]) + " }"
            )
        _write(f, (rest + "\n\n" if rest else "") + "\n".join(block) + "\n")
    else:
        d = _read_json(f)
        servers = d.get("mcpServers") if isinstance(d.get("mcpServers"), dict) else {}
        if client == "claude":
            servers[NAME] = {
                "type": "http",
                "url": url,
                **({"headers": headers} if headers else {}),
            }
        else:
            servers[NAME] = {"serverUrl": url, **({"headers": headers} if headers else {})}
        d["mcpServers"] = servers
        _write(f, json.dumps(d, indent=2) + "\n")
    return {"client": client, "file": str(f), "entry": entry(client)}


def disconnect(client: str) -> dict:
    """Remove the DLNet entry of one client (nothing else of the file changes)."""
    f = config_path(client)
    if f.exists() and entry(client) is not None:
        _backup(f)
        if client == "codex":
            rest = _toml_without(f.read_text(encoding="utf-8"))[0]
            _write(f, rest + "\n" if rest else "")
        else:
            d = _read_json(f)
            d["mcpServers"].pop(NAME)
            _write(f, json.dumps(d, indent=2) + "\n")
    return {"client": client, "file": str(f), "entry": None}


# ---------------------------------------------------------------------------- status


def last_seen(client: str, seen: list[dict]) -> dict | None:
    """The newest record of `GET /status` clients whose name matches this client."""
    sig = SIGNATURES[client]
    hits = [c for c in seen if any(s in str(c.get("client", "")).lower() for s in sig)]
    return max(hits, key=lambda c: c.get("last", 0)) if hits else None


def status(server: dict, seen: list[dict], now: float, container: bool = False) -> list[dict]:
    """One row per client. `server`: {"running", "url", "token"} of the DLNet MCP server.

    state: not_configured | stale (points elsewhere or another token) | ready (registered with
    the running server) | active (the server heard from it in the last 15 minutes) | offline
    (registered, server stopped). In a container (`container=True`) the clients' files are on the
    host, out of reach: nothing is read or written, the state comes from the server's activity alone
    (active / ready / offline) and the page shows the command to run on the host instead."""
    rows = []
    for c in CLIENTS:
        if container:
            hit = last_seen(c, seen)
            recent = bool(hit) and now - hit.get("last", 0) <= ACTIVE_SECONDS
            rows.append({"client": c, "title": TITLES[c], "program": None, "file": None, "file_exists": False,
                         "registered": False, "url": None, "container": True, "error": None,
                         "state": "active" if recent else "ready" if server.get("running") else "offline",
                         "last_seen": hit.get("last") if hit else None, "calls": hit.get("calls", 0) if hit else 0,
                         "reported_as": hit.get("client") if hit else None})  # fmt: skip
            continue
        f = config_path(c)
        try:
            e, err = entry(c), None
        except (ServiceError, OSError) as x:
            e, err = None, str(x)
        want_auth = f"Bearer {server['token']}" if server.get("token") else None
        matches = e is not None and e.get("url") == server.get("url") and e.get("auth") == want_auth
        hit = last_seen(c, seen)
        if e is None:
            state = "not_configured"
        elif not matches:
            state = "stale"
        elif not server.get("running"):
            state = "offline"
        elif hit and now - hit.get("last", 0) <= ACTIVE_SECONDS:
            state = "active"
        else:
            state = "ready"
        rows.append({"client": c, "title": TITLES[c], "program": program(c), "file": str(f),
                     "file_exists": f.exists(), "registered": e is not None,
                     "url": (e or {}).get("url"), "state": state, "error": err,
                     "last_seen": hit.get("last") if hit else None,
                     "calls": hit.get("calls", 0) if hit else 0,
                     "reported_as": hit.get("client") if hit else None})  # fmt: skip
    return rows
