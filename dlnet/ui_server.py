"""`dlnet ui`: the DLNet dashboard, on this machine only. Everything the CLI does, with buttons.

    dlnet ui                                   # opens http://127.0.0.1:8766 in the browser
    dlnet ui --workspace ~/research/hsi-paper --port 8766 --no-browser

Screens (doc/ui.md): overview, runs and run detail, models (every designed network), jobs and
their live logs, data (files, upload, import from any folder of this computer), new run (with
`dlnet plan`), commands (every CLI command as a form, drawn from the CLI's own parser:
dlnet/cli_schema.py), AI / MCP (the `dlnet serve` process, its settings and token kept between
starts, the connected clients and their tool calls, one-click registration with Claude Code,
Codex and Antigravity: dlnet/mcp_clients.py) and system (device, zoo, self-check).
Everything goes through the same tools as the MCP server (mcp_tools.Service) or through the CLI
itself, so a run started here is an ordinary `dlnet design` job and a run started in a terminal
or by an AI client shows up here.

Security: it listens on 127.0.0.1 only. The page carries a random token made at start; every API
call must send it (a page of another site cannot read it), and the Host header must be this
machine (DNS rebinding). The UI may browse folders of this computer to pick a workspace: it is a
local, single-user tool, never expose it on a network (use `dlnet serve` for remote AI clients).
"""

from __future__ import annotations

import contextlib
import json
import mimetypes
import os
import re
import secrets
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import __version__, cli_schema, envsetup, mcp_clients, mcp_tools, service

STATIC = Path(__file__).resolve().parent / "ui"
UPLOAD_LIMIT = 8 * 1024**3


def in_container() -> bool:
    """True inside the official container image (Containerfile sets DLNET_CONTAINER=1): the MCP
    server then listens on all interfaces of the container, which the host publishes on
    127.0.0.1, and the AI clients' own configuration files (on the host) are not DLNet's to edit."""
    return os.environ.get("DLNET_CONTAINER") == "1"


def public_port(port: int) -> int:
    """The host port the container's MCP `port` is published on (DLNET_MCP_PUBLIC_PORT, else the same)."""
    with contextlib.suppress(ValueError):
        return int(os.environ.get("DLNET_MCP_PUBLIC_PORT") or port)
    return port


def ui_public_port(port: int) -> int:
    """The host port the dashboard is published on, when it differs from the container's (DLNET_UI_PUBLIC_PORT)."""
    with contextlib.suppress(ValueError):
        return int(os.environ.get("DLNET_UI_PUBLIC_PORT") or port)
    return port


def state_file() -> Path:
    return Path(os.environ.get("DLNET_UI_STATE") or Path.home() / ".dlnet" / "ui.json")


def load_state() -> dict:
    try:
        return json.loads(state_file().read_text())
    except (OSError, ValueError):
        return {}


def save_state(st: dict) -> None:
    """Written readable by this user only: it holds the MCP server's token."""
    f = state_file()
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f.name + ".tmp")
    tmp.write_text(json.dumps(st, indent=1))
    with contextlib.suppress(OSError):
        os.chmod(tmp, 0o600)
    tmp.replace(f)


MCP_DEFAULTS = {"port": 8765, "lan": False, "max_jobs": 1, "max_budget": "12h", "allow_fetch": False,
                "autostart": False}  # fmt: skip


def mcp_defaults() -> dict:
    """In the container the server starts with the dashboard: nobody is at a terminal to start it."""
    return {**MCP_DEFAULTS, "autostart": True} if in_container() else dict(MCP_DEFAULTS)


def mcp_settings() -> dict:
    """The MCP server's settings and token, kept between starts so registered clients keep working."""
    st = load_state()
    cfg = {
        **mcp_defaults(),
        **{k: v for k, v in (st.get("mcp") or {}).items() if k in (*MCP_DEFAULTS, "token")},
    }
    if os.environ.get("DLNET_TOKEN") and cfg.get("token") != os.environ["DLNET_TOKEN"]:
        cfg["token"] = os.environ[
            "DLNET_TOKEN"
        ]  # a token given to `podman run -e` wins and is kept
        st["mcp"] = cfg
        save_state(st)
    if not cfg.get("token"):
        cfg["token"] = secrets.token_urlsafe(24)
        st["mcp"] = cfg
        save_state(st)
    return cfg


def save_mcp_settings(body: dict) -> dict:
    cfg = mcp_settings()
    for k, d in mcp_defaults().items():
        if k in body:
            v = body[k]
            cfg[k] = bool(v) if isinstance(d, bool) else int(v) if isinstance(d, int) else str(v)
    if not 1 <= cfg["port"] <= 65535 or not 1 <= cfg["max_jobs"] <= 64:
        raise service.ServiceError("port 1-65535, jobs at a time 1-64")
    if body.get("rotate_token"):
        if os.environ.get("DLNET_TOKEN"):
            raise service.ServiceError(
                "the token is set by DLNET_TOKEN: change it where the program is started"
            )
        cfg["token"] = secrets.token_urlsafe(24)
    st = load_state()
    st["mcp"] = cfg
    save_state(st)
    return cfg


def lan_address() -> str | None:
    """The address other machines of the local network reach this one at (no packet is sent)."""
    with contextlib.suppress(OSError), socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.connect(("10.255.255.255", 1))
        return s.getsockname()[0]
    return None


class McpProcess:
    """`dlnet serve` started and stopped from the AI screen."""

    def __init__(self):
        self.proc: subprocess.Popen | None = None
        self.cfg: dict = {}
        self.log: Path | None = None
        self.started: float | None = None

    def running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def status(self) -> dict:
        lan = bool(self.cfg.get("lan"))
        port = self.cfg.get("port", 8765)
        host = (lan_address() or "0.0.0.0") if lan else "127.0.0.1"
        shown = public_port(port) if in_container() else port  # the port the host reaches it on
        if in_container():
            host = "127.0.0.1"  # published on the host's loopback (or its address, with --publish)
        return {"running": self.running(), "url": f"http://{host}:{shown}/mcp",
                "local_url": f"http://127.0.0.1:{port}/mcp", "container": in_container(), **self.cfg,
                "pid": self.proc.pid if self.running() else None, "started": self.started,
                "exit_code": None if self.proc is None or self.running() else self.proc.returncode}  # fmt: skip

    def activity(self) -> dict | None:
        """The server's `GET /status`: connected clients, sessions, recent tool calls, jobs."""
        if not self.running():
            return None
        req = urllib.request.Request(f"http://127.0.0.1:{self.cfg['port']}/status",
                                     headers={"Authorization": f"Bearer {self.cfg['token']}"})  # fmt: skip
        try:
            with urllib.request.urlopen(req, timeout=2) as r:
                return json.loads(r.read())
        except (OSError, ValueError):
            return None

    def cancel(self, job_id: str) -> dict:
        """Cancel a job of the server through its own tool (the job belongs to that process)."""
        return self.call("dlnet_cancel", {"job_id": job_id})

    def call(self, tool: str, args: dict) -> dict:
        port, token = self.cfg["port"], self.cfg["token"]
        url = f"http://127.0.0.1:{port}/mcp"
        head = {"Authorization": f"Bearer {token}", "Content-Type": "application/json",
                "Accept": "application/json", "MCP-Protocol-Version": "2025-11-25"}  # fmt: skip
        init = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
            "protocolVersion": "2025-11-25", "capabilities": {}, "clientInfo": {"name": "dlnet-ui", "version": __version__}}}  # fmt: skip
        with urllib.request.urlopen(
            urllib.request.Request(url, json.dumps(init).encode(), head), timeout=10
        ) as r:
            sid = r.headers.get("Mcp-Session-Id")
        msg = {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": tool, "arguments": args},
        }
        req = urllib.request.Request(
            url, json.dumps(msg).encode(), {**head, "Mcp-Session-Id": sid or ""}
        )
        with urllib.request.urlopen(req, timeout=30) as r:
            res = json.loads(r.read())["result"]
        if res.get("isError"):
            raise service.ServiceError(res["content"][0]["text"])
        return res["structuredContent"]

    @staticmethod
    def _port_free(port: int) -> bool:
        with socket.socket() as s:
            return s.connect_ex(("127.0.0.1", port)) != 0

    def start(self, workspace: Path, cfg: dict) -> dict:
        self.stop()
        port = int(cfg.get("port") or 8765)
        for _ in range(40):  # a server stopped a moment ago may still hold the port
            if self._port_free(port):
                break
            time.sleep(0.25)
        else:
            raise service.ServiceError(f"port {port} is used by another program: pick another port")
        token = cfg.get("token") or mcp_settings()["token"]
        lan = bool(cfg.get("lan"))
        self.cfg = {"port": port, "lan": lan, "token": token, "allow_fetch": bool(cfg.get("allow_fetch")),
                    "max_jobs": int(cfg.get("max_jobs") or 1), "max_budget": str(cfg.get("max_budget") or "12h")}  # fmt: skip
        wide = (
            lan or in_container()
        )  # in the container the published port reaches the server only if it listens on all interfaces
        argv = [*service.python(), "serve", "--workspace", str(workspace), "--port", str(port),
                "--host", "0.0.0.0" if wide else "127.0.0.1", "--max-jobs", str(self.cfg["max_jobs"]),
                "--max-budget", self.cfg["max_budget"]]  # fmt: skip
        if self.cfg["allow_fetch"]:
            argv.append("--allow-fetch")
        if lan and not in_container():  # the advertised address must pass the server's Host check
            ip = lan_address()
            if ip:
                argv += ["--allow-host", f"{ip}:{port}"]
        (workspace / "jobs").mkdir(parents=True, exist_ok=True)
        self.log = workspace / "jobs" / "mcp-server.log"
        env = {**os.environ, "DLNET_TOKEN": token, "PYTHONUNBUFFERED": "1"}
        with open(self.log, "ab") as log:
            self.proc = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                         env=env)  # fmt: skip
        self.started = time.time()
        for _ in range(240):  # until it answers /healthz (or exits)
            if not self.running():
                break
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=1).read()
                break
            except OSError:
                time.sleep(0.25)
        if not self.running():
            raise service.ServiceError("the MCP server stopped at start: " + " ".join(self.tail(3)))
        return self.status()

    def stop(self) -> None:
        if self.running():
            self.proc.terminate()
            try:
                self.proc.wait(10)
            except subprocess.TimeoutExpired:
                self.proc.kill()

    def tail(self, lines: int = 60) -> list[str]:
        if not self.log or not self.log.exists():
            return []
        text = self.log.read_bytes()[-32_000:].decode("utf-8", errors="replace")
        return text.splitlines()[-lines:]

    def test(self) -> dict:
        """What an AI client does first: initialize, then list the tools (MCP 2025-11-25)."""
        if not self.running():
            return {"ok": False, "error": "the server is not running"}
        port, token = self.cfg["port"], self.cfg["token"]
        url = f"http://127.0.0.1:{port}/mcp"
        head = {"Authorization": f"Bearer {token}", "Content-Type": "application/json",
                "Accept": "application/json, text/event-stream", "MCP-Protocol-Version": "2025-11-25"}  # fmt: skip
        t0 = time.time()
        for _ in range(8):  # a server that has just started may not accept connections yet
            with socket.socket() as s:
                if s.connect_ex(("127.0.0.1", port)) == 0:
                    break
            time.sleep(0.25)
        try:
            init = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
                "protocolVersion": "2025-11-25", "capabilities": {}, "clientInfo": {"name": "dlnet-ui", "version": __version__}}}  # fmt: skip
            req = urllib.request.Request(url, json.dumps(init).encode(), head)
            with urllib.request.urlopen(req, timeout=10) as r:
                info = json.loads(r.read())["result"]
                sid = r.headers.get("Mcp-Session-Id")
            h2 = {**head, **({"Mcp-Session-Id": sid} if sid else {})}
            note = {"jsonrpc": "2.0", "method": "notifications/initialized"}
            urllib.request.urlopen(
                urllib.request.Request(url, json.dumps(note).encode(), h2), timeout=10
            ).read()
            lst = {"jsonrpc": "2.0", "id": 2, "method": "tools/list"}
            with urllib.request.urlopen(
                urllib.request.Request(url, json.dumps(lst).encode(), h2), timeout=10
            ) as r:
                tools = json.loads(r.read())["result"]["tools"]
        except (OSError, ValueError, KeyError) as e:
            return {"ok": False, "error": f"{type(e).__name__}: {e}"}
        return {"ok": True, "server": info.get("serverInfo"), "protocol": info.get("protocolVersion"),
                "tools": len(tools), "ms": round((time.time() - t0) * 1000)}  # fmt: skip


class App:
    """What the handlers share: the token, the open workspace and its Service, the MCP process."""

    def __init__(self, workspace: Path, port: int):
        self.token = secrets.token_urlsafe(24)
        self.port = port
        self.lock = threading.Lock()
        self.mcp = McpProcess()
        self.svc: mcp_tools.Service | None = None
        self.open(workspace, create=True)  # the first start: ./dlnet-workspace does not exist yet

    @property
    def ws(self) -> service.Workspace:
        return self.svc.ws

    def open(self, path: Path, create: bool = False) -> None:
        path = Path(path).expanduser().resolve()
        if not path.is_dir():
            if not create:
                raise service.ServiceError(f"{path} is not a folder")
            path.mkdir(parents=True)
        with self.lock:
            if self.svc is not None:
                self.svc.close()
            self.svc = mcp_tools.Service(str(path), max_jobs=1, default_wait=0)
            for sub in ("data", "runs", "papers"):
                (path / sub).mkdir(exist_ok=True)
        st = load_state()
        recent = [p for p in st.get("recent", []) if p != str(path)]
        st["recent"] = [str(path), *recent][:12]
        save_state(st)

    def runs(self) -> list[dict]:
        root = self.ws.root
        jobs = {}
        for j in self.svc.jobs.jobs.values():
            if j.kind == "design" and j.out:
                prev = jobs.get(j.out)
                if prev is None or j.created > prev.created:
                    jobs[j.out] = j
        out = []
        for d in sorted((root / "runs").glob("*")):
            if not d.is_dir() or d.name.startswith("_"):
                continue
            rel = self.ws.rel(d)
            j = jobs.get(rel)
            row = {"name": d.name, "path": rel, "modified": d.stat().st_mtime, "status": "empty"}
            if j is not None:
                row["status"], row["job_id"] = j.status, j.id
                row["command"] = j.argv
                if j.status in ("running", "queued"):
                    tail = self.svc.jobs.log_tail(j, 1)
                    row["progress"] = tail[0] if tail else ""
            board = d / "leaderboard.json"
            if board.exists():
                with contextlib.suppress(OSError, ValueError, KeyError, IndexError):
                    b = json.loads(board.read_text())
                    t = b["top_k"][0]
                    row.update(status=row["status"] if j is not None and j.status in ("running", "queued")
                               else "done", task=b.get("task"), metric=b.get("metric"), top1=t["name"],
                               val=t.get("val_mean"), val_std=t.get("val_std"), n_runs=t.get("n_runs"),
                               test=(t.get("test") or {}).get("score"), papers=len(b.get("papers") or []),
                               budget=(b.get("budget") or {}).get("budget"))  # fmt: skip
            out.append(row)
        return sorted(out, key=lambda r: -r["modified"])

    def run_detail(self, name: str) -> dict:
        d = self.ws.root / "runs" / name
        if not service.NAME.match(name) or not d.is_dir():
            raise service.ServiceError(f"no run {name!r}")
        row = next((r for r in self.runs() if r["name"] == name), {"name": name})
        res = {"run": row, "board": None}
        if (d / "leaderboard.json").exists():
            res["board"] = json.loads((d / "leaderboard.json").read_text())
        if (d / "results.tex").exists():
            res["latex"] = (d / "results.tex").read_text(encoding="utf-8")
        res["files"] = [e for e in self.ws.listing(self.ws.rel(d), 2, 400)["entries"]]
        if row.get("job_id"):
            res["log"] = self.svc.jobs.log_tail(self.svc.jobs.get(row["job_id"]), 30)
        return res

    # ------------------------------------------------------------------ dashboard

    def jobs(self) -> list[dict]:
        """Every job of the workspace: started here, by the MCP server (an AI client) or by another
        `dlnet serve` on the same folder; `origin` says which."""
        mcp_pid = self.mcp.proc.pid if self.mcp.running() else None
        rows = self.svc.jobs.on_disk(200)
        for r in rows:
            r["origin"] = "ui" if r["local"] else "mcp" if r["owner"] == mcp_pid else "other"
        return rows

    def job_log(self, job_id: str, offset: int = 0) -> dict:
        """The log of a job from byte `offset` (at most 256 KB at a time): the page follows it."""
        if not JOB_ID.match(job_id or ""):
            raise service.ServiceError(f"bad job id {job_id!r}")
        row = next((r for r in self.jobs() if r["job_id"] == job_id), None)
        if row is None:
            raise service.ServiceError(f"unknown job {job_id!r}")
        f = self.ws.root / "jobs" / f"{job_id}.log"
        size = f.stat().st_size if f.exists() else 0
        offset = max(0, min(int(offset), size))
        if size - offset > LOG_CHUNK:  # far behind: jump to the last chunk
            offset = size - LOG_CHUNK
        text = ""
        if size > offset:
            with open(f, "rb") as fh:
                fh.seek(offset)
                text = fh.read(size - offset).decode("utf-8", errors="replace")
        return {"job": row, "text": text, "offset": offset, "size": size}

    def cancel(self, job_id: str) -> dict:
        row = next((r for r in self.jobs() if r["job_id"] == job_id), None)
        if row is None:
            raise service.ServiceError(f"unknown job {job_id!r}")
        if row["origin"] == "ui":
            return self.svc.call("dlnet_cancel", {"job_id": job_id})
        if row["origin"] == "mcp":
            return self.mcp.cancel(job_id)
        raise service.ServiceError(
            f"job {job_id} belongs to another DLNet process (pid {row['owner']}): stop it there"
        )

    def command(self, name: str, values: dict) -> dict:
        """Run one CLI command (a form of the Commands page) as a job in the workspace."""
        line = cli_schema.argv(name, values)
        out = None
        if name in ("design", "unfold", "gan") and values.get("out"):
            with contextlib.suppress(service.ServiceError):
                out = self.ws.path(str(values["out"]))
        j = self.svc.jobs.submit("cli" if name not in ("design", "plan") else name,
                                 [*service.python(), *line], cwd=self.ws.root, out=out,
                                 title="dlnet " + " ".join(line)[:160])  # fmt: skip
        return {"job_id": j.id, "argv": ["dlnet", *line]}

    def colab_api(self, method: str, sub: str, q: dict, body: dict) -> dict:
        """The Colab card of the Lab page: status and usage, login (URL, then the pasted code), settings, stop."""
        c = self.svc.colab
        if sub in ("", "/"):
            c.start_polling()  # the balance history grows while the Lab page is used
            return c.summary(fresh=q.get("refresh") == "1")
        if sub == "/estimate":
            return c.estimate(int(q.get("trials") or 1), float(q.get("hours") or 1.0))
        if method != "POST":
            raise KeyError(sub)
        if sub == "/login":
            return c.login.start()
        if sub == "/login/code":
            return c.login.submit(str(body.get("code") or ""))
        if sub == "/login/cancel":
            c.login.cancel()
            return c.login.snapshot()
        if sub == "/logout":
            return c.logout()
        if sub == "/stop":
            return c.stop_session(str(body.get("name") or ""))
        if sub == "/settings":
            return c.set_settings(body)
        raise KeyError(sub)

    def models(self) -> list[dict]:
        """Every network a design run proposed (one row per Top-K package), best first per run."""
        rows = []
        for d in sorted((self.ws.root / "runs").glob("*/leaderboard.json")):
            run = d.parent
            if run.name.startswith("_"):
                continue
            with contextlib.suppress(OSError, ValueError, KeyError, TypeError):
                b = json.loads(d.read_text())
                for t in b.get("top_k") or []:
                    pkg = run / t["name"]
                    svg = pkg / "architecture.svg"
                    rows.append({"run": run.name, "rank": t.get("rank"), "name": t["name"],
                                 "family": t.get("family") or (t.get("config") or {}).get("family"),
                                 "params": t.get("params"), "flops": t.get("flops"),
                                 "val": t.get("val_mean"), "val_std": t.get("val_std"), "n_runs": t.get("n_runs"),
                                 "test": (t.get("test") or {}).get("score"), "task": b.get("task"),
                                 "metric": b.get("metric"), "package": self.ws.rel(pkg) if pkg.is_dir() else None,
                                 "diagram": self.ws.rel(svg) if svg.exists() else None,
                                 "trained": (pkg / "model.pt").exists(), "modified": d.stat().st_mtime})  # fmt: skip
        return sorted(rows, key=lambda r: (-r["modified"], r["rank"] or 0))

    def import_file(self, src: str, name: str | None, overwrite: bool = False) -> dict:
        """Copy a file of this computer (picked in the folder browser) into data/ or papers/."""
        f = Path(src).expanduser().resolve()
        if not f.is_file():
            raise service.ServiceError(f"{f} is not a file")
        name = name or f.name
        if not service.NAME.match(name):
            raise service.ServiceError(f"file name {name!r}: letters, digits, . _ - only")
        dest = self.ws.root / ("papers" if f.suffix.lower() in (".yaml", ".yml") else "data") / name
        if dest.exists() and not overwrite:
            raise service.ServiceError(f"{self.ws.rel(dest)} exists")
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(dest.name + ".part")
        shutil.copyfile(f, tmp)
        tmp.replace(dest)
        return {"path": self.ws.rel(dest), "bytes": dest.stat().st_size}

    def trash(self, name: str) -> dict:
        """Move a run to runs/_trash/ (kept, hidden from the lists; delete it there by hand)."""
        d = self.ws.root / "runs" / name
        if not service.NAME.match(name) or not d.is_dir():
            raise service.ServiceError(f"no run {name!r}")
        if any(r["status"] in ("running", "queued") for r in self.runs() if r["name"] == name):
            raise service.ServiceError(f"run {name!r} is still running: stop it first")
        dest = self.ws.root / "runs" / "_trash" / f"{name}-{time.strftime('%Y%m%d-%H%M%S')}"
        dest.parent.mkdir(parents=True, exist_ok=True)
        d.rename(dest)
        return {"moved_to": self.ws.rel(dest)}

    def clients(self, activity: dict | None = None) -> list[dict]:
        st = self.mcp.status()
        cfg = mcp_settings()
        server = {"running": st["running"], "url": f"http://127.0.0.1:{st.get('port') or cfg['port']}/mcp",
                  "token": st.get("token") or cfg["token"]}  # fmt: skip
        return mcp_clients.status(
            server, (activity or {}).get("clients") or [], time.time(), container=in_container()
        )

    def connect(self, client: str, on: bool) -> dict:
        if client not in mcp_clients.CLIENTS:
            raise service.ServiceError(f"unknown client {client!r}")
        if in_container():
            raise service.ServiceError(
                "DLNet runs in a container: the client's configuration is on your computer, "
                "use the command shown under Manual setup"
            )
        if not on:
            return mcp_clients.disconnect(client)
        cfg = mcp_settings()
        port = self.mcp.cfg.get("port") if self.mcp.running() else cfg["port"]
        token = self.mcp.cfg.get("token") if self.mcp.running() else cfg["token"]
        return mcp_clients.connect(client, f"http://127.0.0.1:{port}/mcp", token)

    def overview(self) -> dict:
        runs, jobs = self.runs(), self.jobs()
        act = self.mcp.activity()
        best = [r for r in runs if r.get("top1")][:8]
        return {"workspace": str(self.ws.root), "version": __version__,
                "counts": {"runs": len(runs), "models": len(self.models()),
                           "data": sum(1 for f in (self.ws.root / "data").rglob("*") if f.is_file()),
                           "running": sum(1 for j in jobs if j["status"] == "running"),
                           "queued": sum(1 for j in jobs if j["status"] == "queued"),
                           "failed": sum(1 for j in jobs if j["status"] in ("failed", "lost"))},
                "runs": best, "jobs": jobs[:8], "mcp": self.mcp.status() | {"token": None},
                "clients": self.clients(act), "calls": (act or {}).get("calls", [])[:8]}  # fmt: skip


JOB_ID = re.compile(r"^job-[0-9]{10}-[0-9a-f]{6}$")
LOG_CHUNK = 256 * 1024


def reveal(path: Path) -> None:
    """Open a folder in the file manager of this computer."""
    if sys.platform == "win32":  # pragma: no cover - Windows (coverage is measured on Linux)
        os.startfile(path)
        return
    opener = "open" if sys.platform == "darwin" else "xdg-open"
    if not shutil.which(opener):
        raise service.ServiceError(f"no file manager found ({opener}); the folder is {path}")
    subprocess.Popen([opener, str(path)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def browse(path: str | None, files: bool = False) -> dict:
    p = Path(path).expanduser() if path else Path.home()
    p = p.resolve()
    if not p.is_dir():
        raise service.ServiceError(f"{p} is not a folder")
    dirs, found = [], []
    with contextlib.suppress(OSError):
        for c in sorted(p.iterdir(), key=lambda c: c.name.lower()):
            if c.name.startswith("."):
                continue
            with contextlib.suppress(OSError):
                if c.is_dir():
                    dirs.append(
                        {
                            "name": c.name,
                            "workspace": (c / "runs").is_dir() or (c / "data").is_dir(),
                        }
                    )
                elif files and c.suffix.lower() in IMPORTABLE:
                    found.append({"name": c.name, "bytes": c.stat().st_size})
    return {"path": str(p), "parent": str(p.parent) if p.parent != p else None, "dirs": dirs[:500],
            "files": found[:500], "home": str(Path.home()),
            "workspace": (p / "runs").is_dir() or (p / "data").is_dir()}  # fmt: skip


IMPORTABLE = (".csv", ".npz", ".npy", ".mat", ".yaml", ".yml", ".json")


class Handler(BaseHTTPRequestHandler):
    server_version = f"dlnet-ui/{__version__}"
    protocol_version = "HTTP/1.1"

    @property
    def app(self) -> App:
        return self.server.app  # type: ignore[attr-defined]

    def log_message(self, fmt, *args):  # quiet: the terminal is the user's
        pass

    def _send(self, code: int, body=b"", ctype="application/json", headers=None) -> None:
        if not isinstance(body, bytes):
            body = json.dumps(body, default=str).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _ports(self) -> tuple:
        """The port the page is reached on: its own, and in a container the one it is published on."""
        return (self.app.port, ui_public_port(self.app.port))

    def _host_ok(self) -> bool:
        host = (self.headers.get("Host") or "").lower()
        return any(host in (f"127.0.0.1:{p}", f"localhost:{p}") for p in self._ports())

    def _guard(self) -> bool:
        if not self._host_ok():
            self._send(403, {"error": "this interface only answers on 127.0.0.1 / localhost"})
            return False
        origin = self.headers.get("Origin")
        if origin and not any(
            origin.lower() in (f"http://127.0.0.1:{p}", f"http://localhost:{p}")
            for p in self._ports()
        ):
            self._send(403, {"error": "cross-origin request refused"})
            return False
        if not secrets.compare_digest(self.headers.get("X-DLNet-Token", ""), self.app.token):
            self._send(401, {"error": "missing or wrong UI token: reload the page"})
            return False
        return True

    def _json(self) -> dict:
        n = int(self.headers.get("Content-Length") or 0)
        if n > 2_000_000:
            raise service.ServiceError("request too large")
        raw = self.rfile.read(n) if n else b"{}"
        body = json.loads(raw or b"{}")
        if not isinstance(body, dict):
            raise service.ServiceError("the body must be a JSON object")
        return body

    # ------------------------------------------------------------------ static

    def _static(self, rel: str) -> None:
        if rel in ("", "index.html"):
            html = (STATIC / "index.html").read_text(encoding="utf-8")
            html = html.replace("__TOKEN__", self.app.token).replace("__VERSION__", __version__)
            return self._send(200, html.encode(), "text/html; charset=utf-8",
                              {"Content-Security-Policy": "default-src 'self'; img-src 'self' data:; "
                               "style-src 'self' 'unsafe-inline'; script-src 'self'; connect-src 'self'; frame-ancestors 'none'"})  # fmt: skip
        f = (STATIC / rel).resolve()
        if STATIC not in f.parents or not f.is_file():
            return self._send(404, {"error": "not found"})
        ctype = mimetypes.guess_type(f.name)[0] or "application/octet-stream"
        if ctype.startswith("text/") or ctype in ("application/javascript", "application/json"):
            ctype += "; charset=utf-8"
        return self._send(200, f.read_bytes(), ctype)

    # ------------------------------------------------------------------ verbs

    def do_GET(self):
        url = urllib.parse.urlsplit(self.path)
        if not url.path.startswith(("/api/", "/files/")):
            if not self._host_ok():
                return self._send(
                    403, {"error": "this interface only answers on 127.0.0.1 / localhost"}
                )
            return self._static(url.path.lstrip("/").removeprefix("static/"))
        if url.path.startswith("/files/"):
            return self._download(urllib.parse.unquote(url.path[len("/files/") :]), url.query)
        if not self._guard():
            return None
        q = dict(urllib.parse.parse_qsl(url.query))
        return self._api("GET", url.path, q, {})

    def do_POST(self):
        url = urllib.parse.urlsplit(self.path)
        if not self._guard():
            return None
        try:
            body = self._json()
        except (ValueError, service.ServiceError) as e:
            return self._send(400, {"error": str(e)})
        return self._api("POST", url.path, {}, body)

    def do_PUT(self):
        url = urllib.parse.urlsplit(self.path)
        if not self._guard():
            return None
        rel = (
            urllib.parse.unquote(url.path[len("/files/") :])
            if url.path.startswith("/files/")
            else ""
        )
        if not rel.startswith(("data/", "papers/")):
            return self._send(400, {"error": "upload into data/ or papers/"})
        try:
            n = int(self.headers.get("Content-Length") or -1)
            if n < 0 or n > UPLOAD_LIMIT:
                raise service.ServiceError("Content-Length required, at most 8 GB")
            dest = self.app.ws.path(rel)
            if dest.exists() and self.headers.get("X-Overwrite") != "1":
                raise service.ServiceError(f"{rel} exists")
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_name(dest.name + ".part")
            left = n
            with open(tmp, "wb") as f:
                while left:
                    chunk = self.rfile.read(min(left, 1 << 20))
                    if not chunk:
                        raise service.ServiceError("upload cut short")
                    f.write(chunk)
                    left -= len(chunk)
            tmp.replace(dest)
        except service.ServiceError as e:
            return self._send(400, {"error": str(e)})
        return self._send(200, {"path": rel, "bytes": n})

    def _download(self, rel: str, query: str) -> None:
        q = dict(urllib.parse.parse_qsl(query))
        # links in <img>/<a> cannot send a header: the token comes in the query
        if not self._host_ok() or not secrets.compare_digest(q.get("t", ""), self.app.token):
            return self._send(401, {"error": "missing or wrong UI token"})
        try:
            f = self.app.ws.path(rel, must_exist=True)
        except service.ServiceError as e:
            return self._send(404, {"error": str(e)})
        if not f.is_file():
            return self._send(404, {"error": "not a file"})
        ctype = mimetypes.guess_type(f.name)[0] or "application/octet-stream"
        if f.suffix in (".py", ".md", ".yaml", ".yml", ".tex", ".log", ".csv", ".txt", ".json"):
            ctype = "text/plain; charset=utf-8"  # shown, never run, by the browser
        headers = {"Content-Security-Policy": "sandbox"}
        if q.get("download"):
            headers["Content-Disposition"] = f'attachment; filename="{f.name}"'
        return self._send(200, f.read_bytes(), ctype, headers)

    # ------------------------------------------------------------------ API

    def _api(self, method: str, path: str, q: dict, body: dict) -> None:
        app = self.app
        try:
            if path == "/api/state":
                st = load_state()
                return self._send(200, {"version": __version__, "workspace": str(app.ws.root),
                                        "recent": [p for p in st.get("recent", []) if Path(p).is_dir()],
                                        "mcp": app.mcp.status()})  # fmt: skip
            if path == "/api/browse":
                return self._send(200, browse(q.get("path"), bool(q.get("files"))))
            if path == "/api/overview":
                return self._send(200, app.overview())
            if path == "/api/jobs":
                return self._send(200, {"jobs": app.jobs()})
            if path == "/api/job/log":
                return self._send(200, app.job_log(q.get("id", ""), int(q.get("offset") or 0)))
            if path == "/api/job/cancel" and method == "POST":
                return self._send(200, app.cancel(str(body["id"])))
            if path == "/api/models":
                return self._send(200, {"models": app.models()})
            if path == "/api/commands":
                return self._send(200, {"commands": cli_schema.commands()})
            if path == "/api/command" and method == "POST":
                return self._send(200, app.command(str(body["command"]), body.get("values") or {}))
            if path == "/api/import" and method == "POST":
                return self._send(
                    200,
                    app.import_file(
                        str(body["src"]), body.get("name"), bool(body.get("overwrite"))
                    ),
                )
            if path == "/api/reveal" and method == "POST":
                reveal(app.ws.path(str(body.get("path") or "."), must_exist=True))
                return self._send(200, {"ok": True})
            if path == "/api/run/trash" and method == "POST":
                return self._send(200, app.trash(str(body["name"])))
            if path == "/api/clients":
                return self._send(200, {"clients": app.clients(app.mcp.activity())})
            if path == "/api/clients/connect" and method == "POST":
                return self._send(
                    200, app.connect(str(body["client"]), body.get("on", True) is not False)
                )
            if path == "/api/mcp/settings" and method == "POST":
                return self._send(
                    200, {k: v for k, v in save_mcp_settings(body).items() if k != "token"}
                )
            if path == "/api/workspace" and method == "POST":
                app.open(Path(body["path"]), bool(body.get("create")))
                return self._send(200, {"workspace": str(app.ws.root)})
            if path == "/api/runs":
                return self._send(200, {"runs": app.runs()})
            if path.startswith("/api/run/"):
                return self._send(
                    200, app.run_detail(urllib.parse.unquote(path[len("/api/run/") :]))
                )
            if path.startswith("/api/tool/") and method == "POST":
                name = path[len("/api/tool/") :]
                if name in (
                    "dlnet_design",
                    "dlnet_plan",
                    "dlnet_job",
                    "dlnet_paper",
                    "dlnet_train",
                ):
                    body.setdefault("wait", 0)  # the page polls; a request never blocks
                return self._send(200, {"ok": True, "result": app.svc.call(name, body)})
            if path.startswith("/api/lab/colab"):
                return self._send(
                    200, app.colab_api(method, path[len("/api/lab/colab") :], q, body)
                )
            if path == "/api/tools":
                return self._send(
                    200,
                    {
                        "tools": [
                            {"name": t["name"], "title": t.get("title")} for t in mcp_tools.TOOLS
                        ]
                    },
                )
            if path == "/api/mcp":
                act = app.mcp.activity()
                return self._send(200, {**app.mcp.status(), "log": app.mcp.tail(), "settings": mcp_settings(),
                                        "activity": act, "clients": app.clients(act)})  # fmt: skip
            if path == "/api/mcp/start" and method == "POST":
                cfg = save_mcp_settings(body)
                return self._send(200, app.mcp.start(app.ws.root, cfg))
            if path == "/api/mcp/stop" and method == "POST":
                app.mcp.stop()
                return self._send(200, app.mcp.status())
            if path == "/api/mcp/test" and method == "POST":
                return self._send(200, app.mcp.test())
        except KeyError as e:
            return self._send(400, {"ok": False, "error": f"unknown or missing: {e}"})
        except urllib.error.URLError as e:
            return self._send(
                502, {"ok": False, "error": f"the MCP server did not answer: {e.reason}"}
            )
        except (service.ServiceError, ValueError, OSError, SystemExit) as e:
            # library code reports bad input the way the CLI does, with SystemExit(message): an
            # uncaught one would end the request thread and drop the connection without a reply
            return self._send(400, {"ok": False, "error": str(e)})
        return self._send(404, {"error": f"no endpoint {method} {path}"})


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def make_server(workspace, port: int = 8766, bind: str = "127.0.0.1") -> Server:
    srv = Server((bind, port), Handler)
    srv.app = App(Path(workspace), srv.server_address[1])  # type: ignore[attr-defined]
    return srv


def add_parser(sub):
    p = sub.add_parser(
        "ui", help="optional web interface on this machine (the CLI stays the main tool)"
    )
    p.add_argument("--workspace", help="folder with data/, runs/, papers/ (default: the last one used, "
                   "else ./dlnet-workspace)")  # fmt: skip
    p.add_argument("--port", type=int, default=8766)
    p.add_argument("--no-browser", action="store_true", help="do not open the browser")
    p.add_argument("--bind", default=os.environ.get("DLNET_UI_BIND", "127.0.0.1"),
                   help="address to listen on (default 127.0.0.1; 0.0.0.0 inside a container, published "
                   "on the host with -p 127.0.0.1:8766:8766). Requests must still name 127.0.0.1 / "
                   "localhost and carry the page's token")  # fmt: skip
    return p


def auto_env(app: App) -> str | None:
    """In the container, a GPU on the host with no matching torch yet starts `dlnet env setup --auto` as a
    job (visible on the Jobs page). Off with DLNET_AUTO_ENV=0. Returns the job id."""
    if not os.environ.get("DLNET_CONTAINER") or os.environ.get("DLNET_AUTO_ENV") == "0":
        return None
    if (envsetup.env_dir() / envsetup.MARKER).exists():
        return None
    sc = envsetup.scan()
    if not sc["gpus"] or not envsetup.plan(sc)["gpu_wheel"]:
        return None
    return app.command("env", {"action": "setup", "auto": True})["job_id"]


def run(args) -> int:
    recent = load_state().get("recent") or []
    ws = args.workspace or next((p for p in recent if Path(p).is_dir()), None) or "dlnet-workspace"
    try:
        srv = make_server(ws, args.port, getattr(args, "bind", "127.0.0.1"))
    except OSError as e:
        print(f"[ui] cannot listen on {getattr(args, 'bind', '127.0.0.1')}:{args.port}: {e} (use --port)",
              file=sys.stderr)  # fmt: skip
        return 2
    url = f"http://127.0.0.1:{srv.server_address[1]}/"
    if (jid := auto_env(srv.app)) is not None:  # pragma: no cover - needs a container with a GPU
        print(f"[ui] GPU found: installing the matching PyTorch (job {jid})", file=sys.stderr)
    cfg = mcp_settings()
    if cfg.get("autostart"):
        try:
            srv.app.mcp.start(srv.app.ws.root, cfg)
            print(
                f"[ui] MCP server started on {srv.app.mcp.status()['url']} (autostart)",
                file=sys.stderr,
            )
        except (service.ServiceError, OSError) as e:
            print(f"[ui] MCP autostart failed: {e}", file=sys.stderr)
    print(
        f"[ui] DLNet {__version__} at {url}  (workspace {srv.app.ws.root}; Ctrl+C to stop)",
        file=sys.stderr,
    )
    if not args.no_browser:
        with contextlib.suppress(Exception):
            webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("[ui] stopping", file=sys.stderr)
    finally:
        srv.app.mcp.stop()
        srv.app.svc.close()
        srv.server_close()
    return 0
