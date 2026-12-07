"""Google Colab as a place to train: a thin layer over the official `colab` command (google-colab-cli).

DLNet never talks to Google itself. Everything goes through the `colab` program (`pip install
google-colab-cli`; Linux and macOS only), so what Google changes stays inside that program, and this module
only (1) starts it with the right environment, (2) reads the text it prints, and (3) keeps the history
of the compute-unit balance. Formats read here (colab 0.8):

    colab usage     "Current balance: 93.40 compute units" / "Usage rate: 1.76/hr" / "Active assignments: 1"
    colab sessions  "[name] endpoint | Hardware: T4 | Shape: Standard | Variant: GPU[ | Status: IDLE]"
                    or "[colab] No active sessions found on server."

A line this module does not understand is never guessed at: it is returned in `unparsed` / `raw`, and the
dashboard shows the text of the program with a warning.

Login is the program's own copy-paste OAuth flow: it prints an authorization URL and reads the code
Google shows. The dashboard runs that process, shows the URL, and writes the pasted code to it. The
token stays where the program keeps it: in a folder of its own (`DLNET_COLAB_DIR`; in the container
`/colab`, a separate volume, mode 0700 / token file 0600) through a file keyring, since a container has
no system keyring; outside a container, the system's own keyring and home are used.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import subprocess
import threading
import time
from pathlib import Path

GPUS = ("T4", "L4", "G4", "H100", "A100")
DEFAULTS = {"warn_units": 10.0, "warn_hours": 1.0, "block_units": 2.0, "max_sessions": 1}
KEYRING = "keyrings.alt.file.PlaintextKeyring"
HISTORY_MAX, HISTORY_KEEP = 6000, 4000
URL = re.compile(r"https://accounts\.google\.com/\S+")
USAGE = {"balance": re.compile(r"Current balance:\s*(-?[\d.,]+)\s*compute units", re.IGNORECASE),
         "rate": re.compile(r"Usage rate:\s*(-?[\d.,]+)\s*/\s*hr", re.IGNORECASE),
         "assignments": re.compile(r"Active assignments:\s*(\d+)", re.IGNORECASE)}  # fmt: skip
SESSION = re.compile(r"^\[(?P<name>[^\]]*)\]\s+(?P<endpoint>\S+)\s*\|\s*Hardware:\s*(?P<hardware>[^|]*?)\s*\|\s*"
                     r"Shape:\s*(?P<shape>[^|]*?)\s*\|\s*Variant:\s*(?P<variant>[^|]*?)\s*(?:\|\s*Status:\s*(?P<status>.*?))?\s*$")  # fmt: skip


def colab_dir() -> Path | None:
    """The folder that holds the Colab login (DLNET_COLAB_DIR; the container: /colab), or None: the user's own."""
    given = os.environ.get("DLNET_COLAB_DIR")
    if given:
        return Path(given).expanduser()
    return Path("/colab") if os.environ.get("DLNET_CONTAINER") else None


def binary() -> str | None:
    return os.environ.get("DLNET_COLAB_BIN") or shutil.which("colab")


def child_env() -> dict:
    """Environment of every `colab` process: its own home and a file keyring when DLNET_COLAB_DIR is in use."""
    env = dict(os.environ)
    d = colab_dir()
    if d is not None:
        d.mkdir(parents=True, exist_ok=True)
        with contextlib.suppress(OSError):
            d.chmod(0o700)
        env.update(HOME=str(d), PYTHON_KEYRING_BACKEND=KEYRING)
        env.pop("XDG_DATA_HOME", None)
        env.pop("XDG_CONFIG_HOME", None)
    return env


def run(args: list[str], timeout: float = 60, stdin: str | None = "") -> tuple[int, str]:
    """(exit code, stdout + stderr) of `colab <args>`; 127 when the program is not installed, 124 on timeout.
    stdin is closed (an empty string) unless given, so a command that wants a login code fails instead of waiting."""
    exe = binary()
    if exe is None:
        return 127, ""
    try:
        p = subprocess.run([exe, *args], capture_output=True, text=True, timeout=timeout, env=child_env(),
                           input=stdin, check=False)  # fmt: skip
    except FileNotFoundError:
        return 127, ""
    except subprocess.TimeoutExpired:
        return 124, f"timed out after {timeout:.0f} s: colab {' '.join(args[:2])}"
    return p.returncode, (p.stdout or "") + (p.stderr or "")


def popen(args: list[str], **kw) -> subprocess.Popen:
    exe = binary()
    if exe is None:
        raise FileNotFoundError("colab")
    return subprocess.Popen([exe, *args], env=child_env(), text=True, **kw)


# ----------------------------------------------------------------------------- reading the program's text


def _num(s: str) -> float:
    return float(s.replace(",", ""))


def parse_usage(text: str) -> dict | None:
    """{balance, rate, assignments} from `colab usage`, or None when the format is not the one expected."""
    m = {k: rx.search(text) for k, rx in USAGE.items()}
    if not (m["balance"] and m["rate"]):
        return None
    return {"balance": _num(m["balance"].group(1)), "rate": _num(m["rate"].group(1)),
            "assignments": int(m["assignments"].group(1)) if m["assignments"] else None}  # fmt: skip


def parse_sessions(text: str) -> tuple[list[dict], list[str]]:
    """(sessions, unparsed lines) from `colab sessions`."""
    out, bad = [], []
    for line in text.splitlines():
        line = line.strip()
        if not line or "No active sessions" in line or line.startswith("Warning:"):
            continue
        m = SESSION.match(line)
        if m:
            out.append({k: (v or "").strip() or None for k, v in m.groupdict().items()})
        else:
            bad.append(line)
    return out, bad


def needs_login(text: str) -> bool:
    return "authorization code" in text.lower() or "visit this url" in text.lower()


# ----------------------------------------------------------------------------- login


class Login:
    """One run of the program's login: its URL, then the pasted code. `state`: starting | url | checking | ok | failed."""

    def __init__(self):
        self.proc = None
        self.url = None
        self.state = "idle"
        self.error = None
        self.text = ""
        self.lock = threading.RLock()  # snapshot() is called while the lock is held
        self.started = 0.0

    def start(self) -> dict:
        with self.lock:
            if self.proc is not None and self.proc.poll() is None:
                self.proc.kill()
            self.url, self.error, self.text, self.state, self.started = (
                None,
                None,
                "",
                "starting",
                time.time(),
            )
            try:
                self.proc = popen(["sessions"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, bufsize=1)  # fmt: skip
            except FileNotFoundError:
                self.state, self.error = (
                    "failed",
                    "colab is not installed (pip install google-colab-cli)",
                )
                return self.snapshot()
        threading.Thread(
            target=self._read, args=(self.proc,), daemon=True, name="colab-login"
        ).start()
        return self.snapshot()

    def _read(self, proc) -> None:
        for line in proc.stdout:
            with self.lock:
                self.text += line
                m = URL.search(line)
                if m and self.state == "starting":
                    self.url, self.state = m.group(0), "url"
        code = proc.wait()
        with self.lock:
            if self.state == "ok" or proc is not self.proc:
                return  # pragma: no cover - a restart racing the old reader
            self.state = "ok" if code == 0 else "failed"
            self.error = (
                None
                if self.state == "ok"
                else (self.text.strip().splitlines() or ["login ended"])[-1][:300]
            )

    def submit(self, code: str) -> dict:
        code = (code or "").strip()
        with self.lock:
            if self.proc is None or self.proc.poll() is not None or self.state != "url":
                self.error = "no login is waiting for a code: start the login again"
                return self.snapshot()
            self.state = "checking"
            with contextlib.suppress(OSError, ValueError):
                self.proc.stdin.write(code + "\n")
                self.proc.stdin.flush()
                self.proc.stdin.close()
        return self.snapshot()

    def cancel(self) -> None:
        with self.lock:
            if self.proc is not None and self.proc.poll() is None:
                self.proc.kill()
            self.state = "idle"

    def snapshot(self) -> dict:
        with self.lock:
            if self.state in ("starting", "url") and time.time() - self.started > 600:
                self.state, self.error = "failed", "the login waited more than 10 minutes"
            return {"state": self.state, "url": self.url, "error": self.error}


# ----------------------------------------------------------------------------- the service of one workspace


class ColabService:
    """Status, login, usage history, settings and the gate of new sessions for one workspace."""

    def __init__(self, root: Path):
        self.dir = Path(root) / "lab"
        self.settings_file, self.history_file = (
            self.dir / "colab.json",
            self.dir / "colab_usage.jsonl",
        )
        self.login = Login()
        self.lock = threading.Lock()
        self._info = (0.0, None)
        self._last_record = 0.0
        self._stop = threading.Event()
        self._thread = None

    # ---- settings
    def settings(self) -> dict:
        try:
            saved = json.loads(self.settings_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            saved = {}
        return {
            k: type(v)(saved[k]) if isinstance(saved.get(k), (int, float)) else v
            for k, v in DEFAULTS.items()
        }

    def set_settings(self, values: dict) -> dict:
        cur = self.settings()
        for k in DEFAULTS:
            if values.get(k) is None:
                continue
            try:
                v = float(values[k])
            except (TypeError, ValueError):
                raise ValueError(f"{k} must be a number") from None
            if v < 0 or (k == "max_sessions" and v < 1):
                raise ValueError(
                    f"{k} must be {'at least 1' if k == 'max_sessions' else 'zero or more'}"
                )
            cur[k] = int(v) if k == "max_sessions" else v
        self.dir.mkdir(parents=True, exist_ok=True)
        self.settings_file.write_text(json.dumps(cur, indent=1), encoding="utf-8")
        return cur

    # ---- the program
    def info(self, fresh: bool = False) -> dict:
        """installed, version, logged_in (None: could not tell, e.g. no network) and the latest usage."""
        t, cached = self._info
        if cached is not None and not fresh and time.time() - t < 20:
            return cached
        exe = binary()
        out = {"installed": exe is not None, "version": None, "logged_in": False, "error": None, "usage": None,
               "platform_ok": os.name == "posix"}  # fmt: skip
        if exe is not None:
            code, text = run(["version"], 20)
            out["version"] = (text.strip().splitlines() or [""])[-1].replace(
                "Version:", ""
            ).strip() or None
            code, text = run(["usage"], 40)
            use = parse_usage(text) if code == 0 else None
            if use:
                out.update(logged_in=True, usage=use)
            elif code == 0:
                out.update(
                    logged_in=None,
                    error="unexpected output of `colab usage`",
                    raw=text.strip()[:500],
                )
            elif needs_login(text):
                out["logged_in"] = False
            else:
                out.update(
                    logged_in=None, error=text.strip()[-300:] or f"colab usage exited with {code}"
                )
        self._info = (time.time(), out)
        return out

    def sessions(self) -> dict:
        code, text = run(["sessions"], 40)
        if code != 0:
            return {"sessions": [], "unparsed": [], "error": text.strip()[-300:]}
        rows, bad = parse_sessions(text)
        return {
            "sessions": rows,
            "unparsed": bad,
            "error": None,
            "raw": text.strip()[:800] if bad else None,
        }

    def stop_session(self, name: str) -> dict:
        if not re.match(r"^[\w.-]+$", name or ""):
            raise ValueError(f"{name!r} is not a session name")
        code, text = run(["stop", "-s", name], 90)
        self._info = (0.0, None)
        return {"stopped": code == 0, "output": text.strip()[-300:]}

    def logout(self) -> dict:
        self.login.cancel()
        code, text = run(["logout"], 30)
        self._info = (0.0, None)
        return {"ok": code == 0, "output": text.strip()[-300:]}

    # ---- history and alerts
    def record(self, use: dict) -> None:
        self._last_record = time.time()
        self.dir.mkdir(parents=True, exist_ok=True)
        line = json.dumps({"t": time.time(), "balance": use["balance"], "rate": use["rate"],
                           "assignments": use.get("assignments")})  # fmt: skip
        with self.lock, open(self.history_file, "a", encoding="utf-8") as f:
            f.write(line + "\n")
        with self.lock:
            rows = self.history_file.read_text(encoding="utf-8").splitlines()
            if len(rows) > HISTORY_MAX:
                self.history_file.write_text(
                    "\n".join(rows[-HISTORY_KEEP:]) + "\n", encoding="utf-8"
                )

    def history(self, limit: int = 300) -> list[dict]:
        return read_history(self.history_file)[-limit:]

    def poll_once(self) -> dict:
        info = self.info(fresh=True)
        if info.get("usage"):
            self.record(info["usage"])
        return info

    def start_polling(self) -> None:
        """Sample the balance in the background: every minute while a session runs, every 5 minutes otherwise."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()

        def loop():
            while not self._stop.is_set():
                busy = False
                with contextlib.suppress(OSError):  # a full disk must not end the monitor
                    busy = bool((self.poll_once().get("usage") or {}).get("assignments"))
                self._stop.wait(60 if busy else 300)

        self._thread = threading.Thread(target=loop, daemon=True, name="colab-usage")
        self._thread.start()

    def close(self) -> None:
        self._stop.set()
        self.login.cancel()

    def alerts(self, usage: dict | None) -> list[dict]:
        if not usage:
            return []
        s, out = self.settings(), []
        left = usage["balance"] / usage["rate"] if usage["rate"] > 0 else None
        if usage["balance"] < s["block_units"]:
            out.append(
                {
                    "level": "block",
                    "code": "blocked",
                    "balance": usage["balance"],
                    "limit": s["block_units"],
                }
            )
        elif usage["balance"] < s["warn_units"]:
            out.append(
                {
                    "level": "warn",
                    "code": "low_units",
                    "balance": usage["balance"],
                    "limit": s["warn_units"],
                }
            )
        if left is not None and left < s["warn_hours"]:
            out.append(
                {
                    "level": "warn",
                    "code": "low_hours",
                    "hours": round(left, 2),
                    "limit": s["warn_hours"],
                }
            )
        return out

    def summary(self, fresh: bool = False) -> dict:
        """Everything the dashboard, `dlnet colab usage` and the MCP tool show about Colab."""
        cached = self._info[1]
        if self.login.state == "ok" and cached is not None and not cached["logged_in"]:
            fresh = True  # the login just finished: look again
        info = self.info(fresh)
        usage = info.get("usage")
        if usage and time.time() - self._last_record > 30:
            self.record(usage)  # every reading is part of the history
        sess = (
            self.sessions()
            if info.get("logged_in")
            else {"sessions": [], "unparsed": [], "error": None}
        )
        left = usage["balance"] / usage["rate"] if usage and usage["rate"] > 0 else None
        return {"installed": info["installed"], "platform_ok": info["platform_ok"], "version": info["version"],
                "logged_in": info["logged_in"], "error": info.get("error"), "raw": info.get("raw"),
                "balance": usage["balance"] if usage else None, "rate": usage["rate"] if usage else None,
                "assignments": usage.get("assignments") if usage else None,
                "hours_left": round(left, 2) if left is not None else None,
                "sessions": sess["sessions"], "unparsed": sess["unparsed"], "sessions_error": sess["error"],
                "settings": self.settings(), "alerts": self.alerts(usage), "history": self.history(),
                "login": self.login.snapshot(), "gpus": list(GPUS)}  # fmt: skip

    # ---- gate of a new session
    def can_start(self, sessions_running: int = 0) -> tuple[bool, str | None]:
        """(ok, reason): installed, logged in, balance above the blocking threshold, below the session limit."""
        info = self.info(fresh=True)
        if not info["installed"]:
            return (
                False,
                "colab is not installed: pip install google-colab-cli (Linux and macOS only)",
            )
        if info["logged_in"] is False:
            return (
                False,
                "not logged in to Colab: use the Login button of the Lab page, or run `colab sessions`",
            )
        s, use = self.settings(), info.get("usage")
        if use and use["balance"] < s["block_units"]:
            return False, (f"the Colab balance ({use['balance']:.2f} units) is below the blocking threshold "
                           f"({s['block_units']:g}); lower it in the Colab settings or buy units")  # fmt: skip
        active = max(sessions_running, (use or {}).get("assignments") or 0)
        if active >= s["max_sessions"]:
            return (
                False,
                f"{active} Colab session(s) already run; the limit is {s['max_sessions']} (Colab settings)",
            )
        return True, None

    def estimate(self, trials: int, hours_each: float, rate_per_hour: float | None = None) -> dict:
        """Units a batch of trials is expected to cost, against the balance. `rate_per_hour` defaults to the
        rate measured while a session of this account ran (None before the first one: then nothing is invented)."""
        info = self.info()
        use = info.get("usage") or {}
        rate = rate_per_hour if rate_per_hour is not None else measured_rate(self.history(2000))
        if rate is None:
            return {
                "units": None,
                "balance": use.get("balance"),
                "enough": None,
                "basis": "unknown",
            }
        units = rate * hours_each * trials
        bal = use.get("balance")
        return {"units": round(units, 2), "balance": bal, "enough": None if bal is None else units <= bal,
                "basis": "measured"}  # fmt: skip


def read_history(path: Path) -> list[dict]:
    rows = []
    with contextlib.suppress(OSError):
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            with contextlib.suppress(ValueError, KeyError):
                r = json.loads(line)
                r["t"], r["balance"], r["rate"]
                rows.append(r)
    return rows


def measured_rate(rows: list[dict]) -> float | None:
    """Units per hour of one running session: the median positive rate seen with exactly one assignment."""
    rates = sorted(r["rate"] for r in rows if r.get("assignments") == 1 and r["rate"] > 0)
    return rates[len(rates) // 2] if rates else None


def cost_between(history_file: Path, start: float, end: float) -> float | None:
    """Compute units used between two times: the integral of the sampled rate; None without a sample."""
    rows = [r for r in read_history(history_file) if start - 120 <= r["t"] <= end + 120]
    if not rows:
        return None
    total, prev = 0.0, None
    for r in rows:
        if prev is not None:
            lo, hi = max(prev["t"], start), min(r["t"], end)
            if hi > lo:
                total += (prev["rate"] + r["rate"]) / 2 * (hi - lo) / 3600
        prev = r
    if len(rows) == 1:
        total = rows[0]["rate"] * max(end - start, 0) / 3600
    return round(total, 3)
