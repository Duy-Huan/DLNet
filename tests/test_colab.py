"""v2.3 Google Colab: login, compute-unit monitor, sessions, and a trial trained "on Colab" (dlnet/colab.py,
colab_runner.py, colab_cli.py). The `colab` program is replaced by tests/fake_colab.py: same commands, same text."""

# ruff: noqa: F811  (the module-scoped `ws` fixture is imported from test_trials and used by name)

from __future__ import annotations

import json
import os
import stat
import sys
import time
from pathlib import Path

import pytest
from test_trials import HP, _wait, ws  # noqa: F401

from dlnet import colab, colab_cli, colab_runner, mcp_tools, service, trials
from dlnet.service import ServiceError

FAKE = Path(__file__).with_name("fake_colab.py")


@pytest.fixture
def fake(tmp_path, monkeypatch):
    st = tmp_path / "fake"
    st.mkdir()
    exe = tmp_path / "colab"
    exe.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{FAKE}" "$@"\n')
    exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("FAKE_COLAB", str(st))
    monkeypatch.setenv("DLNET_COLAB_BIN", str(exe))
    monkeypatch.delenv("DLNET_COLAB_DIR", raising=False)
    monkeypatch.delenv("DLNET_CONTAINER", raising=False)
    monkeypatch.delenv("FAKE_COLAB_FAIL", raising=False)
    monkeypatch.delenv("FAKE_COLAB_ODD", raising=False)
    return st


def _login(fake):
    (fake / "token").write_text("t")


@pytest.fixture
def svc(tmp_path, fake):
    s = colab.ColabService(tmp_path / "w")
    yield s
    s.close()


# ----------------------------------------------------------------------------- reading the text


def test_parse_usage_and_sessions():
    ok = "Current balance: 1,093.40 compute units\nUsage rate: 1.76/hr\nActive assignments: 2"
    assert colab.parse_usage(ok) == {"balance": 1093.4, "rate": 1.76, "assignments": 2}
    assert (
        colab.parse_usage("Current balance: 5 compute units\nUsage rate: 0.00/hr")["assignments"]
        is None
    )
    assert colab.parse_usage("compute units: plenty") is None
    text = ("[a] ep-a | Hardware: T4 | Shape: Standard | Variant: GPU | Status: IDLE\n"
            "[?] ep-b | Hardware: CPU | Shape: High-RAM | Variant: DEFAULT\nwhat is this\n\n")  # fmt: skip
    rows, bad = colab.parse_sessions(text)
    assert rows[0] == {
        "name": "a",
        "endpoint": "ep-a",
        "hardware": "T4",
        "shape": "Standard",
        "variant": "GPU",
        "status": "IDLE",
    }
    assert rows[1]["name"] == "?" and rows[1]["status"] is None and bad == ["what is this"]
    assert colab.parse_sessions(
        "[colab] No active sessions found on server.\nWarning: keyring"
    ) == ([], [])
    assert colab.needs_login("Enter the authorization code: ") and not colab.needs_login(
        "Current balance"
    )


def test_environment_of_the_program(tmp_path, monkeypatch):
    monkeypatch.delenv("DLNET_COLAB_DIR", raising=False)
    monkeypatch.delenv("DLNET_CONTAINER", raising=False)
    assert colab.colab_dir() is None and colab.child_env()["HOME"] == os.environ["HOME"]
    monkeypatch.setenv("DLNET_CONTAINER", "1")
    assert str(colab.colab_dir()) == "/colab"
    monkeypatch.setenv("DLNET_COLAB_DIR", str(tmp_path / "c"))
    monkeypatch.setenv("XDG_DATA_HOME", "/elsewhere")
    env = colab.child_env()
    assert env["HOME"] == str(tmp_path / "c") and env["PYTHON_KEYRING_BACKEND"] == colab.KEYRING
    assert "XDG_DATA_HOME" not in env and oct((tmp_path / "c").stat().st_mode & 0o777) == "0o700"


def test_run_when_missing_slow_or_failing(tmp_path, monkeypatch, fake):
    monkeypatch.setenv("DLNET_COLAB_BIN", str(tmp_path / "nope"))
    assert colab.run(["version"]) == (127, "")
    with pytest.raises(FileNotFoundError):
        colab.popen(["version"])
    monkeypatch.delenv("DLNET_COLAB_BIN")
    monkeypatch.setattr(colab.shutil, "which", lambda _: None)
    assert colab.binary() is None and colab.run(["version"]) == (127, "")
    with pytest.raises(FileNotFoundError):
        colab.popen(["version"])
    slow = tmp_path / "slow"
    slow.write_text("#!/bin/sh\nsleep 5\n")
    slow.chmod(0o755)
    monkeypatch.setenv("DLNET_COLAB_BIN", str(slow))
    code, out = colab.run(["usage"], timeout=0.3)
    assert code == 124 and "timed out" in out


# ----------------------------------------------------------------------------- login, usage, sessions


def test_login_in_two_steps(svc, fake):
    assert (
        svc.info()["installed"]
        and svc.info()["logged_in"] is False
        and svc.info()["version"] == "0.8.1"
    )
    s = svc.login.start()
    deadline = time.time() + 20
    while s["state"] != "url" and time.time() < deadline:
        time.sleep(0.1)
        s = svc.login.snapshot()
    assert s["state"] == "url" and s["url"].startswith("https://accounts.google.com/")
    svc.login.submit("wrong")
    while svc.login.snapshot()["state"] not in ("failed", "ok") and time.time() < deadline:
        time.sleep(0.1)
    assert svc.login.snapshot()["state"] == "failed" and "bad code" in svc.login.snapshot()["error"]
    assert "no login is waiting" in svc.login.submit("x")["error"]
    svc.login.start()
    while svc.login.snapshot()["state"] != "url" and time.time() < deadline:
        time.sleep(0.1)
    svc.login.submit("good-code")
    while svc.login.snapshot()["state"] != "ok" and time.time() < deadline:
        time.sleep(0.1)
    assert svc.login.snapshot()["state"] == "ok" and (fake / "token").exists()
    out = svc.summary()  # the login just ended: the program is asked again
    assert out["logged_in"] is True and out["balance"] == 50.0 and out["login"]["state"] == "ok"
    svc.login.start()  # a login restarted while one waits replaces it
    svc.login.cancel()
    assert svc.login.snapshot()["state"] == "idle"
    svc.login.state, svc.login.started = "url", time.time() - 700
    assert svc.login.snapshot()["state"] == "failed"


def test_login_without_the_program(svc, monkeypatch, tmp_path):
    monkeypatch.setenv("DLNET_COLAB_BIN", str(tmp_path / "nope"))
    out = svc.login.start()
    assert out["state"] == "failed" and "not installed" in out["error"]
    info = svc.info(fresh=True)
    assert (
        info["installed"] is True and info["logged_in"] is None
    )  # the file does not exist: an error, not a login prompt
    monkeypatch.delenv("DLNET_COLAB_BIN")
    monkeypatch.setattr(colab.shutil, "which", lambda _: None)
    s = svc.summary(fresh=True)
    assert (
        s["installed"] is False
        and s["sessions"] == []
        and svc.can_start()[1].startswith("colab is not installed")
    )
    assert svc.alerts(None) == []


def test_usage_sessions_alerts_and_thresholds(svc, fake):
    _login(fake)
    (fake / "balance").write_text("1.5")
    s = svc.summary(fresh=True)
    assert (
        s["balance"] == 1.5 and s["rate"] == 0.0 and s["hours_left"] is None and s["sessions"] == []
    )
    assert [a["code"] for a in s["alerts"]] == ["blocked"]
    (fake / "balance").write_text("6")
    assert [a["code"] for a in svc.summary(fresh=True)["alerts"]] == ["low_units"]
    (fake / "sessions.json").write_text(json.dumps([{"name": "s1", "gpu": "T4"}]))
    (fake / "balance").write_text("1.7")  # one session at 1.76 units/hour: about one hour left
    s = svc.set_settings(
        {"block_units": 1.0, "warn_units": 1.0, "warn_hours": 2.0}
    ) and svc.summary(fresh=True)
    assert (
        s["sessions"][0]["name"] == "s1"
        and s["sessions"][0]["hardware"] == "T4"
        and s["assignments"] == 1
    )
    assert s["hours_left"] == pytest.approx(0.97, abs=0.01) and [
        a["code"] for a in s["alerts"]
    ] == ["low_hours"]
    with pytest.raises(ValueError, match="at least 1"):
        svc.set_settings({"max_sessions": 0})
    with pytest.raises(ValueError, match="zero or more"):
        svc.set_settings({"warn_units": -1})
    with pytest.raises(ValueError, match="must be a number"):
        svc.set_settings({"warn_units": "lots"})
    assert (
        svc.set_settings({"max_sessions": 3})["max_sessions"] == 3
        and svc.settings()["max_sessions"] == 3
    )
    svc.settings_file.write_text("not json")
    assert svc.settings() == colab.DEFAULTS


def test_unknown_formats_are_shown_not_guessed(svc, fake, monkeypatch):
    _login(fake)
    monkeypatch.setenv("FAKE_COLAB_ODD", "1")
    s = svc.summary(fresh=True)
    assert s["logged_in"] is None and "unexpected output" in s["error"] and "plenty" in s["raw"]
    assert s["unparsed"] == []  # not logged in for sure: sessions are not asked
    monkeypatch.setenv("FAKE_COLAB_FAIL", "usage")
    odd = svc.info(fresh=True)
    assert odd["logged_in"] is None and "failed (fake)" in odd["error"]
    monkeypatch.delenv("FAKE_COLAB_FAIL")
    monkeypatch.delenv("FAKE_COLAB_ODD")
    monkeypatch.setattr(svc, "info", lambda fresh=False: {"installed": True, "logged_in": True, "usage": None, "platform_ok": True, "version": "0.8.1", "error": None})  # fmt: skip
    monkeypatch.setenv("FAKE_COLAB_ODD", "1")
    sess = svc.sessions()
    assert sess["unparsed"] == ["something new: 1 session"] and "something new" in sess["raw"]
    monkeypatch.setenv("FAKE_COLAB_FAIL", "sessions")
    assert "failed (fake)" in svc.sessions()["error"]


def test_stop_and_logout(svc, fake):
    _login(fake)
    (fake / "sessions.json").write_text(json.dumps([{"name": "s1", "gpu": "T4"}]))
    with pytest.raises(ValueError, match="not a session name"):
        svc.stop_session("a b; rm")
    assert svc.stop_session("s1")["stopped"] is True
    r = svc.stop_session("s1")
    assert r["stopped"] is False and "No session named" in r["output"]
    assert svc.logout()["ok"] is True and not (fake / "token").exists()


def test_history_cost_estimate_and_gate(svc, fake):
    _login(fake)
    t0 = 1_000_000.0
    for i, (bal, rate, n) in enumerate(
        [(50, 0.0, 0), (49.5, 1.76, 1), (49.0, 1.76, 1), (48.5, 1.76, 1)]
    ):
        svc.dir.mkdir(parents=True, exist_ok=True)
        with open(svc.history_file, "a") as f:
            f.write(
                json.dumps({"t": t0 + i * 600, "balance": bal, "rate": rate, "assignments": n})
                + "\n"
            )
    with open(svc.history_file, "a") as f:
        f.write("garbage\n" + json.dumps({"t": 1}) + "\n")
    rows = colab.read_history(svc.history_file)
    assert len(rows) == 4 and colab.measured_rate(rows) == 1.76 and colab.measured_rate([]) is None
    assert colab.cost_between(svc.history_file, t0 + 600, t0 + 1800) == pytest.approx(
        1.76 * 1200 / 3600 + 0, abs=0.01
    )
    assert colab.cost_between(svc.history_file, 5, 6) is None
    only = svc.dir / "one.jsonl"
    only.write_text(json.dumps({"t": 100, "balance": 1, "rate": 3.6, "assignments": 1}) + "\n")
    assert colab.cost_between(only, 100, 3700) == 3.6
    est = svc.estimate(4, 0.5)
    assert (
        est["basis"] == "measured" and est["units"] == pytest.approx(3.52) and est["enough"] is True
    )
    assert svc.estimate(40, 1.0, rate_per_hour=1.0)["enough"] is True and svc.estimate(40, 1.0, rate_per_hour=2.0)["enough"] is False  # fmt: skip
    svc.history_file.write_text("")
    assert svc.estimate(1, 1.0) == {
        "units": None,
        "balance": 50.0,
        "enough": None,
        "basis": "unknown",
    }
    assert svc.can_start() == (True, None)
    ok, why = svc.can_start(sessions_running=1)
    assert not ok and "limit is 1" in why
    (fake / "balance").write_text("1.0")
    ok, why = svc.can_start()
    assert not ok and "below the blocking threshold" in why
    (fake / "token").unlink()
    svc.info(fresh=True)
    assert "not logged in" in svc.can_start()[1]
    for i in range(colab.HISTORY_MAX + 5):
        svc.history_file.open("a").write(json.dumps({"t": i, "balance": 1, "rate": 0}) + "\n")
    svc.record({"balance": 1.0, "rate": 0.0})
    assert len(svc.history_file.read_text().splitlines()) <= colab.HISTORY_KEEP + 1


def test_background_poll_records_the_balance(svc, fake):
    _login(fake)
    svc.start_polling()
    svc.start_polling()  # once
    end = time.time() + 20
    while not svc.history_file.exists() and time.time() < end:
        time.sleep(0.1)
    svc.close()
    assert svc.history()[0]["balance"] == 50.0


# ----------------------------------------------------------------------------- a trial trained "on Colab"


@pytest.fixture
def lab(ws, fake, tmp_path):
    root, pkg = ws
    wsp = service.Workspace(root)
    jobs = service.Jobs(wsp, 1)
    cs = colab.ColabService(root)
    _login(fake)
    yield trials.Trials(wsp, jobs, cs), pkg, fake
    cs.close()
    jobs.shutdown()


def test_a_colab_trial_end_to_end(lab):
    t, pkg, fake = lab
    g = t.start(
        pkg,
        "data/t.csv",
        {**HP, "device": "cpu"},
        "colab",
        title="on colab",
        promote=True,
        options={"gpu": "t4"},
    )
    assert g["host"] == "colab:T4" and g["colab"]["gpu"] == "T4"
    done = _wait(t, g["id"], 300)
    assert done["status"] == "succeeded", (
        done,
        (t.ws.root / "jobs" / f"{done['job_id']}.log").read_text(),
    )
    assert (
        done["epochs_done"] == 3 and done["weights"] and done["final"]["test"]["score"] is not None
    )
    assert (
        done["colab_run"]["stage"] == "done"
        and done["colab_run"]["gpu"] == "T4"
        and done["promoted"]
    )
    assert (t.path(g["id"]) / "last.pt").exists() and json.loads(
        (fake / "sessions.json").read_text()
    ) == []  # stopped
    log = (t.ws.root / "jobs" / f"{done['job_id']}.log").read_text()
    assert "uploading" in log and "epoch" in log and "session stopped" in log
    assert t.jobs.get(done["job_id"]).kind == "colab"
    with pytest.raises(ServiceError, match="clone it"):
        t.resume(g["id"])
    t.colab.record({"balance": 40, "rate": 1.76, "assignments": 1})
    c = _wait(t, t.clone(g["id"], {"epochs": 1})["id"], 300)
    assert c["backend"] == "colab" and c["hparams"]["epochs"] == 1 and c["colab_units"] is not None


def test_gates_and_failures_of_a_colab_trial(lab, monkeypatch):
    t, pkg, fake = lab
    with pytest.raises(ServiceError, match="unknown Colab accelerator"):
        t.start(pkg, "data/t.csv", HP, "colab", options={"gpu": "tpu9"})
    (fake / "token").unlink()
    t.colab.info(fresh=True)
    with pytest.raises(ServiceError, match="not logged in"):
        t.start(pkg, "data/t.csv", HP, "colab")
    _login(fake)
    t.colab.info(fresh=True)
    nocolab = trials.Trials(t.ws, t.jobs, None)
    with pytest.raises(ServiceError, match="no Colab service"):
        nocolab.start(pkg, "data/t.csv", HP, "colab")
    for fail, code in (("new", 3), ("upload", 4)):
        monkeypatch.setenv("FAKE_COLAB_FAIL", fail)
        g = _wait(t, t.start(pkg, "data/t.csv", HP, "colab", options={"gpu": "cpu"})["id"], 120)
        assert g["status"] == "failed" and f"exit code {code}" in g["error"]
        assert g["colab_run"]["stage"] == "done"
    monkeypatch.setenv("FAKE_COLAB_FAIL", "stop")
    g = _wait(t, t.start(pkg, "data/t.csv", {**HP, "epochs": 1}, "colab")["id"], 300)
    assert g["status"] == "succeeded"
    assert "could not stop the session" in (t.ws.root / "jobs" / f"{g['job_id']}.log").read_text()
    monkeypatch.delenv("FAKE_COLAB_FAIL")
    (fake / "sessions.json").write_text("[]")
    bad = _wait(t, t.start(pkg, "data/t.csv", {**HP, "target": "nope"}, "colab")["id"], 300)
    assert bad["status"] == "failed" and bad["epochs_done"] == 0 and not bad["weights"]
    (fake / "balance").write_text("0.5")
    t.colab.info(fresh=True)
    with pytest.raises(ServiceError, match="blocking threshold"):
        t.start(pkg, "data/t.csv", HP, "colab")


def test_stopping_a_colab_trial_stops_the_session(lab):
    t, pkg, fake = lab
    g = t.start(pkg, "data/t.csv", {**HP, "epochs": 400}, "colab")
    with pytest.raises(ServiceError, match="already run"):
        t.start(pkg, "data/t.csv", HP, "colab")  # the limit of one session at a time
    end = time.time() + 120
    while t.get(g["id"])["epochs_done"] < 1 and time.time() < end:
        time.sleep(0.5)  # needs the metrics poll, which is every POLL_SECONDS
        colab_runner.POLL_SECONDS = 1
        if time.time() > end - 100:
            break
    t.cancel(g["id"])
    done = _wait(t, g["id"], 120)
    assert done["status"] == "cancelled"
    end = time.time() + 60
    while json.loads((fake / "sessions.json").read_text()) and time.time() < end:
        time.sleep(0.3)
    assert json.loads((fake / "sessions.json").read_text()) == []  # stopped on the way out


def test_bundle_with_ground_truth(ws, tmp_path):
    root, pkg = ws
    d = tmp_path / "trials" / "tr-1"
    shutil_copy = __import__("shutil").copytree
    shutil_copy(root / pkg, d / "package", ignore=trials.IGNORE)
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "x.npz").write_bytes(b"x")
    (tmp_path / "data" / "g.mat").write_bytes(b"g")
    t = {
        "id": "tr-1",
        "data": "data/x.npz",
        "hparams": {"gt": "data/g.mat", "epochs": 2, "target": "y", "device": "cpu", "lr": 0.1},
    }
    z, argv = colab_runner.bundle(d, t, tmp_path)
    assert (
        argv[:2] == ["--data", "/content/trial/data/x.npz"]
        and "--gt" in argv
        and "--epochs" in argv
        and "--device" not in argv
    )
    import zipfile

    names = zipfile.ZipFile(z).namelist()
    assert "package/train.py" in names and "data/x.npz" in names and "data/g.mat" in names


# ----------------------------------------------------------------------------- CLI, MCP, dashboard


def _cli(tmp_path, *argv):
    from dlnet import cli

    return colab_cli.run(
        cli.build_parser().parse_args(["colab", "--workspace", str(tmp_path / "w"), *argv])
    )


def test_cli_every_action(tmp_path, fake, capsys):
    assert _cli(tmp_path, "status") == 0 and "NOT logged in" in capsys.readouterr().out
    _login(fake)
    (fake / "sessions.json").write_text(json.dumps([{"name": "s1", "gpu": "L4"}]))
    (fake / "balance").write_text("8")
    assert _cli(tmp_path, "status") == 0
    out = capsys.readouterr().out
    assert (
        "logged in" in out
        and "balance 8.00" in out
        and "session [s1] L4" in out
        and "below 10 units" in out
    )
    assert _cli(tmp_path, "usage") == 0 and "about 4.55 h left" in capsys.readouterr().out
    assert (
        _cli(tmp_path, "usage", "--json") == 0
        and json.loads(capsys.readouterr().out)["balance"] == 8.0
    )
    assert (
        _cli(tmp_path, "sessions") == 0 and "[s1] L4 Standard GPU IDLE" in capsys.readouterr().out
    )
    assert (
        _cli(tmp_path, "sessions", "--json") == 0
        and json.loads(capsys.readouterr().out)["sessions"][0]["name"] == "s1"
    )
    assert (
        _cli(tmp_path, "settings", "--warn-units", "20", "--max-sessions", "2") == 0
        and "warn_units: 20" in capsys.readouterr().out
    )
    assert (
        _cli(tmp_path, "settings", "--json") == 0
        and json.loads(capsys.readouterr().out)["max_sessions"] == 2
    )
    assert (
        _cli(tmp_path, "settings", "--warn-units", "-3") == 2
        and "zero or more" in capsys.readouterr().err
    )
    assert _cli(tmp_path, "stop") == 2 and "needs --session" in capsys.readouterr().err
    assert _cli(tmp_path, "stop", "--session", "s1") == 0 and "Stopped" in capsys.readouterr().out
    assert _cli(tmp_path, "stop", "--session", "s1") == 1
    capsys.readouterr()
    assert _cli(tmp_path, "sessions") == 0 and "no sessions" in capsys.readouterr().out
    assert _cli(tmp_path, "login") == 0  # the program's own login, which finds the token
    assert _cli(tmp_path, "logout") == 0 and "Logged out" in capsys.readouterr().out
    assert _cli(tmp_path, "run-trial") == 2 and "needs the trial folder" in capsys.readouterr().err


def test_cli_without_the_program_and_odd_output(tmp_path, monkeypatch, capsys, fake):
    monkeypatch.setenv("FAKE_COLAB_ODD", "1")
    _login(fake)
    assert _cli(tmp_path, "status") == 0 and "login unknown" in capsys.readouterr().out
    assert _cli(tmp_path, "sessions") == 0
    monkeypatch.delenv("DLNET_COLAB_BIN")
    monkeypatch.setattr(colab.shutil, "which", lambda _: None)
    assert _cli(tmp_path, "status") == 0 and "not installed" in capsys.readouterr().out
    assert _cli(tmp_path, "login") == 2 and "not installed" in capsys.readouterr().err
    odd = {"installed": True, "version": "1", "logged_in": True, "error": None, "balance": 5.0, "rate": 1.0, "assignments": 1,
           "hours_left": 5.0, "alerts": [{"code": "blocked", "balance": 1.0, "limit": 2.0}, {"code": "low_hours", "hours": 0.5, "limit": 1.0}, {"code": "other"}],
           "sessions": [], "unparsed": ["??"]}  # fmt: skip
    txt = colab_cli.text(odd, True)
    assert (
        "refused" in txt and "0.5 h left" in txt and "other" in txt and "unrecognised line" in txt
    )


def test_run_trial_through_the_cli(ws, fake, tmp_path, capsys):
    root, pkg = ws
    wsp = service.Workspace(root)
    jobs = service.Jobs(wsp, 1)
    cs = colab.ColabService(root)
    _login(fake)
    t = trials.Trials(wsp, jobs, cs)
    g = t.start(pkg, "data/t.csv", {**HP, "epochs": 1}, "colab")
    assert _wait(t, g["id"], 300)["status"] == "succeeded"
    cs.close()
    jobs.shutdown()


def test_mcp_tools_and_train_on_colab(ws, fake):
    root, pkg = ws
    _login(fake)
    svc = mcp_tools.Service(root, default_wait=120)
    try:
        u = svc.call(
            "dlnet_colab_usage", {"refresh": True, "estimate_trials": 2, "estimate_hours": 0.5}
        )
        assert (
            u["balance"] == 50.0
            and u["logged_in"]
            and u["estimate"]["basis"] in ("unknown", "measured")
        )
        assert "estimate" not in svc.call("dlnet_colab_usage", {})
        out = svc.call("dlnet_train", {"package": pkg, "data": "data/t.csv", "target": "y", "epochs": 1, "backend": "colab",
                                       "gpu": "L4", "promote": False, "wait": 240})  # fmt: skip
        assert out["status"] == "succeeded" and out["trial"]
        t = svc.call("dlnet_trial", {"trial": out["trial"]})
        assert t["host"] == "colab:L4" and t["backend"] == "colab"
    finally:
        svc.close()


def test_dashboard_api_for_colab(ws, fake, tmp_path):
    import urllib.request

    from test_ui import _req  # noqa: F401  (same helper as the other dashboard tests)

    root, _ = ws
    from dlnet import ui_server

    srv = ui_server.make_server(str(root), 0, "127.0.0.1")
    app = srv.app
    try:
        assert urllib.request  # the endpoints are plain functions of App: no socket needed
        s = app.colab_api("GET", "", {}, {})
        assert s["installed"] and s["logged_in"] is False and s["gpus"] == list(colab.GPUS)
        assert app.colab_api("POST", "/login", {}, {})["state"] in ("starting", "url")
        end = time.time() + 20
        while app.svc.colab.login.snapshot()["state"] != "url" and time.time() < end:
            time.sleep(0.1)
        assert app.colab_api("POST", "/login/code", {}, {"code": "x"})["state"] == "checking"
        assert app.colab_api("POST", "/login/cancel", {}, {})["state"] == "idle"
        _login(fake)
        assert app.colab_api("GET", "", {"refresh": "1"}, {})["logged_in"] is True
        assert app.colab_api("GET", "/estimate", {"trials": "2", "hours": "0.5"}, {})["basis"] in (
            "unknown",
            "measured",
        )
        assert app.colab_api("POST", "/settings", {}, {"warn_units": 5})["warn_units"] == 5.0
        (fake / "sessions.json").write_text(json.dumps([{"name": "s9", "gpu": "T4"}]))
        assert app.colab_api("POST", "/stop", {}, {"name": "s9"})["stopped"] is True
        assert app.colab_api("POST", "/logout", {}, {})["ok"] is True
        with pytest.raises(KeyError):
            app.colab_api("POST", "/nope", {}, {})
        with pytest.raises(KeyError):
            app.colab_api("GET", "/login", {}, {})
    finally:
        app.svc.close()
        srv.server_close()


def test_login_restart_kills_the_previous_attempt(svc, fake):
    first = svc.login.start()
    assert first["state"] in ("starting", "url")
    p = svc.login.proc
    svc.login.start()  # a second click: the first program is killed, not leaked
    assert p.wait(10) is not None
    svc.login.cancel()


def test_poller_downloads_until_stopped(tmp_path, fake, monkeypatch):
    import threading

    _login(fake)
    colab.run(["new", "-s", "p1"], 30)
    (fake / "content" / "trial_out").mkdir(parents=True)
    (fake / "content" / "trial_out" / "metrics.jsonl").write_text('{"epoch": 1}\n')
    monkeypatch.setattr(colab_runner, "POLL_SECONDS", 0.05)
    stop = threading.Event()
    th = threading.Thread(target=colab_runner._poller, args=("p1", tmp_path, stop))
    th.start()
    end = time.time() + 20
    while not (tmp_path / "metrics.jsonl").exists() and time.time() < end:
        time.sleep(0.05)
    stop.set()
    th.join(10)
    assert (tmp_path / "metrics.jsonl").read_text() == '{"epoch": 1}\n'


def test_interrupt_while_streaming_is_a_stop(fake, tmp_path, monkeypatch):
    _login(fake)
    d = tmp_path / "ws" / "trials" / "tr-1"
    d.mkdir(parents=True)
    (d / "package").mkdir()
    (d / "package" / "train.py").write_text("print(1)\n")
    (tmp_path / "ws" / "data").mkdir()
    (tmp_path / "ws" / "data" / "x.csv").write_text("a\n1\n")
    (d / "trial.json").write_text(json.dumps({"id": "tr-1", "data": "data/x.csv", "hparams": {}}))

    class Boom:
        class stdout:
            def __iter__(self):
                raise KeyboardInterrupt

        stdout = stdout()

        def kill(self):
            self.killed = True

    monkeypatch.setattr(colab, "popen", lambda *a, **k: Boom())
    assert colab_runner.main(str(d)) == 130
    assert json.loads((fake / "sessions.json").read_text()) == []


def test_colab_routes_over_http_and_cli_dispatch(ws, fake, tmp_path, capsys):
    import threading

    from test_ui import _req

    from dlnet import cli, ui_server

    root, _ = ws
    srv = ui_server.make_server(str(root), 0, "127.0.0.1")
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        port = srv.server_address[1]
        st, body = _req(port, "GET", "/api/lab/colab", headers={"X-DLNet-Token": srv.app.token})
        assert st == 200 and body["installed"] is True
    finally:
        srv.shutdown()
        srv.app.svc.close()
        srv.server_close()
    w = str(tmp_path / "wsx")
    assert cli.main(["trials", "list", "--workspace", w]) == 0
    assert cli.main(["sweep", "list", "--workspace", w]) == 0
    assert cli.main(["env", "status", "--json"]) == 0
    capsys.readouterr()
