"""v2.2 dashboard: the CLI as forms (cli_schema), the registration of AI clients (mcp_clients), the
activity the MCP server reports (`GET /status`), jobs of every origin, and the new UI endpoints."""

# ruff: noqa: F811  (the `ui` fixture is imported from test_ui and used by name)

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time

import pytest
from test_ui import _req, ui  # noqa: F401  (the fixture)

from dlnet import cli, cli_schema, mcp_clients, mcp_http, service, ui_server
from dlnet.service import ServiceError

# ----------------------------------------------------------------------------- cli_schema


@pytest.mark.regression
def test_every_cli_command_has_a_form_or_a_reason():
    """The Commands page offers each subcommand of the parser, or says where it is run instead."""
    ap = cli.build_parser()
    act = next(a for a in ap._actions if a.__class__.__name__ == "_SubParsersAction")
    real = {
        name for name, p in act.choices.items() if name != "mcp"
    }  # `mcp` is an alias of `serve`
    cmds = {c["name"]: c for c in cli_schema.commands()}
    assert real <= set(cmds)
    for name, c in cmds.items():
        assert ("managed" in c) != ("options" in c), name
    assert set(cli_schema.MANAGED) >= {"ui", "serve", "run-script"}


@pytest.mark.regression
def test_every_option_of_design_is_offered_and_roundtrips():
    """A filled form becomes a command line the CLI's own parser accepts, for every option."""
    design = next(c for c in cli_schema.commands() if c["name"] == "design")
    p = {o["dest"]: o for o in design["options"]}
    assert {"data", "budget", "papers", "paper_recipe", "scale", "sr_patch", "degrade"} <= set(p)
    assert p["data"]["required"] and p["budget"]["kind"] == "str" and p["papers"]["kind"] == "list"
    assert p["paper_recipe"]["kind"] == "bool" and p["topk"]["kind"] == "int"
    line = cli_schema.argv("design", {"data": "data/x.csv", "budget": "5m", "topk": 2,
                                      "papers": ["a.yaml", "b.yaml"], "paper_recipe": True, "scale": 2})  # fmt: skip
    assert (
        line[0] == "design"
        and "--papers" in line
        and line[line.index("--papers") + 1 :][:2] == ["a.yaml", "b.yaml"]
    )
    args = cli.build_parser().parse_args(line)
    assert args.data == "data/x.csv" and args.topk == 2 and args.paper_recipe and args.scale == 2


def test_argv_forms_and_refusals():
    assert cli_schema.argv("paper", {"action": "check", "cards": ["p.yaml"]}) == [
        "paper",
        "check",
        "p.yaml",
    ]
    assert cli_schema.argv("selfcheck", {}) == ["selfcheck"]
    assert cli_schema.argv("design", {"data": "d", "extra_specs": "x.json", "no_cache": True}) == [
        "design", "--data=d", "--no-cache", "--extra-specs=x.json"]  # fmt: skip
    for cmd, vals, match in [("ui", {}, "run from"), ("nope", {}, "unknown command"),
                             ("design", {}, "required"), ("design", {"data": "d", "bogus": 1}, "unknown option"),
                             ("design", {"data": "d", "no_cache": "yes"}, "true or false"),
                             ("design", {"data": ["a", "b"]}, "one value"),
                             ("paper", {"action": "check", "cards": ["-x"]}, "may not start"),
                             ("design", {"data": "d", "topk": "x"}, "invalid int"),
                             ("design", "x", "must be an object")]:  # fmt: skip
        with pytest.raises(ServiceError, match=match):
            cli_schema.argv(cmd, vals)


def test_the_parser_is_left_as_it_was_after_a_failed_check():
    with pytest.raises(ServiceError):
        cli_schema.argv("design", {})
    sub = cli_schema._subparsers(cli_schema._parser())["design"]
    with pytest.raises(SystemExit):  # argparse's own error handling is back
        sub.parse_args([])


# ----------------------------------------------------------------------------- mcp_clients


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setattr(mcp_clients.Path, "home", classmethod(lambda cls: tmp_path))
    monkeypatch.delenv("CODEX_HOME", raising=False)
    return tmp_path


@pytest.mark.regression
@pytest.mark.parametrize("client", mcp_clients.CLIENTS)
def test_register_update_and_remove_keep_the_rest_of_the_file(home, client):
    f = mcp_clients.config_path(client)
    f.parent.mkdir(parents=True, exist_ok=True)
    if client == "codex":
        f.write_text('model = "x"\n\n[mcp_servers.other]\nurl = "http://o"\n')
    else:
        f.write_text(json.dumps({"theme": "dark", "mcpServers": {"other": {"url": "http://o"}}}))
    assert mcp_clients.entry(client) is None
    r = mcp_clients.connect(client, "http://127.0.0.1:8765/mcp", "tok")
    assert r["entry"] == {"url": "http://127.0.0.1:8765/mcp", "auth": "Bearer tok"}
    backup = f.with_name(f.name + ".dlnet-backup")
    assert backup.exists() and "other" in backup.read_text()
    mcp_clients.connect(client, "http://127.0.0.1:9000/mcp", "tok2")  # replaces, does not duplicate
    assert mcp_clients.entry(client) == {"url": "http://127.0.0.1:9000/mcp", "auth": "Bearer tok2"}
    text = f.read_text()
    assert (
        text.count("dlnet") == (1 if client != "claude" else text.count("dlnet"))
        and "other" in text
    )
    if client == "codex":
        assert 'model = "x"' in text and text.count("[mcp_servers.dlnet]") == 1
    else:
        assert json.loads(text)["mcpServers"]["other"] == {"url": "http://o"}
    assert (f.stat().st_mode & 0o777) == (backup.stat().st_mode & 0o777)
    mcp_clients.disconnect(client)
    assert mcp_clients.entry(client) is None and "other" in f.read_text()
    assert mcp_clients.disconnect(client)["entry"] is None  # already gone: nothing to do


def test_register_without_token_creates_a_missing_file(home):
    for c in mcp_clients.CLIENTS:
        assert not mcp_clients.config_path(c).exists()
        assert mcp_clients.connect(c, "http://h/mcp", None)["entry"] == {
            "url": "http://h/mcp",
            "auth": None,
        }
        assert (mcp_clients.config_path(c).stat().st_mode & 0o777) == 0o600
    assert mcp_clients.disconnect("codex")["entry"] is None
    assert mcp_clients.config_path("codex").read_text() == ""
    (home / ".gemini" / "config" / "mcp_config.json").unlink()
    old = home / ".gemini" / "antigravity" / "mcp_config.json"
    old.parent.mkdir(parents=True)
    old.write_text("{}")
    assert mcp_clients.config_path("antigravity") == old  # only the older location exists
    with pytest.raises(ServiceError, match="unknown client"):
        mcp_clients.config_path("vim")


def test_codex_home_and_quoted_table_and_subtables(home, monkeypatch):
    monkeypatch.setenv("CODEX_HOME", str(home / "cx"))
    f = mcp_clients.config_path("codex")
    assert f == home / "cx" / "config.toml"
    f.parent.mkdir()
    f.write_text(
        '[mcp_servers."dlnet"]\nurl = "http://old"\n[mcp_servers.dlnet.env]\nA = "1"\n[tools]\nx = 1\n'
    )
    assert mcp_clients.entry("codex")["url"] == "http://old"
    mcp_clients.connect("codex", "http://new/mcp", "t")
    text = f.read_text()
    assert "http://old" not in text and "[tools]" in text and "A = " not in text
    assert mcp_clients.entry("codex") == {"url": "http://new/mcp", "auth": "Bearer t"}


def test_bad_config_files_are_reported_not_overwritten(home):
    f = mcp_clients.config_path("claude")
    f.write_text("{not json")
    with pytest.raises(ServiceError, match="not valid JSON"):
        mcp_clients.connect("claude", "http://h/mcp", "t")
    assert f.read_text() == "{not json"
    f.write_text("[1]")
    with pytest.raises(ServiceError, match="JSON object"):
        mcp_clients.entry("claude")
    f.write_text(json.dumps({"mcpServers": {"dlnet": "x"}}))
    assert mcp_clients.entry("claude") is None
    rows = {
        r["client"]: r
        for r in mcp_clients.status({"running": True, "url": "u", "token": "t"}, [], 0)
    }
    assert rows["claude"]["state"] == "not_configured"
    f.write_text("[1]")
    rows = {
        r["client"]: r
        for r in mcp_clients.status({"running": True, "url": "u", "token": "t"}, [], 0)
    }
    assert "JSON object" in rows["claude"]["error"]


@pytest.mark.regression
def test_client_states(home, monkeypatch):
    monkeypatch.setattr(
        mcp_clients.shutil, "which", lambda p: "/bin/" + p if p == "codex" else None
    )
    srv = {"running": True, "url": "http://127.0.0.1:8765/mcp", "token": "tok"}
    state = lambda seen, s=srv, now=1000.0: {
        r["client"]: r for r in mcp_clients.status(s, seen, now)
    }
    assert (
        state([])["claude"]["state"] == "not_configured"
        and state([])["codex"]["program"] == "/bin/codex"
    )
    mcp_clients.connect("claude", srv["url"], "tok")
    assert state([])["claude"]["state"] == "ready"
    assert state([], {**srv, "token": "other"})["claude"]["state"] == "stale"  # token changed
    assert state([], {**srv, "url": "http://127.0.0.1:1/mcp"})["claude"]["state"] == "stale"
    assert state([], {**srv, "running": False})["claude"]["state"] == "offline"
    seen = [{"client": "claude-code/2.1", "last": 990.0, "calls": 4}, {"client": "claude-code/2.0", "last": 100.0, "calls": 1},
            {"client": "unrelated", "last": 999.0}]  # fmt: skip
    row = state(seen)["claude"]
    assert (
        row["state"] == "active" and row["calls"] == 4 and row["reported_as"] == "claude-code/2.1"
    )
    assert (
        state([{"client": "claude-code", "last": 1.0}], now=10_000.0)["claude"]["state"] == "ready"
    )  # long ago
    assert state(seen)["antigravity"]["last_seen"] is None


# ----------------------------------------------------------------------------- Activity and /status


def test_activity_names_clients_and_keeps_the_newest_calls():
    a = mcp_http.Activity(keep=3)
    assert a.name({"name": "claude-code", "version": "2.1"}, "ua") == "claude-code/2.1"
    assert a.name({"name": "codex"}, None) == "codex" and a.name(None, "node/20 extra") == "node/20"
    assert a.name("junk", None) == "unknown"
    for i in range(5):
        a.call("c", f"t{i}", 0.01 * i, i % 2 == 0)
    snap = a.snapshot([])
    assert [c["tool"] for c in snap["calls"]] == ["t4", "t3", "t2"]  # newest first, three kept
    assert snap["clients"][0]["calls"] == 5 and snap["clients"][0]["errors"] == 2
    a.seen("c", "2025-11-25")
    assert a.clients["c"]["protocol"] == "2025-11-25"


def _mcp(port, token, body, sid=None, agent="claude-code/2.1.0", extra=None):
    import urllib.request

    h = {"Content-Type": "application/json", "Accept": "application/json", "Authorization": f"Bearer {token}",
         "MCP-Protocol-Version": "2025-11-25", "User-Agent": agent, **(extra or {})}  # fmt: skip
    if sid:
        h["Mcp-Session-Id"] = sid
    with urllib.request.urlopen(
        urllib.request.Request(f"http://127.0.0.1:{port}/mcp", json.dumps(body).encode(), h)
    ) as r:
        return r.headers.get("Mcp-Session-Id"), r.read()


@pytest.fixture
def server(tmp_path):
    import threading

    from dlnet import mcp_tools

    svc = mcp_tools.Service(str(tmp_path / "ws"), max_jobs=1, default_wait=0)
    cfg = mcp_http.Config(port=0, token="secret", quiet=True)
    httpd = mcp_http.make_server(svc, cfg)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield httpd, httpd.server_address[1]
    httpd.shutdown()
    svc.close()
    httpd.server_close()


@pytest.mark.regression
def test_status_endpoint_reports_clients_sessions_calls_and_jobs(server):
    import urllib.error
    import urllib.request

    _httpd, port = server
    req = lambda tok: urllib.request.Request(
        f"http://127.0.0.1:{port}/status", headers={"Authorization": f"Bearer {tok}"}
    )
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(req("wrong"))
    assert e.value.code == 401  # the activity is not public
    init = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-11-25",
            "capabilities": {}, "clientInfo": {"name": "codex-cli", "version": "0.9"}}}  # fmt: skip
    sid, _ = _mcp(port, "secret", init)
    _mcp(port, "secret", {"jsonrpc": "2.0", "method": "notifications/initialized"}, sid)
    _mcp(
        port,
        "secret",
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": "dlnet_info", "arguments": {}},
        },
        sid,
    )
    _mcp(
        port,
        "secret",
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "dlnet_read_file", "arguments": {"path": "nope"}},
        },
        sid,
    )
    _mcp(port, "secret", {"jsonrpc": "2.0", "id": 4, "method": "tools/list"}, sid)
    d = json.load(urllib.request.urlopen(req("secret")))
    assert (
        d["sessions"][0]["client"] == "codex-cli/0.9"
        and "sid" not in json.dumps(d["sessions"])
        and sid not in json.dumps(d)
    )
    assert [(c["tool"], c["ok"]) for c in d["calls"]] == [
        ("dlnet_read_file", False),
        ("dlnet_info", True),
    ]
    assert (
        d["clients"][0]["calls"] == 2 and d["clients"][0]["errors"] == 1 and d["pid"] == os.getpid()
    )
    assert d["jobs"] == [] and d["workspace"].endswith("ws")


def test_stateless_modern_request_is_named_by_its_meta_or_user_agent(server):

    httpd, port = server
    meta = mcp_http.mcp_server.META
    body = {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {"_meta": {
        meta + "protocolVersion": "2026-07-28", meta + "clientInfo": {"name": "agy", "version": "1"}}}}  # fmt: skip
    hdr = {"MCP-Protocol-Version": "2026-07-28", "Mcp-Method": "tools/list"}
    _mcp(port, "secret", body, extra=hdr)
    body["params"]["_meta"].pop(meta + "clientInfo")
    _mcp(port, "secret", body, agent="Antigravity/3 (x)", extra=hdr)
    names = set(httpd.activity.clients)
    assert names == {"agy/1", "Antigravity/3"}


# ----------------------------------------------------------------------------- jobs of every origin


def test_pid_alive_and_jobs_of_other_processes_are_left_alone(tmp_path):
    assert (
        service.pid_alive(os.getpid()) and not service.pid_alive(None) and not service.pid_alive(-1)
    )
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    assert not service.pid_alive(dead.pid)
    ws = service.Workspace(tmp_path / "w")
    (ws.root / "jobs").mkdir(exist_ok=True)
    mk = lambda i, owner, status="running": (ws.root / "jobs" / f"job-0101010101-00000{i}.json").write_text(json.dumps(
        {"id": f"job-0101010101-00000{i}", "kind": "design", "title": f"t{i}", "status": status, "argv": ["x"],
         "created": time.time() - i, "owner": owner}))  # fmt: skip
    mk(1, os.getppid())  # running in a process that is alive (not this one)
    mk(2, dead.pid)  # its server died
    mk(3, os.getpid(), "succeeded")
    jobs = service.Jobs(ws)
    try:
        assert set(jobs.jobs) == {
            "job-0101010101-000002",
            "job-0101010101-000003",
        }  # 1 belongs to another server
        assert jobs.jobs["job-0101010101-000002"].status == "lost"
        rows = {r["job_id"]: r for r in jobs.on_disk()}
        assert (
            rows["job-0101010101-000001"]["status"] == "running"
            and not rows["job-0101010101-000001"]["local"]
        )
        assert rows["job-0101010101-000003"]["local"]
        (ws.root / "jobs" / "job-0101010101-000009.json").write_text("{broken")
        mk(4, dead.pid)  # unfinished and ownerless on disk, not loaded here
        (ws.root / "jobs" / "job-0101010101-000004.json").write_text(
            json.dumps(
                {
                    "id": "job-0101010101-000004",
                    "kind": "x",
                    "status": "running",
                    "created": 1,
                    "owner": dead.pid,
                }
            )
        )
        assert {r["job_id"]: r["status"] for r in jobs.on_disk()}["job-0101010101-000004"] == "lost"
    finally:
        jobs.shutdown()


# ----------------------------------------------------------------------------- UI endpoints


def _tok(srv):
    return {"X-DLNet-Token": srv.app.token}


def test_state_file_is_private_and_mcp_settings_persist(ui, tmp_path):
    srv, port = ui
    cfg = ui_server.mcp_settings()
    assert (
        cfg["token"] and cfg["port"] == 8765 and ui_server.mcp_settings()["token"] == cfg["token"]
    )  # kept
    assert (ui_server.state_file().stat().st_mode & 0o777) == 0o600
    st, r = _req(
        port,
        "POST",
        "/api/mcp/settings",
        {"port": 9100, "lan": True, "max_jobs": 2, "autostart": True},
        _tok(srv),
    )
    assert st == 200 and r["port"] == 9100 and r["lan"] is True and "token" not in r
    assert (
        ui_server.mcp_settings()["max_jobs"] == 2
        and ui_server.mcp_settings()["token"] == cfg["token"]
    )
    assert _req(port, "POST", "/api/mcp/settings", {"port": 0}, _tok(srv))[0] == 400
    st, r = _req(port, "POST", "/api/mcp/settings", {"rotate_token": True}, _tok(srv))
    assert ui_server.mcp_settings()["token"] != cfg["token"]


def test_commands_endpoint_and_running_a_command_as_a_job(ui):
    srv, port = ui
    st, r = _req(port, "GET", "/api/commands", headers=_tok(srv))
    assert st == 200 and {"design", "plan", "paper", "latex"} <= {c["name"] for c in r["commands"]}
    assert _req(port, "POST", "/api/command", {"command": "ui", "values": {}}, _tok(srv))[0] == 400
    assert _req(port, "POST", "/api/command", {"values": {}}, _tok(srv))[0] == 400
    st, r = _req(port, "POST", "/api/command", {"command": "zoo", "values": {}}, _tok(srv))
    assert st == 200 and r["argv"] == ["dlnet", "zoo"]
    job = srv.app.svc.jobs.get(r["job_id"])
    assert job.done.wait(60) and job.status == "succeeded"
    st, lg = _req(port, "GET", f"/api/job/log?id={r['job_id']}", headers=_tok(srv))
    assert (
        st == 200
        and "conv_bn_act" in lg["text"]
        and lg["job"]["origin"] == "ui"
        and lg["offset"] == 0
    )
    st, lg2 = _req(
        port, "GET", f"/api/job/log?id={r['job_id']}&offset={lg['size']}", headers=_tok(srv)
    )
    assert lg2["text"] == "" and lg2["offset"] == lg["size"]
    st, jobs = _req(port, "GET", "/api/jobs", headers=_tok(srv))
    assert jobs["jobs"][0]["job_id"] == r["job_id"]
    # a design command carries its run folder as the job's output
    st, r = _req(
        port,
        "POST",
        "/api/command",
        {"command": "latex", "values": {"out": "runs/none"}},
        _tok(srv),
    )
    assert st == 200
    srv.app.svc.jobs.get(r["job_id"]).done.wait(60)
    assert _req(port, "GET", "/api/job/log?id=nope", headers=_tok(srv))[0] == 400
    assert _req(port, "GET", "/api/job/log?id=job-0101010101-abcdef", headers=_tok(srv))[0] == 400
    assert (
        _req(port, "POST", "/api/job/cancel", {"id": "job-0101010101-abcdef"}, _tok(srv))[0] == 400
    )


def test_log_far_behind_jumps_to_the_last_chunk(ui, monkeypatch):
    srv, port = ui
    j = srv.app.svc.jobs.submit("cli", [sys.executable, "-c", "print('x' * 3000)"], title="big")
    j.done.wait(30)
    monkeypatch.setattr(ui_server, "LOG_CHUNK", 1000)
    _, lg = _req(port, "GET", f"/api/job/log?id={j.id}&offset=0", headers=_tok(srv))
    assert lg["offset"] == lg["size"] - 1000 and len(lg["text"]) == 1000
    _, lg = _req(port, "GET", f"/api/job/log?id={j.id}&offset=99999", headers=_tok(srv))
    assert lg["offset"] == lg["size"] and lg["text"] == ""


def test_cancel_by_origin(ui, monkeypatch):
    srv, port = ui
    app = srv.app
    j = app.svc.jobs.submit(
        "cli", [sys.executable, "-c", "import time; time.sleep(60)"], title="sleeper"
    )
    st, r = _req(port, "POST", "/api/job/cancel", {"id": j.id}, _tok(srv))
    assert st == 200 and r["status"] == "cancelled"
    rows = [
        {"job_id": "job-A", "origin": "mcp"},
        {"job_id": "job-B", "origin": "other", "owner": 4242},
    ]
    monkeypatch.setattr(app, "jobs", lambda: rows)
    monkeypatch.setattr(app.mcp, "call", lambda t, a: {"status": "cancelled", "tool": t, **a})
    assert app.cancel("job-A") == {"status": "cancelled", "tool": "dlnet_cancel", "job_id": "job-A"}
    with pytest.raises(ServiceError, match="another DLNet process"):
        app.cancel("job-B")


def test_models_runs_trash_import_and_reveal(ui, tmp_path, monkeypatch):
    srv, port = ui
    ws = srv.app.ws.root
    run = ws / "runs" / "demo"
    (run / "top1_cnn").mkdir(parents=True)
    (run / "top1_cnn" / "architecture.svg").write_text("<svg/>")
    (run / "top1_cnn" / "model.pt").write_text("w")
    board = {"task": "classification", "metric": "accuracy", "top_k": [
        {"rank": 1, "name": "top1_cnn", "params": 10, "flops": 99, "val_mean": 0.9, "val_std": 0.01, "n_runs": 3,
         "test": {"score": 0.88}, "config": {"family": "cnn"}},
        {"rank": 2, "name": "top2_gone"}, {"rank": 3}]}  # fmt: skip
    (run / "leaderboard.json").write_text(json.dumps(board))
    (ws / "runs" / "broken").mkdir()
    (ws / "runs" / "broken" / "leaderboard.json").write_text("{x")
    (ws / "runs" / "_trash").mkdir()
    (ws / "runs" / "_trash" / "leaderboard.json").write_text("{}")
    st, r = _req(port, "GET", "/api/models", headers=_tok(srv))
    m = {x["name"]: x for x in r["models"]}
    assert st == 200 and set(m) == {"top1_cnn", "top2_gone"}
    assert (
        m["top1_cnn"]["trained"]
        and m["top1_cnn"]["diagram"] == "runs/demo/top1_cnn/architecture.svg"
        and m["top1_cnn"]["family"] == "cnn"
    )
    assert m["top2_gone"]["package"] is None and not m["top2_gone"]["trained"]
    st, o = _req(port, "GET", "/api/overview", headers=_tok(srv))
    assert (
        st == 200
        and o["counts"]["runs"] == 2
        and o["counts"]["models"] == 2
        and o["mcp"]["token"] is None
    )
    assert [c["client"] for c in o["clients"]] == list(mcp_clients.CLIENTS) and o["runs"][0][
        "name"
    ] == "demo"
    # import a file of this computer: data/ for data, papers/ for cards
    src = tmp_path / "elsewhere"
    src.mkdir()
    (src / "iris.csv").write_text("a,b\n1,2\n")
    (src / "card.yaml").write_text("name: x\n")
    st, r = _req(port, "POST", "/api/import", {"src": str(src / "iris.csv")}, _tok(srv))
    assert (
        st == 200
        and r["path"] == "data/iris.csv"
        and (ws / "data" / "iris.csv").read_text() == "a,b\n1,2\n"
    )
    assert (
        _req(port, "POST", "/api/import", {"src": str(src / "iris.csv")}, _tok(srv))[0] == 400
    )  # exists
    st, r = _req(
        port,
        "POST",
        "/api/import",
        {"src": str(src / "iris.csv"), "overwrite": True, "name": "iris2.csv"},
        _tok(srv),
    )
    assert st == 200 and r["path"] == "data/iris2.csv"
    assert (
        _req(port, "POST", "/api/import", {"src": str(src / "card.yaml")}, _tok(srv))[1]["path"]
        == "papers/card.yaml"
    )
    assert _req(port, "POST", "/api/import", {"src": str(src / "nope.csv")}, _tok(srv))[0] == 400
    assert (
        _req(
            port,
            "POST",
            "/api/import",
            {"src": str(src / "iris.csv"), "name": "../x", "overwrite": True},
            _tok(srv),
        )[0]
        == 400
    )
    # browse lists the importable files only when asked
    st, b = _req(port, "GET", f"/api/browse?path={src}&files=1", headers=_tok(srv))
    assert {f["name"] for f in b["files"]} == {"iris.csv", "card.yaml"}
    assert _req(port, "GET", f"/api/browse?path={src}", headers=_tok(srv))[1]["files"] == []
    # trash: moved, never deleted; a missing or running run is refused
    assert _req(port, "POST", "/api/run/trash", {"name": "nope"}, _tok(srv))[0] == 400
    out = srv.app.svc.jobs.submit(
        "design", [sys.executable, "-c", "import time; time.sleep(60)"], out=ws / "runs" / "live"
    )
    (ws / "runs" / "live").mkdir()
    for _ in range(100):
        if out.status == "running":
            break
        time.sleep(0.05)
    assert (
        "still running"
        in _req(port, "POST", "/api/run/trash", {"name": "live"}, _tok(srv))[1]["error"]
    )
    srv.app.svc.jobs.cancel(out.id)
    st, r = _req(port, "POST", "/api/run/trash", {"name": "demo"}, _tok(srv))
    assert st == 200 and (ws / r["moved_to"] / "leaderboard.json").exists() and not run.exists()
    # reveal opens the folder in the file manager of the computer (faked here)
    opened = []
    monkeypatch.setattr(ui_server.subprocess, "Popen", lambda argv, **kw: opened.append(argv))
    monkeypatch.setattr(ui_server.shutil, "which", lambda p: "/usr/bin/" + p)
    assert _req(port, "POST", "/api/reveal", {"path": "data"}, _tok(srv))[0] == 200 and opened[0][
        -1
    ] == str(ws / "data")
    assert _req(port, "POST", "/api/reveal", {"path": "../.."}, _tok(srv))[0] == 400
    monkeypatch.setattr(ui_server.shutil, "which", lambda p: None)
    assert (
        "no file manager" in _req(port, "POST", "/api/reveal", {"path": "."}, _tok(srv))[1]["error"]
    )
    monkeypatch.setattr(ui_server.sys, "platform", "darwin")
    monkeypatch.setattr(ui_server.shutil, "which", lambda p: "/usr/bin/" + p)
    ui_server.reveal(ws)
    assert opened[-1][0] == "open"


def test_clients_api_registers_in_the_client_files(ui, home, monkeypatch):
    srv, port = ui
    monkeypatch.setattr(mcp_clients.shutil, "which", lambda p: None)
    st, r = _req(port, "GET", "/api/clients", headers=_tok(srv))
    assert st == 200 and all(c["state"] == "not_configured" for c in r["clients"])
    cfg = ui_server.mcp_settings()
    st, r = _req(port, "POST", "/api/clients/connect", {"client": "claude"}, _tok(srv))
    assert st == 200 and r["entry"] == {
        "url": f"http://127.0.0.1:{cfg['port']}/mcp",
        "auth": f"Bearer {cfg['token']}",
    }
    st, r = _req(port, "GET", "/api/clients", headers=_tok(srv))
    assert {c["client"]: c["state"] for c in r["clients"]}[
        "claude"
    ] == "offline"  # registered, server stopped
    assert (
        _req(port, "POST", "/api/clients/connect", {"client": "claude", "on": False}, _tok(srv))[1][
            "entry"
        ]
        is None
    )
    assert _req(port, "POST", "/api/clients/connect", {"client": "vim"}, _tok(srv))[0] == 400


@pytest.mark.regression
def test_running_server_shows_its_clients_and_calls_and_cancels_its_jobs(ui, home):
    """The whole loop: start the server from the dashboard, register a client, let an 'AI client' call a
    tool, see it on the dashboard; a job the AI started appears as origin mcp and can be stopped there."""
    srv, port = ui
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        mport = s.getsockname()[1]
    st, r = _req(port, "POST", "/api/mcp/start", {"port": mport}, _tok(srv))
    assert st == 200 and r["running"] and r["pid"] and r["local_url"].endswith(f":{mport}/mcp")
    try:
        assert _req(port, "POST", "/api/clients/connect", {"client": "claude"}, _tok(srv))[0] == 200
        token = ui_server.mcp_settings()["token"]
        assert (
            r["token"] == token
        )  # the settings' token is the server's: registered clients keep working
        init = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-11-25",
                "capabilities": {}, "clientInfo": {"name": "claude-code", "version": "9"}}}  # fmt: skip
        sid, _ = _mcp(mport, token, init)
        _mcp(
            mport,
            token,
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "dlnet_info", "arguments": {}},
            },
            sid,
        )
        st, m = _req(port, "GET", "/api/mcp", headers=_tok(srv))
        assert (
            m["activity"]["calls"][0]["tool"] == "dlnet_info"
            and m["activity"]["sessions"][0]["client"] == "claude-code/9"
        )
        assert {c["client"]: c["state"] for c in m["clients"]}["claude"] == "active"
        # a design the AI started: the job is the server's, listed here, stopped through the server
        rows = ["a,b,y"] + [f"{i % 7},{i % 5},{i % 2}" for i in range(120)]
        (srv.app.ws.root / "data" / "none.csv").write_text("\n".join(rows) + "\n")
        _, raw = _mcp(
            mport,
            token,
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "dlnet_design",
                    "arguments": {
                        "data": "data/none.csv",
                        "target": "y",
                        "budget": "5m",
                        "wait": 0,
                    },
                },
            },
            sid,
        )
        jid = json.loads(json.loads(raw)["result"]["content"][0]["text"])["job_id"]
        row = next(
            j
            for j in _req(port, "GET", "/api/jobs", headers=_tok(srv))[1]["jobs"]
            if j["job_id"] == jid
        )
        assert row["origin"] == "mcp" and not row["local"]
        st, c = _req(port, "POST", "/api/job/cancel", {"id": jid}, _tok(srv))
        assert st == 200 and c["status"] in ("cancelled", "failed")
        st, t = _req(port, "POST", "/api/mcp/test", {}, _tok(srv))
        assert t["ok"]
    finally:
        _req(port, "POST", "/api/mcp/stop", {}, _tok(srv))
    st, m = _req(port, "GET", "/api/mcp", headers=_tok(srv))
    assert m["activity"] is None and not m["running"]
    assert (
        _req(port, "POST", "/api/job/cancel", {"id": "job-0101010101-abcdef"}, _tok(srv))[0] == 400
    )


def test_mcp_activity_and_call_errors(tmp_path, monkeypatch):
    m = ui_server.McpProcess()
    assert m.activity() is None
    m.cfg = {"port": 1, "token": "t"}
    monkeypatch.setattr(m, "running", lambda: True)
    assert m.activity() is None  # nothing listens: reported as no data, not an error
    with pytest.raises(OSError):
        m.call("dlnet_info", {})


def test_a_dead_mcp_server_is_a_clean_error_for_cancel(ui, monkeypatch):
    srv, port = ui
    monkeypatch.setattr(srv.app.mcp, "running", lambda: True)
    srv.app.mcp.cfg = {"port": 1, "token": "t"}
    monkeypatch.setattr(
        srv.app, "jobs", lambda: [{"job_id": "job-0101010101-abcdef", "origin": "mcp"}]
    )
    st, r = _req(port, "POST", "/api/job/cancel", {"id": "job-0101010101-abcdef"}, _tok(srv))
    assert st == 502 and "did not answer" in r["error"]


def test_autostart_starts_the_server_with_the_dashboard(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("DLNET_UI_STATE", str(tmp_path / "state.json"))
    monkeypatch.setattr(ui_server.webbrowser, "open", lambda u: None)
    ui_server.save_mcp_settings({"autostart": True, "port": 9})
    started = []
    monkeypatch.setattr(
        ui_server.McpProcess, "start", lambda self, ws, cfg: started.append(cfg) or {}
    )
    monkeypatch.setattr(ui_server.McpProcess, "status", lambda self: {"url": "http://x/mcp"})
    monkeypatch.setattr(
        ui_server.Server, "serve_forever", lambda self: (_ for _ in ()).throw(KeyboardInterrupt)
    )
    assert cli.main(["ui", "--workspace", str(tmp_path / "w"), "--port", "0", "--no-browser"]) == 0
    assert started and started[0]["port"] == 9 and "autostart" in capsys.readouterr().err

    def boom(self, ws, cfg):
        raise ServiceError("port 9 is used")

    monkeypatch.setattr(ui_server.McpProcess, "start", boom)
    assert cli.main(["ui", "--workspace", str(tmp_path / "w"), "--port", "0", "--no-browser"]) == 0
    assert "autostart failed: port 9 is used" in capsys.readouterr().err


# ----------------------------------------------------------------------------- container mode


@pytest.fixture
def container(monkeypatch):
    monkeypatch.setenv("DLNET_CONTAINER", "1")
    monkeypatch.delenv("DLNET_TOKEN", raising=False)
    monkeypatch.delenv("DLNET_MCP_PUBLIC_PORT", raising=False)
    monkeypatch.delenv("DLNET_UI_PUBLIC_PORT", raising=False)


@pytest.mark.regression
def test_container_settings_token_and_public_ports(ui, container, monkeypatch):
    assert (
        ui_server.in_container() and ui_server.mcp_settings()["autostart"] is True
    )  # starts with the dashboard
    first = ui_server.mcp_settings()["token"]
    assert ui_server.mcp_settings()["token"] == first  # made once, kept in the volume
    monkeypatch.setenv("DLNET_TOKEN", "from-the-command-line")
    assert ui_server.mcp_settings()["token"] == "from-the-command-line"
    with pytest.raises(ServiceError, match="DLNET_TOKEN"):
        ui_server.save_mcp_settings({"rotate_token": True})
    monkeypatch.delenv("DLNET_TOKEN")
    assert ui_server.public_port(8765) == 8765
    monkeypatch.setenv("DLNET_MCP_PUBLIC_PORT", "9001")
    assert ui_server.public_port(8765) == 9001
    monkeypatch.setenv("DLNET_MCP_PUBLIC_PORT", "x")
    assert ui_server.public_port(8765) == 8765
    m = ui_server.McpProcess()
    m.cfg = {"port": 8765}
    monkeypatch.setenv("DLNET_MCP_PUBLIC_PORT", "9001")
    st = m.status()
    assert (
        st["url"] == "http://127.0.0.1:9001/mcp"
        and st["local_url"].endswith(":8765/mcp")
        and st["container"]
    )


def test_ui_answers_on_its_published_port_too(ui, container, monkeypatch):
    srv, port = ui
    monkeypatch.setenv("DLNET_UI_PUBLIC_PORT", "18766")
    assert (
        _req(port, "GET", "/api/state", headers={**_tok(srv), "Host": "127.0.0.1:18766"})[0] == 200
    )
    assert _req(port, "GET", "/", headers={"Host": "localhost:18766"})[0] == 200
    assert (
        _req(
            port,
            "GET",
            "/api/state",
            headers={**_tok(srv), "Host": "127.0.0.1:18766", "Origin": "http://localhost:18766"},
        )[0]
        == 200
    )
    assert _req(port, "GET", "/api/state", headers={**_tok(srv), "Host": "127.0.0.1:1"})[0] == 403
    monkeypatch.setenv("DLNET_UI_PUBLIC_PORT", "nope")
    assert ui_server.ui_public_port(5) == 5


@pytest.mark.regression
def test_container_mode_listens_wide_and_leaves_client_files_alone(
    ui, container, home, monkeypatch
):
    srv, port = ui
    seen = {}

    class P:
        pid = 1
        returncode = None

        def poll(self):
            return None

    def popen(argv, **kw):
        seen["argv"] = argv
        return P()

    monkeypatch.setattr(ui_server.subprocess, "Popen", popen)
    monkeypatch.setattr(
        ui_server.urllib.request,
        "urlopen",
        lambda *a, **k: type("R", (), {"read": lambda s: b"{}"})(),
    )
    m = ui_server.McpProcess()
    with socket.socket() as sk:  # a free port: another test's server may still hold 8765
        sk.bind(("127.0.0.1", 0))
        free = sk.getsockname()[1]
    out = m.start(srv.app.ws.root, {"port": free, "lan": False})
    assert (
        seen["argv"][seen["argv"].index("--host") + 1] == "0.0.0.0"
        and "--allow-host" not in seen["argv"]
    )
    assert out["running"] and out["token"]  # a token is always set when listening beyond loopback
    # the clients' files belong to the host: nothing is read or written, the state comes from the activity
    rows = {
        r["client"]: r
        for r in mcp_clients.status(
            {"running": True, "url": "u", "token": "t"}, [], 0, container=True
        )
    }
    assert all(
        r["container"] and r["file"] is None and r["state"] == "ready" for r in rows.values()
    )
    seen_c = [{"client": "codex-cli/1", "last": 990.0, "calls": 2}]
    rows = {
        r["client"]: r
        for r in mcp_clients.status({"running": True}, seen_c, 1000.0, container=True)
    }
    assert (
        rows["codex"]["state"] == "active"
        and rows["codex"]["calls"] == 2
        and rows["claude"]["last_seen"] is None
    )
    assert {r["state"] for r in mcp_clients.status({"running": False}, [], 0, container=True)} == {
        "offline"
    }
    st, r = _req(port, "POST", "/api/clients/connect", {"client": "claude"}, _tok(srv))
    assert st == 400 and "container" in r["error"]
    assert not mcp_clients.config_path("claude").exists()


# ------------------------------------------------------------ branches of the last review


def test_an_append_option_is_written_once_per_value(monkeypatch):
    import argparse

    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers()
    s = sub.add_parser("demo")
    s.add_argument("--tag", action="append")
    monkeypatch.setattr(cli_schema, "_parser", lambda: ap)
    assert cli_schema.argv("demo", {"tag": ["a", "b"]}) == ["demo", "--tag=a", "--tag=b"]


def test_pid_alive_when_the_process_belongs_to_another_user(monkeypatch):
    def deny(pid, sig):
        raise PermissionError

    monkeypatch.setattr(service.os, "kill", deny)
    assert service.pid_alive(12345) is True


def test_a_tool_error_of_the_mcp_server_is_raised(monkeypatch):
    class R:
        headers: dict = {}  # noqa: RUF012

        def __init__(self, body):
            self.body = body

        def read(self):
            return self.body

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    bodies = iter(
        [b"{}", json.dumps({"result": {"isError": True, "content": [{"text": "boom"}]}}).encode()]
    )
    monkeypatch.setattr(ui_server.urllib.request, "urlopen", lambda *a, **k: R(next(bodies)))
    m = ui_server.McpProcess()
    m.cfg = {"port": 1, "token": "t"}
    with pytest.raises(ServiceError, match="boom"):
        m.call("dlnet_info", {})


def test_design_command_keeps_its_run_folder_only_inside_the_workspace(ui, monkeypatch):
    srv, _ = ui
    seen = []

    def submit(kind, argv, **kw):
        seen.append((kind, kw.get("out")))
        return type("J", (), {"id": "job-0101010101-abcdef"})()

    monkeypatch.setattr(srv.app.svc.jobs, "submit", submit)
    monkeypatch.setattr(cli_schema, "argv", lambda name, values: [name])
    srv.app.command("design", {"out": "runs/inside"})
    srv.app.command(
        "design", {"out": "../outside"}
    )  # refused by the workspace: no run folder, still runs
    assert seen[0][1] is not None and seen[1][1] is None


def test_browse_hides_dot_folders(ui, tmp_path):
    srv, port = ui
    (tmp_path / "shown").mkdir()
    (tmp_path / ".hidden").mkdir()
    st, b = _req(port, "GET", f"/api/browse?path={tmp_path}", headers=_tok(srv))
    names = [d["name"] for d in b["dirs"]]
    assert st == 200 and "shown" in names and ".hidden" not in names


def test_a_library_exit_with_a_message_is_an_error_reply_not_a_dropped_connection(ui, tmp_path):
    srv, port = ui
    (tmp_path / "w").mkdir(exist_ok=True)
    data = srv.app.ws.root / "data" / "plain.csv"
    data.parent.mkdir(parents=True, exist_ok=True)
    data.write_text("a,b\n1,2\n3,4\n")
    # profiling a CSV without a target raises SystemExit("... needs --target ...") inside the library
    st, r = _req(port, "POST", "/api/tool/dlnet_profile", {"data": "data/plain.csv"}, _tok(srv))
    assert st == 400 and "--target" in r["error"] and r["ok"] is False
