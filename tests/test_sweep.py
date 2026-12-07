"""v2.3 sweeps: plan, run, rank, promote, Colab share and limits (dlnet/sweep.py, sweep_cli.py, dlnet_sweep)."""

# ruff: noqa: F811  (the module-scoped `ws` fixture is imported from test_trials and used by name)

from __future__ import annotations

import json
import re
import time

import pytest
from test_colab import _login, fake  # noqa: F401
from test_trials import ws  # noqa: F401

from dlnet import colab, mcp_tools, service, sweep, sweep_cli, trials
from dlnet.service import ServiceError

BASE = {"target": "y", "epochs": 2, "device": "cpu", "amp": "off"}


@pytest.fixture
def sw(ws, fake):
    root, pkg = ws
    wsp = service.Workspace(root)
    jobs = service.Jobs(wsp, 2)
    cs = colab.ColabService(root)
    s = sweep.Sweeps(trials.Trials(wsp, jobs, cs))
    s.poll = 0.2
    yield s, pkg, fake
    cs.close()
    jobs.shutdown()


def _row(pkg, seed, val, lr=0.01, status="succeeded", tid=None):
    return {"package": pkg, "hparams": {"lr": lr, "seed": seed}, "status": status, "best_val": val, "trial": tid or f"t{seed}{lr}"}  # fmt: skip


def _wait(s, sid, timeout=240):
    end = time.time() + timeout
    while time.time() < end:
        g = s.get(sid)
        if g["status"] != "running":
            return g
        time.sleep(0.3)
    raise AssertionError("sweep did not end")


def test_space_text_and_its_errors():
    assert sweep.parse_space("lr=0.001,0.003 wd=0.01;batch=16") == {
        "lr": [0.001, 0.003],
        "wd": [0.01],
        "batch": [16],
    }
    assert sweep.parse_space({"epochs": 3, "amp": ["off", "bf16"]}) == {
        "epochs": [3],
        "amp": ["off", "bf16"],
    }
    assert sweep.parse_space("") == {} and sweep.parse_space(None) == {}
    for bad, msg in (("lr", "name=v1,v2"), ("momentum=1", "cannot sweep"), ("lr=", "no values"),
                     ("lr=abc", "not a number"), ("lr=-1", "above 0")):  # fmt: skip
        with pytest.raises(ServiceError, match=msg):
            sweep.parse_space(bad)
    assert sweep.parse_space("seed=0,1") == {"seed": [0, 1]}


def test_plan_grid_random_seeds_and_limits(sw):
    s, pkg, _ = sw
    g = s.plan([pkg], "lr=0.001,0.003 wd=0.01,0.05", "grid", seeds=2, base={"epochs": 2})
    assert (
        len(g) == 8
        and {x["hparams"]["seed"] for x in g} == {0, 1}
        and g[0]["hparams"]["epochs"] == 2
    )
    two = s.plan([pkg, pkg + "2"], "lr=0.001,0.003")
    assert len(two) == 4 and two[2]["package"].endswith("2")
    r = s.plan([pkg], "lr=0.001,0.003,0.01 wd=0.01,0.05", "random", n=4)
    assert len(r) == 4 and len({json.dumps(x["hparams"], sort_keys=True) for x in r}) == 4
    assert len(s.plan([pkg], "lr=0.001,0.003", "random", n=10)) == 2  # no more than the space holds
    default = s.plan([pkg])  # the searched lr x0.5 / x1 / x2
    assert len(default) == 3 and default[0]["hparams"]["lr"] < default[2]["hparams"]["lr"]
    assert len(s.plan([pkg], "seed=0,1,2")) == 3
    with pytest.raises(ServiceError, match="already in the space"):
        s.plan([pkg], "seed=0,1", seeds=2)
    with pytest.raises(ServiceError, match="unknown mode"):
        s.plan([pkg], "lr=1", "bayes")
    with pytest.raises(ServiceError, match="at least one package"):
        s.plan([])
    with pytest.raises(ServiceError, match="at least 1"):
        s.plan([pkg], "lr=1", seeds=0)
    with pytest.raises(ServiceError, match="more than the limit"):
        s.plan(
            [pkg],
            "lr="
            + ",".join(str(i + 1) for i in range(30))
            + " wd="
            + ",".join(str(i + 1) for i in range(8)),
        )


def test_default_space_needs_a_searched_lr(sw, monkeypatch):
    s, pkg, _ = sw
    monkeypatch.setattr(s.trials, "searched_of", lambda p: {"lr": None})
    with pytest.raises(ServiceError, match="no searched learning rate"):
        s.plan([pkg])


def test_ranking_pairs_seeds_and_corrects_for_many():
    rows = [_row("p", i, v, 0.01) for i, v in enumerate((0.90, 0.91, 0.92))]
    rows += [
        _row("p", i, v, 0.1) for i, v in enumerate((0.70, 0.72, 0.71))
    ]  # clearly worse, paired
    rows += [_row("p", i, v, 0.03) for i, v in enumerate((0.905, 0.905, 0.925))]  # about the same
    rows += [_row("p", 0, 0.99, 9.0, status="failed"), _row("p", 0, None, 8.0)]
    r = sweep.Sweeps.rank(rows)
    assert [g["hparams"]["lr"] for g in r] == [0.03, 0.01, 0.1] or r[0]["verdict"] == "best"
    assert r[0]["rank"] == 1 and r[0]["verdict"] == "best" and r[0]["n"] == 3
    assert r[-1]["hparams"]["lr"] == 0.1 and r[-1]["verdict"] == "worse" and r[-1]["p_adj"] < 0.05
    assert {g["verdict"] for g in r[1:-1]} <= {"no significant difference", "worse"}
    one = sweep.Sweeps.rank([_row("p", 0, 0.9, 0.01), _row("p", 0, 0.8, 0.02)])
    assert [g["verdict"] for g in one] == ["best", "not tested"] and one[0]["std"] is None
    assert (
        sweep.Sweeps.rank([]) == []
        and sweep.Sweeps.rank([_row("p", 0, 0.5, status="failed")]) == []
    )
    disjoint = sweep.Sweeps.rank([_row("p", 0, 0.9, 0.01), _row("p", 5, 0.8, 0.02)])
    assert (
        disjoint[1]["verdict"] == "-" and disjoint[1]["diff"] is None
    )  # no seed in common: nothing to pair


def test_a_local_sweep_ranks_promotes_and_changes_the_defaults(sw):
    s, pkg, _ = sw
    g = s.start([pkg], "data/t.csv", "lr=0.003,0.03", "grid", seeds=2, hparams=BASE, local_slots=2, promote_best=True, title="two lrs")  # fmt: skip
    assert g["total"] == 4 and g["status"] == "running"
    done = _wait(s, g["id"])
    assert done["status"] == "done" and done["done"] == 4 and len(done["ranking"]) == 2
    assert (
        done["ranking"][0]["n"] == 2
        and done["promoted"]["package"] == pkg
        and done["error"] is None
    )
    best = json.loads((service.Workspace(s.ws.root).path(pkg) / "best_hparams.json").read_text())
    assert best["sweep"] == g["id"] and best["hparams"]["lr"] == done["ranking"][0]["hparams"]["lr"]
    assert (s.ws.path(pkg) / "model.pt").exists()
    again = s.trials.start(
        pkg, "data/t.csv", {"target": "y", "epochs": 1, "device": "cpu"}, promote=False
    )
    assert (
        again["hparams"]["lr"] == best["hparams"]["lr"]
    )  # the package now defaults to the best lr
    assert s.listing()[0]["id"] == g["id"] and s.listing()[0]["best"] is not None
    with pytest.raises(ServiceError, match="unknown sweep"):
        s.path("sw-000000-000000-ffff")
    with pytest.raises(ServiceError, match="not a sweep id"):
        s.path("nope")
    assert s.delete(g["id"]) == {"deleted": g["id"]} and all(
        x["id"] != g["id"] for x in s.listing()
    )


def test_cancel_stops_the_trials_and_a_running_sweep_cannot_be_deleted(sw):
    s, pkg, _ = sw
    g = s.start(
        [pkg], "data/t.csv", "lr=0.003,0.03,0.1", hparams={**BASE, "epochs": 300}, local_slots=1
    )
    with pytest.raises(ServiceError, match="cancel it first"):
        s.delete(g["id"])
    s.cancel(g["id"])
    c = s.get(g["id"])
    assert c["status"] == "cancelled"
    end = time.time() + 60
    while time.time() < end and any(
        x["status"] not in trials.FINAL for x in s.get(g["id"])["items"] if x["trial"]
    ):
        time.sleep(0.3)
    assert all(x["status"] in trials.FINAL for x in s.get(g["id"])["items"] if x["trial"])
    assert s.cancel(g["id"]) == {"cancelled": g["id"]}
    with pytest.raises(ServiceError, match="no trial of this sweep succeeded"):
        s.promote(g["id"])


def test_trials_that_cannot_start_do_not_stop_the_others(sw):
    s, pkg, _ = sw
    g = s.start(
        [pkg], "data/t.csv", "lr=0.003", hparams={**BASE, "target": "no_such_column"}, local_slots=1
    )
    done = _wait(s, g["id"])  # the failing trial ends as failed: the sweep still finishes
    assert (
        done["status"] == "done"
        and done["ranking"] == []
        and done["items"][0]["status"] == "failed"
    )
    g2 = s.start([pkg], "data/t.csv", "lr=0.003", hparams=BASE, driver=False)
    s.trials.get(g2["items"][0]["trial"])
    s.cancel(g2["id"])
    bad = s.plan([pkg], "lr=0.003", base=BASE)
    assert bad
    # an item whose start is refused locally is recorded, the rest go on
    orig = s.trials.start
    calls = []

    def flaky(package, data, hp, backend, **kw):
        calls.append(hp.get("lr"))
        if hp.get("lr") == 0.003:
            raise ServiceError("refused for the test")
        return orig(package, data, hp, backend, **kw)

    s.trials.start = flaky
    g3 = s.start([pkg], "data/t.csv", "lr=0.003,0.03", hparams=BASE, local_slots=2, driver=False)
    assert g3["items"][0]["error"] == "refused for the test" and g3["items"][1]["trial"]
    s.trials.start = orig
    s.cancel(g3["id"])


def test_start_checks_its_arguments(sw):
    s, pkg, _ = sw
    with pytest.raises(ServiceError, match="local, colab or both"):
        s.start([pkg], "data/t.csv", "lr=1", backends=["tpu"])
    with pytest.raises(ServiceError, match="local, colab or both"):
        s.start([pkg], "data/t.csv", "lr=1", backends=[])
    with pytest.raises(ServiceError):
        s.start(["runs/none/x"], "data/t.csv", "lr=1")
    with pytest.raises(ServiceError):
        s.start([pkg], "data/none.csv", "lr=1")
    s.trials.colab = None
    with pytest.raises(ServiceError, match="no Colab service"):
        s.start([pkg], "data/t.csv", "lr=1", backends="colab")


def test_colab_share_estimate_and_blocking(sw):
    s, pkg, fake = sw
    cs = s.trials.colab
    hist = cs.history_file
    hist.parent.mkdir(parents=True, exist_ok=True)
    now = time.time()
    hist.write_text(
        "".join(
            json.dumps({"t": now - 100 + i, "balance": 50, "rate": 2.0, "assignments": 1}) + "\n"
            for i in range(3)
        )
    )
    _login(fake)
    (fake / "balance").write_text("1.5")
    cs.set_settings({"block_units": 0})
    cs.info(fresh=True)
    with pytest.raises(ServiceError, match="compute units and the balance is"):
        s.start(
            [pkg], "data/t.csv", "lr=0.001,0.003,0.01", backends=["colab"], hours_each=1.0
        )  # 6 units > 1.5
    (fake / "balance").write_text("50")
    cs.set_settings(
        {"block_units": 100}
    )  # the balance is under the blocking threshold: Colab refuses
    cs.info(fresh=True)
    g = s.start(
        [pkg],
        "data/t.csv",
        "lr=0.003",
        hparams=BASE,
        backends=["colab"],
        hours_each=0.1,
        driver=False,
    )
    assert g["status"] == "failed" and "blocking threshold" in g["error"]
    both = s.start(
        [pkg],
        "data/t.csv",
        "lr=0.003,0.03",
        hparams=BASE,
        backends=["local", "colab"],
        hours_each=0.1,
        driver=False,
    )
    assert (
        both["status"] == "running" and both["waiting"] and "blocking threshold" in both["waiting"]
    )
    assert (
        both["items"][0]["backend"] == "local" and both["items"][1]["trial"] is None
    )  # waits for a free slot
    assert both["estimate"]["trials"] == 1
    s.cancel(both["id"])


def test_a_sweep_runs_on_this_machine_and_on_colab_at_once(sw):
    s, pkg, fake = sw
    cs = s.trials.colab
    _login(fake)
    cs.set_settings({"max_sessions": 1, "block_units": 0, "warn_units": 0, "warn_hours": 0})
    g = s.start([pkg], "data/t.csv", "lr=0.003,0.03,0.1", hparams=BASE, backends=["local", "colab"], colab_gpu="T4", local_slots=1, hours_each=0.01)  # fmt: skip
    done = _wait(s, g["id"], 400)
    assert done["status"] == "done" and done["done"] == 3
    assert {i["backend"] for i in done["items"]} == {"local", "colab"}
    assert done["colab_units"] is None or done["colab_units"] >= 0
    assert len(done["ranking"]) == 3
    assert json.loads((fake / "sessions.json").read_text()) == []  # every session was stopped


def test_cli_plan_run_show_rank_list_promote_cancel_delete(ws, capsys, tmp_path):
    root, pkg = ws
    run = lambda *a: sweep_cli.run(_args(root, *a))
    assert run("plan", "--package", pkg, "--space", "lr=0.001,0.003") == 0
    assert "2 trials" in capsys.readouterr().out
    assert run("plan", "--package", pkg, "--space", "lr=0.001", "--json") == 0
    assert json.loads(capsys.readouterr().out)["trials"][0]["package"] == pkg
    assert (
        sweep_cli.run(_args(tmp_path, "list")) == 0 and "no sweeps yet" in capsys.readouterr().out
    )
    assert run("run") == 2 and "needs --package" in capsys.readouterr().err
    assert run("show") == 2 and "exactly one sweep id" in capsys.readouterr().err
    assert run("run", "--package", pkg, "--data", "data/t.csv", "--target", "y", "--epochs", "2", "--space", "lr=0.003,0.03",
               "--seeds", "2", "--local-slots", "2", "--promote-best") == 0  # fmt: skip
    out = capsys.readouterr().out
    assert "done" in out and "4/4 done" in out and "verdict" in out
    sid = re.search(r"sw-\d{6}-\d{6}-[0-9a-f]{4}", out).group(0)
    assert run("list") == 0 and sid in capsys.readouterr().out
    assert run("show", sid) == 0 and "colab" not in capsys.readouterr().out.split("\n")[0]
    assert run("rank", sid, "--json") == 0 and json.loads(capsys.readouterr().out)["ranking"]
    assert run("promote", sid) == 0 and "best_hparams.json" in capsys.readouterr().out
    assert run("cancel", sid) == 0 and "cancelled" in capsys.readouterr().out
    assert run("delete", sid) == 0 and "deleted" in capsys.readouterr().out
    assert run("show", sid) == 2 and "unknown sweep" in capsys.readouterr().err


def test_cli_run_json_and_ctrl_c(ws, capsys, monkeypatch):
    root, pkg = ws
    args = _args(root, "run", "--package", pkg, "--data", "data/t.csv", "--target", "y", "--epochs", "300", "--space", "lr=0.003,0.03", "--json")  # fmt: skip
    real = time.sleep
    n = {"i": 0}

    def sleep(x):
        n["i"] += 1
        if n["i"] > 2:
            raise KeyboardInterrupt
        real(min(x, 0.2))

    monkeypatch.setattr(sweep_cli.time, "sleep", sleep)
    assert sweep_cli.run(args) == 1
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "cancelled"
    assert sweep_cli.ranking_text([]) == "no trial has succeeded yet"
    est = {"id": "sw-1", "status": "running", "done": 0, "total": 1, "backends": ["colab"], "ranking": [],
           "estimate": {"units": 1.0, "trials": 1, "balance": 5, "basis": "measured"}, "colab_units": 0.5,
           "waiting": "later", "error": "boom"}  # fmt: skip
    t = sweep_cli.text(est)
    assert (
        "colab estimate" in t
        and "used so far" in t
        and "waiting: later" in t
        and "error: boom" in t
    )
    sweep_cli.run(_args(root, "cancel", out["id"]))
    capsys.readouterr()


def _args(root, action, *rest):
    from dlnet import cli

    p = cli.build_parser()
    return p.parse_args(["sweep", action, *[a for a in rest], "--workspace", str(root)])


def test_the_mcp_tool_and_the_driver_thread(ws, fake):
    root, pkg = ws
    svc = mcp_tools.Service(root)
    try:
        assert svc.call("dlnet_sweep", {})["sweeps"] is not None
        plan = svc.call(
            "dlnet_sweep",
            {"action": "plan", "packages": [pkg], "space": "lr=0.003,0.03", "seeds": 2},
        )
        assert plan["count"] == 4
        with pytest.raises(ServiceError, match="needs `data`"):
            svc.call("dlnet_sweep", {"action": "start", "packages": [pkg]})
        g = svc.call("dlnet_sweep", {"action": "start", "packages": [pkg], "data": "data/t.csv", "target": "y", "epochs": 2,
                                     "space": "lr=0.003,0.03", "local_slots": 2, "promote_best": True})  # fmt: skip
        end = time.time() + 200
        while time.time() < end:  # nobody asks: the driver thread alone finishes it
            f = json.loads((root / "sweeps" / g["id"] / "sweep.json").read_text())
            if f["status"] != "running":
                break
            time.sleep(0.5)
        assert f["status"] == "done"
        assert svc.call("dlnet_sweep", {"action": "show", "sweep": g["id"]})["ranking"]
        assert svc.call("dlnet_sweep", {"action": "rank", "sweep": g["id"]})["ranking"]
        assert svc.call("dlnet_sweep", {"action": "promote", "sweep": g["id"]})["package"] == pkg
        with pytest.raises(ServiceError, match="needs `sweep`"):
            svc.call("dlnet_sweep", {"action": "show"})
        assert (
            svc.call("dlnet_sweep", {"action": "cancel", "sweep": g["id"]})["cancelled"] == g["id"]
        )
        assert svc.call("dlnet_sweep", {"action": "delete", "sweep": g["id"]})["deleted"] == g["id"]
        s2 = svc.sweeps
        assert s2 is svc.sweeps
        s2._drive("sw-000000-000000-ffff")  # a driver for a sweep that vanished ends quietly
        s2._drive("sw-000000-000000-ffff")
    finally:
        svc.close()


def test_a_broken_record_is_skipped_and_promotion_of_nothing_is_reported(sw):
    s, pkg, _ = sw
    bad = s.dir / "sw-000000-000000-aaaa"
    bad.mkdir(parents=True)
    (bad / "sweep.json").write_text("{not json")
    assert all(x["id"] != "sw-000000-000000-aaaa" for x in s.listing())
    g = s.start(
        [pkg],
        "data/t.csv",
        "lr=0.003",
        hparams={**BASE, "target": "no_such_column"},
        promote_best=True,
    )
    done = _wait(s, g["id"])
    assert done["status"] == "done" and "no trial of this sweep succeeded" in done["error"]
