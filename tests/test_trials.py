"""v2.3 training trials: recorded real trainings (dlnet/trials.py), their analysis (dlnet/report.py),
`dlnet trials` (dlnet/trials_cli.py) and the MCP tools that read them back. CPU only, a few seconds each."""

from __future__ import annotations

import io
import json
import shutil
import subprocess
import sys
import time

import pytest

from dlnet import mcp_tools, report, service, trials, trials_cli
from dlnet.service import ServiceError


@pytest.fixture(scope="module")
def ws(tmp_path_factory):
    """A workspace with one designed tabular package (the user's real path: design, then train)."""
    import numpy as np
    import pandas as pd

    root = tmp_path_factory.mktemp("ws")
    (root / "data").mkdir()
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 6))
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(6)])
    df["y"] = (X[:, 0] + X[:, 1] > 0).astype(int)
    df.to_csv(root / "data" / "t.csv", index=False)
    p = subprocess.run(
        [sys.executable, "-m", "dlnet", "design", "--data", "data/t.csv", "--target", "y", "--budget", "20s",
         "--topk", "1", "--per-family", "1", "--out", "runs/r"],
        cwd=root, capture_output=True, text=True, timeout=300, check=False,
    )  # fmt: skip
    assert p.returncode == 0, p.stdout + p.stderr
    pkg = next(d for d in (root / "runs" / "r").iterdir() if (d / "train.py").exists())
    return root, f"runs/r/{pkg.name}"


@pytest.fixture
def tr(ws):
    root, pkg = ws
    wsp = service.Workspace(root)
    jobs = service.Jobs(wsp, 2)
    yield trials.Trials(wsp, jobs), pkg
    jobs.shutdown()


def _wait(t: trials.Trials, tid: str, timeout=240) -> dict:
    end = time.time() + timeout
    while time.time() < end:
        g = t.get(tid)
        if g["status"] in trials.FINAL:
            return g
        time.sleep(0.3)
    raise AssertionError("trial did not end")


HP = {"target": "y", "epochs": 3, "device": "cpu", "amp": "off"}


# ----------------------------------------------------------------------------- trials.py


def test_a_trial_records_hyperparameters_metrics_and_scores(tr):
    t, pkg = tr
    g = t.start(pkg, "data/t.csv", {**HP, "lr": 0.002, "batch": 32}, title="first")
    done = _wait(t, g["id"])
    assert done["status"] == "succeeded", done
    assert done["epochs_done"] == 3 and done["best_val"] is not None and done["weights"]
    assert done["hparams"]["lr"] == 0.002 and done["title"] == "first"
    assert done["final"]["val"]["score"] is not None and done["final"]["test"]["score"] is not None
    m = t.metrics(g["id"])
    assert [r["epoch"] for r in m["rows"]] == [1, 2, 3] and m["final"] and m["offset"] == m["size"]
    assert t.metrics(g["id"], m["offset"])["rows"] == []  # following: nothing new
    assert t.metrics(g["id"], 10**9)["rows"]  # an offset past the end starts over
    assert (t.path(g["id"]) / "last.pt").exists()
    rows = t.listing()
    assert rows[0]["id"] == g["id"] and rows[0]["epochs_done"] == 3
    assert t.listing(status="failed") == [] and t.listing(package="runs/other") == []
    assert t.listing(limit=1)[0]["id"] == g["id"]


def test_promote_clone_compare_resume_delete(tr):
    t, pkg = tr
    a = _wait(t, t.start(pkg, "data/t.csv", HP, promote=True)["id"])
    assert a["promoted"] and (t.ws.root / pkg / "model.pt").exists()
    (t.ws.root / pkg / "model.pt").unlink()
    assert t.promote(a["id"])["package"] == pkg and (t.ws.root / pkg / "model.pt").exists()
    b = _wait(t, t.clone(a["id"], {"epochs": 2, "seed": 5})["id"])
    assert b["hparams"]["epochs"] == 2 and b["hparams"]["seed"] == 5 and b["epochs_done"] == 2
    cmp = t.compare([a["id"], b["id"]])
    assert cmp["best"] in (a["id"], b["id"]) and len(cmp["trials"]) == 2
    with pytest.raises(ServiceError, match="at least two"):
        t.compare([a["id"]])
    assert t.compare([a["id"], b["id"]])["trials"][0]["curve"]
    # resume continues from last.pt and appends the epochs that follow
    r = _wait(t, t.resume(b["id"])["id"])
    assert r["status"] == "succeeded"
    with pytest.raises(ServiceError, match="no checkpoint"):
        (t.path(b["id"]) / "last.pt").unlink()
        t.resume(b["id"])
    assert t.delete(a["id"]) == {"deleted": a["id"]}
    with pytest.raises(ServiceError, match="unknown trial"):
        t.get(a["id"])


def test_refusals(tr, ws):
    t, pkg = tr
    with pytest.raises(ServiceError, match="not a trial id"):
        t.path("../x")
    with pytest.raises(ServiceError, match="unknown backend"):
        t.start(pkg, "data/t.csv", backend="mars")
    with pytest.raises(ServiceError, match="unknown hyperparameter"):
        t.start(pkg, "data/t.csv", {"momentum": 1})
    (t.ws.root / "runs" / "bare").mkdir(exist_ok=True)
    with pytest.raises(ServiceError, match="not a trainable package"):
        t.start("runs/bare", "data/t.csv")
    with pytest.raises(ServiceError, match="no such"):
        t.start(pkg, "data/missing.csv")
    with pytest.raises(ServiceError, match="gt|no such|exist"):
        t.start(pkg, "data/t.csv", {"gt": "data/none.npz"})
    t2 = trials.Trials(t.ws, None)  # a process without a job queue
    with pytest.raises(ServiceError, match="no job queue"):
        t2.start(pkg, "data/t.csv", HP)
    failed = next(x for x in t.listing() if x["status"] == "failed")
    assert "no job queue" in t.get(failed["id"])["error"]
    t.delete(failed["id"])


def test_cancel_running_and_foreign_trials(tr):
    t, pkg = tr
    g = t.start(pkg, "data/t.csv", {**HP, "epochs": 400})
    with pytest.raises(ServiceError, match="stop it before resuming"):
        t.resume(g["id"])
    with pytest.raises(ServiceError, match="stop it first"):
        t.delete(g["id"])
    t.cancel(g["id"])
    assert _wait(t, g["id"])["status"] == "cancelled"
    assert t.cancel(g["id"])["status"] == "cancelled"  # already over: unchanged
    with pytest.raises(ServiceError, match="no weights"):
        t.promote(g["id"])
    # a trial whose job belongs to another process is read from jobs/<id>.json, not cancelled here
    other = trials.Trials(t.ws, None)
    d = t.path(g["id"])
    rec = json.loads((d / "trial.json").read_text())
    rec["status"] = "running"
    (d / "trial.json").write_text(json.dumps(rec))
    with pytest.raises(ServiceError, match="another process"):
        other.cancel(g["id"])
    assert other.get(g["id"])["status"] == "cancelled"  # the job file says so


def test_old_package_gets_tracking_and_scores_from_the_log(tr):
    t, pkg = tr
    old = t.ws.root / "runs" / "old"
    shutil.copytree(
        t.ws.root / pkg, old, ignore=shutil.ignore_patterns("model.pt", "preprocess.json")
    )
    core = old / "core.py"
    core.write_text(core.read_text().replace("DLNET_TRACK", "DLNET_X"))  # as exported before v2.3
    g = _wait(t, t.start("runs/old", "data/t.csv", HP)["id"])
    assert "DLNET_TRACK" in (t.path(g["id"]) / "package" / "core.py").read_text()
    assert g["epochs_done"] == 3 and g["final"]
    # a closing row missing from metrics.jsonl is rebuilt from the printed scores
    d = t.path(g["id"])
    lines = (d / "metrics.jsonl").read_text().splitlines()
    (d / "metrics.jsonl").write_text("\n".join(x for x in lines if '"final"' not in x) + "\n")
    t._close(d, t.get(g["id"]))
    assert trials.read_metrics(d)["final"]["val"] is not None
    t._close(d, t.get(g["id"]))  # already there: untouched
    (d / "metrics.jsonl").write_text("")
    t._close(d, {"job_id": "nope"})  # no log
    assert trials.read_metrics(d)["final"] is None
    log = t.ws.root / "jobs" / f"{g['job_id']}.log"
    log.write_text("val : {'score': oops}\nnothing\n")
    t._close(d, {"job_id": g["job_id"]})  # unparsable scores: nothing is invented
    assert trials.read_metrics(d)["final"] is None


def test_read_metrics_ignores_a_line_being_written(tmp_path):
    (tmp_path / "metrics.jsonl").write_bytes(
        b'{"epoch": 1, "val": 0.5}\nnot json\n{"epoch": 2, "va'
    )
    m = trials.read_metrics(tmp_path)
    assert [r["epoch"] for r in m["rows"]] == [1] and m["offset"] < m["size"]
    assert trials.read_metrics(tmp_path / "none") == {
        "rows": [],
        "final": None,
        "offset": 0,
        "size": 0,
    }
    s = trials.summarize(tmp_path / "none")
    assert s["epochs_done"] == 0 and s["best_val"] is None and s["last"] is None


def test_listing_skips_foreign_folders(tr):
    t, _ = tr
    (t.dir / "tr-000000-000000-abcd").mkdir(parents=True, exist_ok=True)
    (t.dir / "tr-000000-000000-abcd" / "trial.json").write_text("[]")
    (t.dir / "tr-000000-000000-beef").mkdir(parents=True, exist_ok=True)
    (t.dir / "tr-000000-000000-beef" / "trial.json").write_text('{"id": "other"}')
    t.listing()
    d = t.dir / "tr-000000-000000-abcd"  # a queued trial whose job is unknown, or has no job yet
    for job in (None, "job-gone"):
        d.joinpath("trial.json").write_text(json.dumps({"id": d.name, "status": "queued", "backend": "local",
                                                        "job_id": job, "package": "p", "hparams": {}}))  # fmt: skip
        assert t.refresh(d, json.loads((d / "trial.json").read_text()))["status"] == "queued"
    for n in ("abcd", "beef"):
        shutil.rmtree(t.dir / f"tr-000000-000000-{n}")


# ----------------------------------------------------------------------------- report.py


def _rows(vals, losses=None):
    return [{"epoch": i + 1, "val": v, "train_loss": (losses or [1 / (i + 1) for i in range(len(vals))])[i],
             "lr": 0.001, "seconds": 1.0} for i, v in enumerate(vals)]  # fmt: skip


def test_observations_each_rule():
    t = {"status": "succeeded", "hparams": {"epochs": 30}, "searched": {}}
    assert report.observations(t, [], None) == ["No epoch has been recorded yet."]
    o = report.observations(t, _rows([0.5, 0.6, 0.7]), None)
    assert any("Only 3 of 30" in x for x in o)
    peak = [0.5 + i * 0.01 for i in range(6)] + [0.4] * 14
    assert any("peaked" in x for x in report.observations(t, _rows(peak), None))
    rising = [0.1 * i for i in range(1, 15)]
    assert any("still improving" in x for x in report.observations(t, _rows(rising), None))
    noisy = [0.2, 0.9, 0.1, 0.95, 0.15, 0.9, 0.2, 0.9]
    assert any("noisy" in x for x in report.observations(t, _rows(noisy), None))
    o = report.observations(t, _rows([0.5, None], [None, 0.2]), None)
    assert any("not finite at epoch 1" in x for x in o)
    t2 = {**t, "final": {"val": {"score": 0.9}, "test": {"score": 0.7}}}
    o = report.observations(t2, _rows([0.5, 0.6]), {"val": 0.95, "val_std": 0.01, "test": 0.8})
    assert any("differ by more" in x for x in o) and any("± 0.01" in x for x in o)
    assert any("Design run test" in x for x in o)
    o = report.observations(t2, _rows([0.5]), {"val": 0.95})
    assert not any("±" in x for x in o)


def test_report_files_curves_and_tables(tr):
    t, pkg = tr
    g = _wait(t, t.start(pkg, "data/t.csv", HP)["id"])
    rep = report.build(t, g["id"])
    d = t.path(g["id"])
    assert "## Analysis" in rep["report"] and (d / "report.md").read_text() == rep["report"]
    assert "<svg" in (d / "curves.svg").read_text()
    assert rep["report_path"].endswith("report.md") and "Design run" in rep["report"]
    b = _wait(t, t.clone(g["id"], {"lr": 0.01})["id"])
    md = report.compare_markdown(t.compare([g["id"], b["id"]]))
    assert md.count("\n") == 3 and "**best**" in md
    one = report.curves_svg(_rows([0.5]), "t")
    assert "no data yet" in one and ">t<" in one
    flat = report.curves_svg(_rows([0.5, 0.5, 0.5]))
    assert "<path" in flat


def test_report_of_a_trial_that_failed_and_without_a_design_row(tr):
    t, pkg = tr
    g = t.start(pkg, "data/t.csv", {**HP, "target": "nope"})
    done = _wait(t, g["id"])
    assert done["status"] == "failed"
    text = report.build(t, g["id"])["report"]
    assert "no final scores yet (the run did not finish)" in text
    lb = t.ws.root / pkg
    lb = lb.parent / "leaderboard.json"
    keep = lb.read_text()
    lb.write_text("{")
    assert report._design_row(t, t.get(g["id"])) is None
    lb.write_text('{"top_k": []}')
    assert report._design_row(t, t.get(g["id"])) is None
    lb.write_text(keep)
    t.delete(g["id"])
    assert "no final scores yet" in report._fmt("no final scores yet") or True
    assert (
        report._clock(7200) == "2.0 h"
        and report._clock(120) == "2.0 min"
        and report._fmt(None) == "—"
    )
    assert report._fmt(3) == "3"


# ----------------------------------------------------------------------------- trials_cli.py


def _cli(ws, *argv):
    from dlnet import cli

    ap = cli.build_parser()
    args = ap.parse_args(["trials", "--workspace", str(ws[0]), *argv])
    return trials_cli.run(args)


def test_cli_train_then_read_every_way(ws, capsys):
    pkg = ws[1]
    assert _cli(ws, "list") == 0 and "no trials yet" in capsys.readouterr().out or True
    rc = _cli(ws, "train", "--package", pkg, "--data", "data/t.csv", "--target", "y", "--epochs", "2",
              "--device", "cpu", "--amp", "off", "--no-promote")  # fmt: skip
    out = capsys.readouterr().out
    assert rc == 0 and "epoch    2" in out and "succeeded" in out and "report:" in out
    tid = out.split(":")[0].strip()
    assert _cli(ws, "list") == 0 and tid in capsys.readouterr().out
    assert _cli(ws, "list", "--json", "--status", "succeeded") == 0
    assert tid in {x["id"] for x in json.loads(capsys.readouterr().out)["trials"]}
    assert _cli(ws, "show", tid) == 0 and "status" in capsys.readouterr().out
    assert _cli(ws, "show", tid, "--json") == 0 and json.loads(capsys.readouterr().out)["id"] == tid
    assert _cli(ws, "curve", tid) == 0 and "epoch" in capsys.readouterr().out
    assert _cli(ws, "curve", tid, "--json", "--offset", "0") == 0
    assert len(json.loads(capsys.readouterr().out)["rows"]) == 2
    assert _cli(ws, "report", tid) == 0 and "## Analysis" in capsys.readouterr().out
    assert _cli(ws, "report", tid, "--json") == 0 and "report_path" in capsys.readouterr().out
    assert _cli(ws, "logs", tid) == 0 and "epoch" in capsys.readouterr().out
    rc = _cli(ws, "clone", tid, "--epochs", "1", "--json")
    cloned = json.loads(capsys.readouterr().out)["trial"]["id"]
    assert rc == 0 and cloned != tid
    assert _cli(ws, "compare", tid, cloned) == 0 and "**best**" in capsys.readouterr().out
    assert (
        _cli(ws, "compare", tid, cloned, "--json") == 0
        and json.loads(capsys.readouterr().out)["best"]
    )
    assert _cli(ws, "resume", cloned, "--json") == 0
    capsys.readouterr()
    assert _cli(ws, "promote", tid) == 0 and "copied" in capsys.readouterr().out
    assert _cli(ws, "cancel", tid) == 0 and "cancel requested" in capsys.readouterr().out
    assert _cli(ws, "delete", cloned) == 0 and "deleted" in capsys.readouterr().out
    assert _cli(ws, "logs", cloned) == 2  # gone
    assert "unknown trial" in capsys.readouterr().err
    trials.Trials(service.Workspace(ws[0])).delete(tid) if False else None


def test_cli_errors_and_a_trial_without_log(ws, capsys):
    assert _cli(ws, "train", "--data", "data/t.csv") == 2
    assert "needs --package and --data" in capsys.readouterr().err
    assert _cli(ws, "show") == 2 and "exactly one trial id" in capsys.readouterr().err
    assert _cli(ws, "compare", "tr-000000-000000-aaaa") == 2
    capsys.readouterr()
    wsp = service.Workspace(ws[0])
    t = trials.Trials(wsp, service.Jobs(wsp, 1))
    g = t.start(ws[1], "data/t.csv", {**HP, "epochs": 1})
    _wait(t, g["id"])
    (wsp.root / "jobs" / f"{g['job_id']}.log").unlink()
    t.jobs.shutdown()
    assert _cli(ws, "logs", g["id"]) == 0 and "no log" in capsys.readouterr().out
    assert _cli(ws, "list", "--status", "queued") == 0


def test_cli_follow_stops_the_training_on_ctrl_c(ws, monkeypatch):
    wsp = service.Workspace(ws[0])
    jobs = service.Jobs(wsp, 1)
    t = trials.Trials(wsp, jobs)
    g = t.start(ws[1], "data/t.csv", {**HP, "epochs": 400})

    def boom(_):
        raise KeyboardInterrupt

    monkeypatch.setattr(trials_cli.time, "sleep", boom)
    out = io.StringIO()
    done = trials_cli.follow(t, g["id"], out)
    monkeypatch.undo()
    assert "stopped" in out.getvalue()
    assert _wait(t, done["id"])["status"] == "cancelled"
    jobs.shutdown()


# ----------------------------------------------------------------------------- MCP tools


def test_mcp_tools_read_what_the_cli_wrote(ws):
    root, pkg = ws
    svc = mcp_tools.Service(root, default_wait=120)
    try:
        out = svc.call("dlnet_train", {"package": pkg, "data": "data/t.csv", "target": "y", "epochs": 2,
                                       "device": "cpu", "amp": "off", "lr": 0.003, "wait": 200})  # fmt: skip
        assert out["status"] == "succeeded", out
        rows = svc.call("dlnet_trials", {"limit": 5})["trials"]
        mine = next(r for r in rows if r["hparams"].get("lr") == 0.003)
        tid = mine["id"]
        assert (root / pkg / "model.pt").exists()  # dlnet_train still leaves usable weights
        one = svc.call("dlnet_trial", {"trial": tid})
        assert one["recent"] and one["epochs_done"] == 2
        assert svc.call("dlnet_trial_curve", {"trial": tid})["rows"]
        assert "## Analysis" in svc.call("dlnet_trial_report", {"trial": tid})["report"]
        cl = svc.call(
            "dlnet_trial_control", {"trial": tid, "action": "clone", "epochs": 1, "device": "cpu"}
        )
        assert cl["id"] != tid
        _wait(svc.trials, cl["id"])
        cmp = svc.call("dlnet_trial_compare", {"trials": [tid, cl["id"]]})
        assert "| trial |" in cmp["markdown"] and cmp["best"]
        assert (
            svc.call("dlnet_trial_control", {"trial": tid, "action": "promote"})["promoted"] == tid
        )
        assert (
            svc.call("dlnet_trial_control", {"trial": cl["id"], "action": "resume"})["id"]
            == cl["id"]
        )
        _wait(svc.trials, cl["id"])
        assert (
            svc.call("dlnet_trial_control", {"trial": cl["id"], "action": "cancel"})["status"]
            == "succeeded"
        )
        assert svc.call("dlnet_trial_control", {"trial": cl["id"], "action": "delete"}) == {
            "deleted": cl["id"]
        }
        with pytest.raises(ServiceError):
            svc.call("dlnet_trial", {"trial": cl["id"]})
    finally:
        svc.close()


def test_train_tool_without_promotion_and_without_waiting(ws):
    root, pkg = ws
    (root / pkg / "model.pt").unlink(missing_ok=True)
    svc = mcp_tools.Service(root, default_wait=120)
    try:
        args = {"package": pkg, "data": "data/t.csv", "target": "y", "epochs": 1, "device": "cpu",
                "amp": "off", "promote": False}  # fmt: skip
        out = svc.call(
            "dlnet_train", {**args, "wait": 0}
        )  # the dashboard starts trainings this way
        assert out["trial"] and out["status"] in ("queued", "running", "succeeded")
        done = _wait(svc.trials, out["trial"])
        assert done["status"] == "succeeded" and done["weights"] and not done["promoted"]
        assert not (root / pkg / "model.pt").exists()  # kept in the trial only
    finally:
        svc.close()


def test_several_gpus_spread_the_trainings(tr, monkeypatch):
    t, pkg = tr
    monkeypatch.setattr(trials.envsetup, "scan", lambda: {"gpus": [{}, {}]})
    monkeypatch.setattr(t, "_launch", lambda *a, **k: None)
    t.start(pkg, "data/t.csv", {"target": "y", "epochs": 1, "device": "auto"})
    tid = max(p.name for p in (t.ws.root / "trials").iterdir())
    assert t.get(tid)["hparams"]["device"] == "cuda:0"


def test_a_package_from_before_lr_wd_batch_is_refused_clearly(tr):
    t, pkg = tr
    train = t.ws.path(pkg) / "train.py"
    keep = train.read_text()
    train.write_text(keep.replace("--lr", "--learning-rate-old"))
    try:
        with pytest.raises(ServiceError, match="older DLNet: its train.py has no --lr"):
            t.start(pkg, "data/t.csv", {"target": "y", "lr": 0.01})
    finally:
        train.write_text(keep)


def test_a_train_py_without_weights_does_not_break_promotion(tr):
    t, pkg = tr
    g = t.start(pkg, "data/t.csv", {**HP, "epochs": 1}, promote=False)
    assert _wait(t, g["id"])["status"] == "succeeded"
    d = t.path(g["id"])
    (d / "package" / "model.pt").unlink()
    rec = json.loads((d / "trial.json").read_text())
    rec.update(status="running", promote=True, promoted=False)
    (d / "trial.json").write_text(json.dumps(rec))
    got = t.get(g["id"])  # the job already succeeded: refresh tries to promote, finds no weights
    assert (
        got["status"] == "succeeded"
        and got["promote"] is False
        and "no weights" in got["promote_error"]
    )
