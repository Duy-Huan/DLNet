"""v2.3 GPU scan and PyTorch auto-setup (dlnet/envsetup.py, env_cli.py): every outside program is faked."""

from __future__ import annotations

import json
import sys

import pytest

from dlnet import env_cli, envsetup, mcp_tools, trials, ui_server

SMI_LIST = "0, NVIDIA RTX 4090, 24564, 570.86\n1, NVIDIA RTX 4090, 24564, 570.86\n"
SMI_TEXT = "| NVIDIA-SMI 570.86   Driver Version: 570.86   CUDA Version: 12.8 |"


class Fake:
    """Stands for nvidia-smi, rocminfo, pip and the python that probes torch."""

    def __init__(self, smi=True, cuda="12.8", rocm=False, probe=None, pip=0, dry=0, matmul="1.0"):
        self.smi, self.cuda, self.rocm, self.pip, self.dry, self.matmul = (
            smi,
            cuda,
            rocm,
            pip,
            dry,
            matmul,
        )
        self.probe = probe if probe is not None else {"version": "2.15.0+cpu", "cuda_build": None, "hip_build": None,
                                                      "available": False, "devices": [], "mps": False}  # fmt: skip
        self.calls = []

    def __call__(self, cmd, timeout=30, env=None):
        self.calls.append(cmd)
        if cmd[0] == "nvidia-smi":
            if not self.smi:
                return 127, ""
            if len(cmd) > 1:
                return 0, SMI_LIST
            return 0, SMI_TEXT.replace("12.8", self.cuda)
        if cmd[0] == "rocminfo":
            return (0, "Name: gfx1100\nName: gfx1100\n") if self.rocm else (127, "")
        if "pip" in cmd:
            return (self.dry if "--dry-run" in cmd else self.pip), "pip said no" if (
                self.dry or self.pip
            ) else "ok"
        if cmd[1] == "-c" and "import json,torch" in cmd[2]:
            return (
                (0, "noise\n" + json.dumps(self.probe))
                if "error" not in self.probe
                else (1, "ImportError")
            )
        return (0, self.matmul)


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("DLNET_ENV_DIR", str(tmp_path / "env"))
    monkeypatch.delenv("DLNET_CONTAINER", raising=False)
    monkeypatch.setattr(envsetup, "torch_version", lambda: "2.15.0")
    monkeypatch.setattr(envsetup, "scan_mps", lambda: False)
    return tmp_path / "env"


def _fake(monkeypatch, **kw):
    f = Fake(**kw)
    monkeypatch.setattr(envsetup, "_run", f)
    return f


def test_run_wraps_missing_programs_timeouts_and_output():
    assert envsetup._run(["definitely-not-a-program-dlnet"]) == (127, "")
    code, out = envsetup._run(
        [sys.executable, "-c", "print('a'); import sys; print('b', file=sys.stderr)"]
    )
    assert code == 0 and "a" in out and "b" in out
    code, out = envsetup._run([sys.executable, "-c", "import time; time.sleep(5)"], timeout=0.2)
    assert code == 124 and "timed out" in out


def test_env_dir_activate_and_child_env(tmp_path, monkeypatch):
    monkeypatch.delenv("DLNET_ENV_DIR", raising=False)
    monkeypatch.delenv("DLNET_CONTAINER", raising=False)
    assert envsetup.env_dir().parts[-2:] == (".dlnet", "env")
    monkeypatch.setenv("DLNET_CONTAINER", "1")
    assert str(envsetup.env_dir()) == "/workspace/.env"
    monkeypatch.setenv("DLNET_ENV_DIR", str(tmp_path / "e"))
    d = envsetup.env_dir()
    assert d == tmp_path / "e"
    assert envsetup.activate() is False and envsetup.child_env() == {}  # nothing installed yet
    d.mkdir()
    (d / envsetup.MARKER).write_text("{}")
    monkeypatch.setattr(sys, "path", list(sys.path))
    assert envsetup.activate() is True and sys.path[0] == str(d)
    assert envsetup.activate() is False  # once
    monkeypatch.setenv("PYTHONPATH", "/x")
    assert envsetup.child_env()["PYTHONPATH"].split(":")[0] == str(d) and envsetup.child_env()[
        "PYTHONPATH"
    ].endswith("/x")
    monkeypatch.delenv("PYTHONPATH")
    assert envsetup.child_env() == {"PYTHONPATH": str(d)}


def test_scan_finds_nvidia_rocm_mps_or_nothing(home, monkeypatch):
    _fake(monkeypatch)
    sc = envsetup.scan()
    assert sc["kind"] == "cuda" and len(sc["gpus"]) == 2 and sc["cuda_max"] == 12.8
    assert sc["gpus"][0] == {
        "index": 0,
        "name": "NVIDIA RTX 4090",
        "memory_mb": 24564,
        "driver": "570.86",
    }
    assert envsetup.gpu_summary(sc) == sc["gpus"]
    _fake(monkeypatch, smi=False, rocm=True)
    assert envsetup.scan()["kind"] == "rocm"
    _fake(monkeypatch, smi=False)
    monkeypatch.setattr(envsetup, "scan_mps", lambda: True)
    assert envsetup.scan()["kind"] == "mps"
    monkeypatch.setattr(envsetup, "scan_mps", lambda: False)
    sc = envsetup.scan()
    assert sc["kind"] == "cpu" and sc["gpus"] == [] and sc["nvidia_error"] is None
    monkeypatch.setattr(
        envsetup, "_run", lambda cmd, timeout=30, env=None: (9, "driver/library version mismatch")
    )
    assert "mismatch" in envsetup.scan_nvidia()["error"]
    monkeypatch.setattr(
        envsetup, "_run", lambda cmd, timeout=30, env=None: (0, "0, GPU, [N/A], 1\nnoise\n")
    )
    assert envsetup.scan_nvidia()["gpus"][0]["memory_mb"] is None
    assert envsetup.scan_nvidia()["cuda_max"] is None


def test_scan_mps_and_torch_version(monkeypatch):
    monkeypatch.undo()
    monkeypatch.setattr(envsetup.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(envsetup.platform, "machine", lambda: "arm64")
    assert envsetup.scan_mps() is True
    monkeypatch.setattr(envsetup.platform, "machine", lambda: "x86_64")
    assert envsetup.scan_mps() is False
    assert envsetup.torch_version().count(".") == 2 and "+" not in envsetup.torch_version()

    def gone(_):
        raise envsetup.metadata.PackageNotFoundError

    monkeypatch.setattr(envsetup.metadata, "version", gone)
    assert envsetup.torch_version() is None


def test_plan_picks_the_wheel_for_the_driver(home, monkeypatch):
    _fake(monkeypatch, cuda="12.8")
    p = envsetup.plan()
    assert (
        p["wheel"] == "cu128"
        and p["index"].endswith("/whl/cu128")
        and p["gpu_wheel"]
        and p["torch"] == "2.15.0"
    )
    _fake(monkeypatch, cuda="12.7")
    assert envsetup.plan()["wheel"] == "cu126"
    _fake(monkeypatch, cuda="11.8")
    old = envsetup.plan()
    assert old["wheel"] == "cpu" and "update the driver" in old["reason"] and not old["gpu_wheel"]
    _fake(monkeypatch, smi=False, rocm=True)
    assert envsetup.plan()["wheel"] == "rocm6.4"
    _fake(monkeypatch, smi=False)
    assert envsetup.plan()["reason"] == "no GPU found"
    monkeypatch.setattr(envsetup, "scan_mps", lambda: True)
    mac = envsetup.plan()
    assert mac["index"] is None and "MPS" in mac["reason"]
    forced = envsetup.plan(wheel="cu126", index_url="https://mirror/whl/cu126")
    assert (
        forced["wheel"] == "cu126"
        and forced["index"] == "https://mirror/whl/cu126"
        and "--wheel" in forced["reason"]
    )
    with pytest.raises(envsetup.EnvError, match="unknown wheel"):
        envsetup.plan(wheel="cu999")


def test_probe_and_build_names(home, monkeypatch):
    _fake(monkeypatch, probe={"version": "2.15.0+cu128", "cuda_build": "12.8", "hip_build": None, "available": True,
                              "devices": ["RTX"], "mps": False})  # fmt: skip
    pr = envsetup.probe_torch()
    assert envsetup.current_build(pr) == "cu128" and envsetup.satisfied({"gpu_wheel": True}, pr)
    assert envsetup.satisfied({"gpu_wheel": False}, {"available": False})
    assert envsetup.current_build({"hip_build": "6.4.43482"}) == "rocm6.4"
    assert envsetup.current_build({}) == "cpu"
    home.mkdir()
    (home / envsetup.MARKER).write_text("{}")
    assert envsetup.probe_torch(home)["version"].startswith("2.15")  # with the env folder first
    bad = _fake(monkeypatch, probe={"error": 1})
    err = envsetup.probe_torch()
    assert "ImportError" in err["error"] and envsetup.current_build(err) is None
    assert not envsetup.satisfied({"gpu_wheel": False}, err)
    monkeypatch.setattr(envsetup, "_run", lambda cmd, timeout=30, env=None: (0, "not json"))
    assert "error" in envsetup.probe_torch() and bad


def test_pip_command(home):
    pl = {"torch": "2.15.0", "index": "https://x/whl/cu128"}
    cmd = envsetup.pip_cmd(pl, home, dry_run=True)
    assert (
        "torch==2.15.0" in cmd and "--dry-run" in cmd and "--index-url" in cmd and str(home) in cmd
    )
    assert "--index-url" not in envsetup.pip_cmd({"torch": "2.15.0", "index": None}, home)


def test_setup_dry_run_skip_and_refusals(home, monkeypatch):
    f = _fake(monkeypatch)
    msgs = []
    out = envsetup.setup(dry_run=True, log=msgs.append)
    assert out["command"][:3] == [sys.executable, "-m", "pip"] and any(
        "would run" in m for m in msgs
    )
    assert not any(
        "pip" in c for c in f.calls if c[0] == sys.executable and "-m" in c
    )  # nothing was run
    cpu = _fake(monkeypatch, smi=False)
    assert "no GPU wheel" in envsetup.setup(auto=True, log=lambda m: None)["skipped"] and cpu
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    with pytest.raises(envsetup.EnvError, match="no pip"):
        envsetup.setup(log=lambda m: None)
    monkeypatch.delattr(sys, "frozen")
    monkeypatch.setattr(envsetup, "torch_version", lambda: None)
    with pytest.raises(envsetup.EnvError, match="not installed"):
        envsetup.setup(log=lambda m: None)


def test_setup_installs_verifies_and_reports(home, monkeypatch):
    on_gpu = {"version": "2.15.0+cu128", "cuda_build": "12.8", "hip_build": None, "available": True,
              "devices": ["RTX 4090"], "mps": False}  # fmt: skip
    _fake(monkeypatch, probe=on_gpu)
    out = envsetup.setup(log=lambda m: None)  # torch already uses the GPU
    assert out["skipped"].startswith("torch 2.15.0+cu128") and not out["installed"]


def test_setup_failure_modes(home, monkeypatch):
    cpu = {
        "version": "2.15.0+cpu",
        "cuda_build": None,
        "hip_build": None,
        "available": False,
        "devices": [],
        "mps": False,
    }
    _fake(monkeypatch, probe=cpu, dry=1)
    with pytest.raises(envsetup.EnvError, match="does not offer torch==2.15.0"):
        envsetup.setup(log=lambda m: None)
    _fake(monkeypatch, probe=cpu, pip=1)
    with pytest.raises(envsetup.EnvError, match="pip failed"):
        envsetup.setup(check=False, log=lambda m: None)
    _fake(monkeypatch, probe=cpu)
    with pytest.raises(envsetup.EnvError, match="does not see the device"):
        envsetup.setup(log=lambda m: None)
    assert (home / envsetup.MARKER).exists()  # the install happened and is recorded


def test_setup_success_on_gpu_and_matmul_check(home, monkeypatch):
    state = {"n": 0}
    gpu = {
        "version": "2.15.0+cu128",
        "cuda_build": "12.8",
        "hip_build": None,
        "available": True,
        "devices": ["RTX"],
        "mps": False,
    }
    cpu = {**gpu, "version": "2.15.0+cpu", "cuda_build": None, "available": False, "devices": []}
    f = Fake(probe=cpu)

    def run(cmd, timeout=30, env=None):
        if cmd[0] == sys.executable and cmd[1] == "-c" and "import json,torch" in cmd[2]:
            state["n"] += 1
            f.probe = cpu if state["n"] == 1 else gpu  # before the install, then after
        return f(cmd, timeout, env)

    monkeypatch.setattr(envsetup, "_run", run)
    out = envsetup.setup(log=lambda m: None)
    assert out["installed"] and out["verified"] is True and out["after"]["available"]
    marker = json.loads((home / envsetup.MARKER).read_text())
    assert marker["wheel"] == "cu128" and marker["gpus"] == ["NVIDIA RTX 4090", "NVIDIA RTX 4090"]
    f.matmul = "nan"
    assert envsetup._matmul(home) is False
    st = envsetup.status()
    assert st["marker"]["wheel"] == "cu128" and st["ready"] and st["build"] == "cu128"


def test_status_without_a_marker(home, monkeypatch):
    _fake(monkeypatch, smi=False)
    st = envsetup.status()
    assert st["marker"] is None and st["ready"] and st["build"] == "cpu"


def test_pick_gpu_balances_trainings():
    assert envsetup.pick_gpu([], 1) is None and envsetup.pick_gpu([], 0) is None
    assert envsetup.pick_gpu([], 2) == "cuda:0"
    assert envsetup.pick_gpu(["cuda:0"], 2) == "cuda:1"
    assert envsetup.pick_gpu(["cuda:0", "cuda:1", "cuda:1", None], 2) == "cuda:0"


# ----------------------------------------------------------------------------- CLI, MCP, trials, dashboard


def _cli(*argv):
    from dlnet import cli

    return env_cli.run(cli.build_parser().parse_args(["env", *argv]))


def test_env_cli_every_action(home, monkeypatch, capsys):
    _fake(monkeypatch)
    assert (
        _cli("scan") == 0
        and "gpu 0: NVIDIA RTX 4090, 24564 MB, driver 570.86" in capsys.readouterr().out
    )
    assert "CUDA up to 12.8" in envsetup_text(capsys, "scan")
    assert _cli("plan") == 0 and "wheel cu128" in capsys.readouterr().out
    assert (
        _cli("plan", "--wheel", "cpu", "--json") == 0
        and json.loads(capsys.readouterr().out)["wheel"] == "cpu"
    )
    assert _cli("setup", "--dry-run") == 0 and "would run" in capsys.readouterr().out
    assert _cli("setup", "--dry-run", "--json") == 0
    cap = capsys.readouterr()
    assert (
        json.loads(cap.out)["dry_run"] and "would run" in cap.err
    )  # progress on stderr keeps stdout JSON
    assert _cli("status") == 0 and "ready:" in capsys.readouterr().out
    assert (
        _cli("status", "--json") == 0
        and json.loads(capsys.readouterr().out)["plan"]["wheel"] == "cu128"
    )
    _fake(monkeypatch, smi=False)
    assert _cli("setup", "--auto") == 0 and "nothing to do" in capsys.readouterr().out
    assert _cli("setup", "--auto", "--json") == 0 and json.loads(capsys.readouterr().out)["skipped"]
    assert _cli("scan") == 0 and "torch 2.15.0: cpu" in capsys.readouterr().out
    f = Fake(smi=True, dry=1)
    f.probe = {
        "version": "2.15.0+cpu",
        "cuda_build": None,
        "hip_build": None,
        "available": False,
        "devices": [],
        "mps": False,
    }
    monkeypatch.setattr(envsetup, "_run", f)
    assert _cli("setup") == 2 and "dlnet env:" in capsys.readouterr().err
    _fake(monkeypatch, cuda="11.0", probe={"error": 1})
    assert _cli("status") == 0 and "ready: no" in capsys.readouterr().out


def envsetup_text(capsys, act):
    _cli(act)
    return capsys.readouterr().out


def test_nvidia_error_is_shown(home, monkeypatch, capsys):
    monkeypatch.setattr(
        envsetup, "_run", lambda cmd, timeout=30, env=None: (9, "NVIDIA-SMI has failed")
    )
    assert _cli("scan") == 0 and "nvidia-smi: NVIDIA-SMI has failed" in capsys.readouterr().out


def test_mcp_tools_report_the_machine(home, monkeypatch, tmp_path):
    _fake(monkeypatch)
    svc = mcp_tools.Service(tmp_path / "ws", default_wait=30)
    try:
        assert svc.call("dlnet_env", {"action": "scan"})["kind"] == "cuda"
        assert svc.call("dlnet_env", {"action": "plan"})["wheel"] == "cu128"
        assert svc.call("dlnet_env", {})["plan"]["wheel"] == "cu128"
        assert len(svc.call("dlnet_info", {})["gpus"]) == 2
    finally:
        svc.close()


def test_new_trials_spread_over_the_gpus(home, monkeypatch, tmp_path):
    from dlnet import service

    _fake(monkeypatch)
    ws = service.Workspace(tmp_path / "w")
    jobs = service.Jobs(ws, 1)
    t = trials.Trials(ws, jobs)
    seen = []
    monkeypatch.setattr(t, "listing", lambda limit, status=None, package=None: [{"hparams": {"device": "cuda:0"}}] if status == "running" else [])  # fmt: skip

    class Stop(Exception):
        pass

    def launch(d, tr, resume=False):
        seen.append(tr["hparams"].get("device"))
        raise Stop

    monkeypatch.setattr(t, "_launch", launch)
    pkg = ws.root / "runs" / "r" / "top1_x"
    pkg.mkdir(parents=True)
    (pkg / "config.yaml").write_text("{}")
    (pkg / "train.py").write_text("")
    (ws.root / "data").mkdir(exist_ok=True)
    (ws.root / "data" / "d.csv").write_text("a\n1\n")
    with pytest.raises(Stop):
        t.start("runs/r/top1_x", "data/d.csv", {"device": "auto"})
    with pytest.raises(Stop):
        t.start("runs/r/top1_x", "data/d.csv", {"device": "cpu"})
    assert seen == ["cuda:1", "cpu"]  # the busy GPU 0 is avoided; an explicit cpu is left alone
    jobs.shutdown()


def test_container_starts_the_matching_torch_once(home, monkeypatch, tmp_path):
    from dlnet import service

    ws = service.Workspace(tmp_path / "w")

    class App:
        def command(self, name, values):
            self.called = (name, values)
            return {"job_id": "job-1"}

    app = App()
    monkeypatch.setattr(ui_server.os.environ, "get", ui_server.os.environ.get)  # real environ
    assert ui_server.auto_env(app) is None  # not a container
    monkeypatch.setenv("DLNET_CONTAINER", "1")
    monkeypatch.setenv("DLNET_ENV_DIR", str(home))
    monkeypatch.setenv("DLNET_AUTO_ENV", "0")
    assert ui_server.auto_env(app) is None  # switched off
    monkeypatch.delenv("DLNET_AUTO_ENV")
    _fake(monkeypatch, smi=False)
    assert ui_server.auto_env(app) is None  # no GPU
    _fake(monkeypatch)
    assert ui_server.auto_env(app) == "job-1" and app.called == (
        "env",
        {"action": "setup", "auto": True},
    )
    home.mkdir()
    (home / envsetup.MARKER).write_text("{}")
    app.called = None
    assert ui_server.auto_env(app) is None and app.called is None  # done once; the volume keeps it
    assert ws
