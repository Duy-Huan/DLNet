"""The machine's accelerators and the PyTorch build that fits them: `dlnet env scan | plan | setup | status`.

The container image carries a small CPU PyTorch. On a machine with a GPU, `setup` looks at what the
host really has (nvidia-smi: GPU names, memory, driver, the highest CUDA the driver runs; ROCm;
Apple MPS), picks the matching wheel index (cpu | cu126 | cu128 | rocm), checks that the index has the
version DLNet runs, installs it into a folder of its own (`DLNET_ENV_DIR`, in the container
`/workspace/.env`, a volume, so it survives a restart) and runs a matrix product on the device to
prove it works. Every DLNet process, and every training it starts, puts that folder first on
`sys.path` / `PYTHONPATH`; nothing in the image is modified, and deleting the folder goes back to CPU.

Nothing here needs a GPU to be tested: every outside program (nvidia-smi, rocminfo, pip, python) goes
through `_run`, which the tests replace with fakes.
"""

from __future__ import annotations

import contextlib
import json
import os
import platform
import re
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path

MARKER = "dlnet-env.json"
PYTORCH_INDEX = "https://download.pytorch.org/whl/"
# CUDA wheel tags, newest first: (the CUDA version a driver must support, the tag)
CUDA_TAGS = ((12.8, "cu128"), (12.6, "cu126"))
ROCM_TAG = "rocm6.4"
WHEELS = ("auto", "cpu", "cu128", "cu126", "rocm6.4")


class EnvError(Exception):
    """A setup step failed; the message says which and what to do."""


def _run(cmd: list[str], timeout: float = 30, env: dict | None = None) -> tuple[int, str]:
    """(exit code, stdout + stderr); (127, '') when the program does not exist."""
    try:
        p = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout, env=env, check=False
        )
    except FileNotFoundError:
        return 127, ""
    except subprocess.TimeoutExpired:
        return 124, f"timed out after {timeout:.0f} s: {' '.join(cmd[:3])}"
    return p.returncode, (p.stdout or "") + (p.stderr or "")


def env_dir() -> Path:
    """Where the torch build for this machine lives (DLNET_ENV_DIR; the container: /workspace/.env)."""
    given = os.environ.get("DLNET_ENV_DIR")
    if given:
        return Path(given).expanduser()
    if os.environ.get("DLNET_CONTAINER"):
        return Path("/workspace/.env")
    return Path.home() / ".dlnet" / "env"


def activate() -> bool:
    """Put the env folder first on sys.path (called when `dlnet` is imported, before torch is)."""
    d = env_dir()
    if (d / MARKER).exists() and str(d) not in sys.path:
        sys.path.insert(0, str(d))
        return True
    return False


def child_env() -> dict:
    """PYTHONPATH for the training and prediction processes DLNet starts, so they use the same torch."""
    d = env_dir()
    if not (d / MARKER).exists():
        return {}
    old = os.environ.get("PYTHONPATH")
    return {"PYTHONPATH": str(d) + (os.pathsep + old if old else "")}


# ----------------------------------------------------------------------------- scanning


def scan_nvidia() -> dict:
    """GPUs from nvidia-smi: [{index, name, memory_mb, driver}] and the highest CUDA the driver runs."""
    code, out = _run(["nvidia-smi", "--query-gpu=index,name,memory.total,driver_version",
                      "--format=csv,noheader,nounits"])  # fmt: skip
    if code != 0:
        return {"gpus": [], "cuda_max": None, "error": None if code == 127 else out.strip()[:200]}
    gpus = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 4 and parts[0].isdigit():
            gpus.append({"index": int(parts[0]), "name": parts[1],
                         "memory_mb": int(float(parts[2])) if re.match(r"^[\d.]+$", parts[2]) else None,
                         "driver": parts[3]})  # fmt: skip
    _, text = _run(["nvidia-smi"])
    m = re.search(r"CUDA Version:\s*(\d+\.\d+)", text)
    return {"gpus": gpus, "cuda_max": float(m.group(1)) if m else None, "error": None}


def scan_rocm() -> dict:
    code, out = _run(["rocminfo"])
    names = sorted(set(re.findall(r"Name:\s+(gfx\w+)", out))) if code == 0 else []
    return {"gpus": [{"index": i, "name": n} for i, n in enumerate(names)]}


def scan_mps() -> bool:
    return platform.system() == "Darwin" and platform.machine() == "arm64"


def torch_version() -> str | None:
    """The version of torch that would be imported, without importing it (without the +cu tag)."""
    with contextlib.suppress(metadata.PackageNotFoundError):
        return metadata.version("torch").split("+")[0]
    return None


def scan() -> dict:
    nv, rc = scan_nvidia(), scan_rocm()
    kind = "cuda" if nv["gpus"] else "rocm" if rc["gpus"] else "mps" if scan_mps() else "cpu"
    return {"os": platform.system(), "arch": platform.machine(), "python": platform.python_version(),
            "kind": kind, "gpus": nv["gpus"] or rc["gpus"], "cuda_max": nv["cuda_max"],
            "nvidia_error": nv["error"], "mps": scan_mps(), "torch": torch_version(),
            "env_dir": str(env_dir())}  # fmt: skip


def probe_torch(extra_path: Path | None = None) -> dict:
    """What a fresh Python with the env folder first really gets from torch: version, CUDA build, device."""
    code = ("import json,torch;d=torch.cuda.is_available();"
            "print(json.dumps({'version':torch.__version__,'cuda_build':torch.version.cuda,'hip_build':getattr(torch.version,'hip',None),"
            "'available':d,'devices':[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],"
            "'mps':bool(getattr(torch.backends,'mps',None) and torch.backends.mps.is_available())}))")  # fmt: skip
    env = dict(os.environ)
    d = extra_path or env_dir()
    if (d / MARKER).exists() or extra_path:
        env["PYTHONPATH"] = str(d) + (
            os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
        )
    c, out = _run([sys.executable, "-c", code], timeout=180, env=env)
    if c != 0:
        return {"error": out.strip()[-300:] or "torch could not be imported"}
    try:
        return json.loads(out.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return {"error": out.strip()[-300:]}


# ----------------------------------------------------------------------------- planning


def plan(sc: dict | None = None, wheel: str = "auto", index_url: str | None = None) -> dict:
    """Which wheel to install for this machine, and why."""
    sc = sc or scan()
    pin = sc.get("torch") or torch_version()
    if wheel not in WHEELS:
        raise EnvError(f"unknown wheel {wheel!r}: one of {', '.join(WHEELS)}")
    reason = None
    if wheel == "auto":
        if sc["kind"] == "cuda":
            cm = sc.get("cuda_max")
            pick = next((tag for need, tag in CUDA_TAGS if cm is not None and cm >= need), None)
            if pick:
                wheel, reason = pick, f"NVIDIA driver runs CUDA {cm}: wheel {pick}"
            else:
                wheel = "cpu"
                reason = (f"NVIDIA driver {sc['gpus'][0].get('driver')} runs CUDA {cm}, older than "
                          f"{CUDA_TAGS[-1][0]}: update the driver to use the GPU; CPU wheel for now")  # fmt: skip
        elif sc["kind"] == "rocm":
            wheel, reason = ROCM_TAG, "AMD ROCm GPU found"
        elif sc["kind"] == "mps":
            wheel, reason = "cpu", "Apple silicon: the default wheel includes MPS"
        else:
            wheel, reason = "cpu", "no GPU found"
    else:
        reason = "chosen with --wheel"
    # macOS wheels (with MPS) come from PyPI, not from the CPU index
    index = index_url or (None if sc["kind"] == "mps" and wheel == "cpu" else PYTORCH_INDEX + wheel)
    return {"wheel": wheel, "index": index, "torch": pin, "reason": reason, "kind": sc["kind"],
            "env_dir": sc["env_dir"], "gpu_wheel": wheel != "cpu"}  # fmt: skip


def current_build(probe: dict) -> str | None:
    if probe.get("error"):
        return None
    if probe.get("cuda_build"):
        return "cu" + probe["cuda_build"].replace(".", "")
    if probe.get("hip_build"):
        return "rocm" + probe["hip_build"].rsplit(".", 1)[0]
    return "cpu"


def satisfied(pl: dict, probe: dict) -> bool:
    """The torch a fresh Python gets already is the build the plan wants (and sees the device)."""
    if probe.get("error"):
        return False
    if not pl["gpu_wheel"]:
        return True
    return bool(probe.get("available"))


def pip_cmd(pl: dict, target: Path, dry_run: bool = False) -> list[str]:
    cmd = [sys.executable, "-m", "pip", "install", "--target", str(target), "--upgrade",
           f"torch=={pl['torch']}"]  # fmt: skip
    if pl["index"]:
        cmd += ["--index-url", pl["index"], "--extra-index-url", "https://pypi.org/simple"]
    if dry_run:
        cmd.append("--dry-run")
    return cmd


def setup(wheel: str = "auto", index_url: str | None = None, dry_run: bool = False, auto: bool = False,
          check: bool = True, log=print) -> dict:  # fmt: skip
    """Install the torch that fits this machine into the env folder. `dry_run` only prints the plan;
    `auto` does nothing (and says why) unless there is a GPU and torch does not already use it."""
    sc = scan()
    pl = plan(sc, wheel, index_url)
    out = {"scan": sc, "plan": pl, "installed": False, "dry_run": dry_run}
    log(f"[env] {sc['kind']}: {pl['reason']}")
    if auto and not pl["gpu_wheel"]:
        return {**out, "skipped": "no GPU wheel is needed here"}
    if getattr(sys, "frozen", False):
        raise EnvError(
            "the packaged program has no pip: use the container, or install DLNet with pip"
        )
    if not pl["torch"]:
        raise EnvError("torch is not installed: install DLNet's requirements first")
    if dry_run:
        out["command"] = pip_cmd(pl, env_dir())
        log("[env] would run: " + " ".join(out["command"]))
        return out
    probe = probe_torch()
    out["before"] = probe
    if current_build(probe) == pl["wheel"] and (not pl["gpu_wheel"] or probe.get("available")):
        return {**out, "skipped": f"torch {probe.get('version')} already uses this device"}  # fmt: skip
    if check:
        code, text = _run(pip_cmd(pl, env_dir(), dry_run=True), timeout=300)
        if code != 0:
            raise EnvError(f"the index {pl['index']} does not offer torch=={pl['torch']} for this machine "
                           f"({text.strip()[-200:]}); try --wheel with another build")  # fmt: skip
    target = env_dir()
    target.mkdir(parents=True, exist_ok=True)
    log(
        f"[env] installing torch=={pl['torch']} ({pl['wheel']}) into {target} (a few GB for CUDA; keep this running)"
    )
    code, text = _run(pip_cmd(pl, target), timeout=3600)
    if code != 0:
        raise EnvError("pip failed: " + text.strip()[-400:])
    (target / MARKER).write_text(json.dumps({"wheel": pl["wheel"], "torch": pl["torch"], "index": pl["index"],
                                             "time": time.time(), "gpus": [g["name"] for g in sc["gpus"]]},
                                            indent=1), encoding="utf-8")  # fmt: skip
    after = probe_torch(target)
    out.update(installed=True, after=after)
    if pl["gpu_wheel"] and not after.get("available"):
        raise EnvError(f"torch {after.get('version')} was installed but does not see the device "
                       f"({after.get('error') or 'torch.cuda.is_available() is False'}): check the driver, and that the "
                       "container was started with the GPU (podman --device nvidia.com/gpu=all)")  # fmt: skip
    out["verified"] = _matmul(target) if pl["gpu_wheel"] else True
    log(
        f"[env] ready: torch {after.get('version')} on {', '.join(after.get('devices') or ['cpu'])}"
    )
    return out


def _matmul(target: Path) -> bool:
    code = "import torch;a=torch.randn(256,256,device='cuda');print(float((a@a).sum().isfinite()))"
    env = dict(os.environ, PYTHONPATH=str(target))
    c, out = _run([sys.executable, "-c", code], timeout=180, env=env)
    return c == 0 and out.strip().endswith("1.0")


def status() -> dict:
    """The scan, the plan, the env folder's marker and what torch really is when started fresh."""
    sc = scan()
    pl = plan(sc)
    marker = None
    with contextlib.suppress(OSError, ValueError):
        marker = json.loads((env_dir() / MARKER).read_text(encoding="utf-8"))
    probe = probe_torch()
    return {"scan": sc, "plan": pl, "marker": marker, "torch": probe, "build": current_build(probe),
            "ready": satisfied(pl, probe), "env_dir": str(env_dir())}  # fmt: skip


def gpu_summary(sc: dict | None = None) -> list[dict]:
    """GPUs as the dashboard and `dlnet_info` show them (no torch import)."""
    return (sc or scan())["gpus"]


def pick_gpu(busy: list[str | None], count: int) -> str | None:
    """The GPU with the fewest trainings of `busy` (their devices): 'cuda:N'; None with a single GPU."""
    if count < 2:
        return None
    load = [sum(1 for d in busy if d == f"cuda:{i}") for i in range(count)]
    return f"cuda:{load.index(min(load))}"
