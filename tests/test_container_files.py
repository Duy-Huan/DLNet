"""v1.8.2: the Containerfile stays in step with the repository (the image itself is built and used
by scripts/test_container.py in the CI job `container`)."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_containerfile_pins_the_torch_of_requirements():
    req = (ROOT / "requirements.txt").read_text()
    pin = re.search(r"^torch==([\d.]+)", req, re.MULTILINE).group(1)
    cf = (ROOT / "Containerfile").read_text()
    assert f'"torch=={pin}"' in cf, "Containerfile installs another torch than requirements.txt"
    assert "pip install -r requirements.txt" in cf
    assert re.search(r"^FROM docker\.io/library/python:3\.12", cf, re.MULTILINE), (
        "same Python as .python-version"
    )
    assert "DLNET_UI_BIND=0.0.0.0" in cf and 'ENTRYPOINT ["dlnet"]' in cf


def test_image_runs_the_dashboard_and_mcp_server_by_default():
    """`podman run dlnet` = the dashboard, which starts the MCP server inside the container; the state
    (token, settings) lives in the volume, so a restarted container keeps its clients working."""
    cf = (ROOT / "Containerfile").read_text()
    assert 'CMD ["ui", "--workspace", "/workspace", "--no-browser"]' in cf
    assert "DLNET_CONTAINER=1" in cf and "DLNET_UI_STATE=/workspace/" in cf
    assert "EXPOSE 8766 8765" in cf


def test_compose_and_quadlet_publish_both_ports_on_loopback_only():
    for f in ("compose.yaml", "packaging/container/dlnet.container"):
        text = (ROOT / f).read_text()
        assert "127.0.0.1:8766:8766" in text and "127.0.0.1:8765:8765" in text, f
        assert "/workspace" in text and "ghcr.io/duy-huan/dlnet" in text, f
    assert (ROOT / "packaging/container/dlnet-work.volume").exists()
    assert (ROOT / "packaging/container/dlnet-colab.volume").exists()


def test_colab_login_has_its_own_volume():
    cf = (ROOT / "Containerfile").read_text()
    assert "google-colab-cli" in cf and "keyrings.alt" in cf and "DLNET_COLAB_DIR=/colab" in cf
    assert '"/colab"' in cf
    assert "dlnet-colab:/colab" in (ROOT / "compose.yaml").read_text()
    assert "dlnet-colab.volume:/colab" in (ROOT / "packaging/container/dlnet.container").read_text()


def test_ignore_files_agree_and_keep_the_build_inputs():
    def rules(name):
        return [
            ln for ln in (ROOT / name).read_text().splitlines() if ln and not ln.startswith("#")
        ]

    assert rules(".containerignore") == rules(".dockerignore")
    ignored = set(rules(".containerignore"))
    for needed in ("dlnet", "requirements.txt", "pyproject.toml", "README.md"):
        assert needed not in ignored
    assert {".git", "examples", "ref"} <= ignored  # hundreds of MB the build does not need


def test_ui_bind_option(monkeypatch, tmp_path):
    import argparse

    from dlnet import ui_server

    sub = argparse.ArgumentParser().add_subparsers()
    p = ui_server.add_parser(sub)
    assert p.parse_args([]).bind == "127.0.0.1"
    monkeypatch.setenv("DLNET_UI_BIND", "0.0.0.0")
    sub = argparse.ArgumentParser().add_subparsers()
    assert ui_server.add_parser(sub).parse_args([]).bind == "0.0.0.0"
    srv = ui_server.make_server(tmp_path / "ws", 0, "127.0.0.1")
    try:
        assert srv.server_address[0] == "127.0.0.1"
    finally:
        srv.server_close()
