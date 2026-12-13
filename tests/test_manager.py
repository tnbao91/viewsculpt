"""Exercise release activation without networking, a real profile or a GPU."""

import hashlib
import json
import os
import sys
from pathlib import Path

import pytest

from viewsculpt import manager as m

pytestmark = pytest.mark.skipif(os.name != "posix", reason="Managed install uses flock")


@pytest.fixture
def home(tmp_path, monkeypatch):
    def fake_npm(folder, lock):
        dependencies = json.loads((m.DATA / lock).read_bytes())["packages"][""][
            "dependencies"
        ]
        for pkg, version in dependencies.items():
            package = folder / "node_modules" / pkg
            package.mkdir(parents=True)
            (package / "package.json").write_text(json.dumps(dict(version=version)))
        for path in (
            ".bin/sculta",
            "sculta-3d/wasm/sculta.wasm",
            "three/build/three.module.js",
            "esbuild/lib/main.js",
        ):
            target = folder / "node_modules" / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text("sample")
            target.chmod(0o700)

    def download(url, path, digest):
        path.write_bytes(b"sample")

    def run(*cmd, cwd=None):
        if cmd[0] == "tar":
            repo = cmd[-1]
            (repo / "forge").mkdir()
            (repo / "forge/next.py").write_text("sample")
            (repo / "SKILL.md").write_text("sample")

    monkeypatch.setenv("BLENDER_BIN", sys.executable)
    monkeypatch.setattr(m.shutil, "which", lambda *args: sys.executable)
    monkeypatch.setitem(
        m.RELEASE["sculta"], "sha256", hashlib.sha256(b"sample").hexdigest()
    )
    monkeypatch.setattr(m, "npm", fake_npm)
    monkeypatch.setattr(m, "download", download)
    monkeypatch.setattr(m, "run", run)
    return tmp_path / "tools"


def test_lifecycle_and_pin_drift(home, monkeypatch):
    assert not m.apply(home, "status")["installed"]
    assert not home.exists()
    assert m.apply(home, "install")["ready"]
    old = m.active(home)
    assert m.apply(home, "install") == m.apply(home, "update")
    assert m.active(home) == old
    path = old / "providers/three-export/node_modules/three/package.json"
    path.write_text('{"version":"999.0.0"}')
    assert not m.status(home)["components"]["img2threejs"]["ready"]
    assert m.apply(home, "repair")["ready"]
    assert not old.exists()
    monkeypatch.setitem(m.RELEASE, "version", "0.10.0")
    assert m.status(home)["updateAvailable"]
    assert m.apply(home, "update")["version"] == "0.10.0"
    external = home / ".runtime"
    external.mkdir()
    assert not m.apply(home, "uninstall")["installed"]
    assert external.is_dir()
    assert not list(home.glob("vs-*"))


def test_missing_blender_does_not_break_other_components(home, monkeypatch):
    monkeypatch.setenv("BLENDER_BIN", str(home / "missing"))
    result = m.apply(home, "install")
    assert result["installed"] and not result["ready"]
    assert result["components"]["sculta"]["ready"]
    assert not result["components"]["blender"]["ready"]


@pytest.mark.parametrize("failure", ["download", "missing", "activation"])
def test_failure_keeps_old_slot(home, monkeypatch, failure):
    m.apply(home, "install")
    old = m.active(home)
    before = (old / "manifest.json").read_bytes()
    monkeypatch.setitem(m.RELEASE, "version", "1.0.0")

    def fail(*args):
        raise OSError("interrupted")

    if failure == "download":
        monkeypatch.setattr(m, "download", fail)
    elif failure == "activation":
        monkeypatch.setattr(os, "replace", fail)
    else:
        monkeypatch.setattr(m, "prepare", lambda slot: None)
    with pytest.raises((ValueError, OSError)):
        m.apply(home, "update")
    assert list(home.glob("vs-*")) == [old]
    assert m.active(home) == old
    assert (old / "manifest.json").read_bytes() == before
    assert m.status(home)["ready"]


def test_refuse_unsafe_current_and_concurrent_setup(home):
    with m.exclusive(home), pytest.raises(ValueError, match="already running"):
        m.apply(home, "install")
    target = home.parent / "user-projects"
    target.mkdir()
    (home / "current").symlink_to(target)
    with pytest.raises(ValueError, match="pointer"):
        m.apply(home, "uninstall")
    assert target.is_dir() and (home / "current").is_symlink()


def test_checksum_failure(tmp_path, monkeypatch):
    path = tmp_path / "test"
    path.write_bytes(b"corrupt")
    monkeypatch.setattr(m, "run", lambda *args: None)
    with pytest.raises(ValueError, match="Checksum"):
        m.download("https://example.invalid", path, "0" * 64)


def test_release_files_match_version():
    root = Path(__file__).resolve().parents[1]
    assert (
        f'version = "{m.RELEASE["version"]}"' in (root / "pyproject.toml").read_text()
    )
    for name in ("sculta", "img2threejs"):
        packages = json.loads((m.DATA / m.RELEASE[name]["lock"]).read_text())[
            "packages"
        ]
        assert all(
            value["integrity"].startswith("sha512-")
            for key, value in packages.items()
            if key
        )
