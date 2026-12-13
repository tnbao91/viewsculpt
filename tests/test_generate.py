import runpy
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def reference_png(folder):
    image = Image.new("RGBA", (64, 64))
    image.paste((128, 128, 128, 255), (16, 16, 48, 48))
    image.save(folder / "front.png")


@pytest.mark.parametrize(
    ("provider", "source", "executable"),
    [
        ("blender", ["sample.blend"], "blender"),
        ("sculta", ["sample.sculta"], "bash"),
        ("img2threejs", ["sample.ts", "createModel"], "node"),
    ],
)
@pytest.mark.parametrize(
    ("generation", "evaluation", "status"), [(0, 0, 0), (1, 0, 1), (0, 2, 3)]
)
def test_one_producer_then_observer(
    tmp_path, monkeypatch, provider, source, executable, generation, evaluation, status
):
    monkeypatch.setattr(shutil, "which", lambda cmd: cmd)
    monkeypatch.setenv("VIEWSCULPT_PROVIDERS_DIR", str(tmp_path))
    if provider == "img2threejs":
        for dep in ("three", "esbuild", "playwright-core"):
            package = tmp_path / "three-export/node_modules" / dep / "package.json"
            package.parent.mkdir(parents=True)
            package.write_text("{}")
    file = tmp_path / source[0]
    file.write_bytes(b"source")
    source = [str(file), *source[1:]]
    reference_png(tmp_path)
    if provider == "blender":
        monkeypatch.setenv("BLENDER_BIN", "/test/blender")
        scene = file
    out = tmp_path / (provider + ".glb")
    calls = []

    def run(cmd, **kwargs):
        calls.append(Path(cmd[0]).name)
        if len(calls) == 1:
            if provider == "blender":
                assert "--disable-autoexec" in cmd
                assert cmd[-2:] == [scene.resolve(), out.absolute()]
            if not generation:
                out.write_bytes(b"untouched")
            return subprocess.CompletedProcess(cmd, generation)
        assert cmd[1:3] == ["evaluate", out]
        assert out.read_bytes() == b"untouched"
        return subprocess.CompletedProcess(cmd, evaluation)

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(
        sys, "argv", ["generate", provider, str(tmp_path), *source, str(out)]
    )
    assert runpy.run_path(str(ROOT / "generate"))["main"]() == status
    assert calls == ([executable] if generation else [executable, "viewsculpt"])
    if not generation:
        assert out.read_bytes() == b"untouched"


def test_sculta_rejects_unknown_options(monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        ["generate", "sculta", "images", "shape.sculta", "model.glb", "--seed", "4"],
    )
    monkeypatch.setattr(
        subprocess, "run", lambda *a, **k: pytest.fail("unexpected generator launch")
    )
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(ROOT / "generate"))["main"]()
    assert exc.value.code == 2


@pytest.mark.parametrize("scene", ["missing.blend", "model.py"])
def test_blender_requires_saved_scene(tmp_path, monkeypatch, scene):
    path = tmp_path / scene
    if path.suffix == ".py":
        path.write_text("raise AssertionError")
    monkeypatch.setattr(
        sys,
        "argv",
        ["generate", "blender", "images", str(path), str(tmp_path / "model.glb")],
    )
    monkeypatch.setattr(subprocess, "run", lambda *a: pytest.fail("unexpected launch"))
    with pytest.raises(SystemExit, match="existing .blend"):
        runpy.run_path(str(ROOT / "generate"))["main"]()


@pytest.mark.parametrize(
    "case, message",
    [
        ("missing", "No named reference"),
        ("report", "Report already exists"),
        ("empty", "foreground"),
        ("source", "Missing or empty source"),
        ("tools", "Missing executable"),
        ("shape", "square and equally sized"),
    ],
)
def test_preflight_blocks_export(tmp_path, monkeypatch, case, message):
    source = tmp_path / "shape.sculta"
    out = tmp_path / "model.glb"
    report = out.with_suffix(".viewsculpt.json")
    if case != "source":
        source.write_text("shape = box(1,1,1)")
    if case != "missing":
        reference_png(tmp_path)
    if case == "report":
        report.write_text("old")
    if case == "empty":
        Image.new("RGBA", (64, 64)).save(tmp_path / "front.png")
    if case == "shape":
        with Image.open(tmp_path / "front.png") as image:
            image.resize((48, 48)).save(tmp_path / "top.png")
    monkeypatch.setattr(shutil, "which", lambda cmd: None)
    monkeypatch.setattr(
        sys, "argv", ["generate", "sculta", str(tmp_path), str(source), str(out)]
    )
    monkeypatch.setattr(subprocess, "run", lambda *a: pytest.fail("generator launched"))
    with pytest.raises(SystemExit, match=message):
        runpy.run_path(str(ROOT / "generate"))["main"]()
    assert not out.exists()
    if case == "report":
        assert report.read_text() == "old"
