from importlib import import_module
from pathlib import Path

import pytest
from launch import folders_for


def test_legacy_module_identity():
    for legacy, current in [
        ("volume", "geometry.volume"),
        ("metrics", "evaluation.metrics"),
        ("refine", "refinement.refine"),
        ("support", "fusion.support"),
        ("images", "inputs.images"),
        ("coloring", "appearance.coloring"),
        ("topology", "mesh.topology"),
    ]:
        assert import_module("viewsculpt." + legacy) is import_module(
            "viewsculpt." + current
        )


def test_unique_benchmark_names():
    root = Path(__file__).resolve().parents[2] / "benchmarks"
    paths = [path for folder in folders_for(root) for path in folder.glob("*.py")]
    assert len(paths) == len({path.stem for path in paths})
    assert set(paths) == {
        p
        for p in root.rglob("*.py")
        if p.parent != root and "legacy" not in p.relative_to(root).parts
    }


def test_workspace_preserves_data(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    from workspace import setup

    repo = tmp_path / "repo"
    repo.mkdir()
    setup(repo)
    (repo / "audit/keep").write_text("v1")
    setup(repo)
    assert (repo / ".runtime/audit/keep").read_text() == "v1"
    assert (repo / ".runtime/providers").is_dir()
    assert list(tmp_path.iterdir()) == [repo]
    assert not (repo / "results").is_symlink()
    assert not (repo / "results").exists()
    assert {p.name for p in (repo / "output").iterdir()} == {
        "2mv",
        "sculta",
        "img2threejs",
        "benchmarks",
    }
    (repo / "results").mkdir()
    setup(repo)
    (repo / "audit").unlink()
    (repo / "audit").mkdir()
    with pytest.raises(FileExistsError):
        setup(repo)
    assert not (repo / "results").is_symlink()
