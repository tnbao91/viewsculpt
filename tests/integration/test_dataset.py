import hashlib
import zipfile
from pathlib import Path

import pytest


@pytest.fixture
def dataset(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    import dataset

    return dataset


def test_verified_roundtrip(dataset, tmp_path):
    name = "audit/sample/input.png"
    path = tmp_path / name
    path.parent.mkdir(parents=True)
    path.write_bytes(b"example")
    files = {name: hashlib.sha256(path.read_bytes()).hexdigest()}
    archive = tmp_path / "data.zip"
    dataset.pack(tmp_path, archive, files)
    dataset.unpack(archive, files, tmp_path / "output")
    assert (tmp_path / "output" / name).read_bytes() == path.read_bytes()
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        dataset.pack(tmp_path, archive, files)
    dataset.unpack(archive, files)


@pytest.mark.parametrize("name", ["audit/a", "../outside", "results/extra"])
def test_archive_mismatch(dataset, tmp_path, name):
    archive = tmp_path / "data.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr(name, b"wrong")
    with pytest.raises(ValueError):
        dataset.unpack(
            archive,
            {"audit/a": hashlib.sha256(b"expected").hexdigest()},
            tmp_path / "out",
        )
    assert not (tmp_path / "outside").exists()


def test_invalid_manifest(dataset, tmp_path):
    path = tmp_path / "invalid.sha256"
    path.write_text("a  audit/../../outside\n")
    with pytest.raises(ValueError, match="Invalid dataset path"):
        dataset.manifest(path)


def test_benchmark_path_preserves_v1_archive_name(dataset, tmp_path):
    mesh = tmp_path / "output/benchmarks/seal/one.glb"
    mesh.parent.mkdir(parents=True)
    mesh.write_bytes(b"sample")
    archive = tmp_path / "sample.zip"
    key = "results/seal/one.glb"
    files = {key: hashlib.sha256(mesh.read_bytes()).hexdigest()}
    dataset.pack(tmp_path, archive, files)
    dataset.unpack(archive, files)
    assert not (tmp_path / "results").exists()
