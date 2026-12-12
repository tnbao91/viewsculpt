"""Replay the earlier controls with the full selection logic enabled."""

import numpy as np
from arch_fixture import pics
from band_unseen import model
from basin_fresh import fixture
from fair_build import Mesh, ref, root
from meridian_cases import shape
from patch_full import fixture as previous
from shell_holdout import light, vessel

import viewsculpt
from viewsculpt.basin import solve
from viewsculpt.images import prepare

assert "/robust/final/isolate/" in viewsculpt.__file__
base = root.parent / "band"
for p in sorted((base / "release").glob("*.glb")) + [base / "unseen/cabinet.glb"]:
    tag = p.stem
    o = model(tag) if tag == "cabinet" else ref(tag)
    try:
        solve(Mesh.load(p), prepare(pics(o), 192, aligned=True))
    except ValueError as exc:
        print(tag, "abstain", exc, flush=True)
    else:
        raise AssertionError(tag)
for tag in ["cup", "dish", "planter", "tripod", "vessel"]:
    stage = root.parent / "shell/release"
    o = vessel(tag) if tag == "vessel" else fixture(tag)
    if tag in ("planter", "tripod"):
        m = Mesh.load(base / f"unseen/{tag}.glb")
    else:
        m = Mesh.load(
            (stage if tag == "vessel" else root.parent / "basin/release")
            / f"{tag}-before.glb"
        )
    try:
        b, _ = solve(
            m, prepare((light if tag == "vessel" else pics)(o), 192, aligned=True)
        )
    except ValueError:
        b = m
    old = Mesh.load(stage / f"{tag}.glb")
    np.testing.assert_array_equal(b.vertices.astype("f"), old.vertices.astype("f"))
    np.testing.assert_array_equal(b.faces, old.faces)
    print(tag, "identical", flush=True)
stage = root.parent / "meridian/release"
for tag in ["flatbase", "taper", "drum", "curve", "offset", "vertical"]:
    if tag == "curve":
        source = stage.parent / "curve-raw.glb"
    else:
        source = stage / f"{tag}-before.glb"
    m = Mesh.load(source)
    try:
        b, _ = solve(m, prepare(pics(shape(tag)), 192, aligned=True))
    except ValueError:
        b = m
    old = Mesh.load(stage / f"{tag}.glb")
    np.testing.assert_array_equal(b.vertices.astype("f"), old.vertices.astype("f"))
    np.testing.assert_array_equal(b.faces, old.faces)
    print(tag, "identical", flush=True)

stage = root.parent / "patch"
for tag in ("flared", "saucer"):
    b, _ = solve(
        Mesh.load(stage / f"{tag}-raw.glb"),
        prepare(pics(previous(tag)), 192, aligned=True),
    )
    old = Mesh.load(stage / f"release/{tag}.glb")
    np.testing.assert_array_equal(b.vertices.astype("f"), old.vertices.astype("f"))
    np.testing.assert_array_equal(b.faces, old.faces)
    print(tag, "identical")
