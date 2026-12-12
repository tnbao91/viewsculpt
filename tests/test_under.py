import signal
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest


@pytest.fixture(autouse=True)
def bench(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "bench"))


@pytest.mark.parametrize(
    "code,success,calls",
    [(-signal.SIGABRT, True, 2), (-signal.SIGABRT, False, 2), (1, False, 1)],
)
def test_retry(monkeypatch, code, success, calls):
    import under_predict as runner

    err = subprocess.CalledProcessError(code, "test")
    fake = Mock(side_effect=[err, None if success else err])
    monkeypatch.setattr(runner, "predict", fake)
    args = (SimpleNamespace(name="front"), None)
    if success:
        assert runner.guarded(*args)
    else:
        with pytest.raises(subprocess.CalledProcessError):
            runner.guarded(*args)
    assert fake.call_count == calls


@pytest.fixture
def geometry():
    for m in ("pymeshlab", "igl.predicates", "manifold3d"):
        pytest.importorskip(m)


@pytest.mark.parametrize("tag", ["paired", "raised", "stagger"])
def test_stance(geometry, tag):
    from under_build import fit, symmetric
    from under_holdout import make, names

    mesh = make(tag)
    views = [
        SimpleNamespace(name=k, mask=np.isfinite(mesh.render(k, 192)[0])) for k in names
    ]
    p = fit(views)
    assert bool(p and symmetric(mesh, p)) == (tag == "paired")
    assert fit(views[:-1]) is None
    views[0].mask[:] = False
    assert fit(views) is None


def test_hidden_sole(geometry):
    from transfer_robot import make
    from under_ambiguity import names, photo, recessed

    source = make()
    other = recessed(source)
    for k in names:
        a, b = [m.render(k, 192) for m in (source, other)]
        np.testing.assert_array_equal(a[0], b[0])
        np.testing.assert_array_equal(photo(*a), photo(*b))
    a, b = [m.render("bottom", 192)[0] for m in (source, other)]
    ok = np.isfinite(a) & np.isfinite(b)
    assert np.max(abs(a[ok] - b[ok])) > 5
