"""Use benchmark imports without creating research folders during ordinary tests."""

import os

import pytest
from launch import configure

configure()


@pytest.fixture(scope="session", autouse=True)
def benchmark_workspace(tmp_path_factory):
    if os.environ.get("VIEWSCULPT_BENCH") == "1":
        yield
        return

    # Several historical modules create output directories at import time.
    import fixtures

    root = tmp_path_factory.mktemp("bench")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(fixtures, "ROOT", root)
        patch.setattr(fixtures, "OUT", root / "output/benchmarks")
        yield
