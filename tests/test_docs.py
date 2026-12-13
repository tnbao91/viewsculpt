"""Check local Markdown links against a clean source tree."""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "doc",
    [
        "README.md",
        "ARCHITECTURE.md",
        "viewer/README.md",
        "integrations/blender/README.md",
        ".agents/skills/blender-image-to-3d/SKILL.md",
    ],
)
def test_document_links(doc):
    path = ROOT / doc
    for url in re.findall(r"\]\(([^)]+)\)", path.read_text()):
        if not url.startswith(("https://", "http://", "#")):
            assert (path.parent / url.split("#")[0]).exists(), f"{doc}: {url}"
