"""Bundle the same authoring resources used by the checkout in release wheels."""

from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py


class Package(build_py):
    def run(self):
        super().run()
        target = Path(self.build_lib) / "viewsculpt/release"
        for pattern in (
            ".agents/skills/blender-image-to-3d/SKILL.md",
            ".agents/skills/blender-image-to-3d/agents/openai.yaml",
            "integrations/blender/*.py",
            "integrations/blender/README.md",
            "integrations/sculta/export.sh",
            "integrations/img2threejs/*.sh",
            "integrations/img2threejs/*.cjs",
        ):
            for source in Path(".").glob(pattern):
                dest = target / source
                dest.parent.mkdir(parents=True, exist_ok=True)
                self.copy_file(str(source), str(dest))


setup(cmdclass={"build_py": Package})
