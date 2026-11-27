"""Copy authoritative resource trees into build output without moving sources."""
from pathlib import Path
from shutil import copytree

from setuptools import setup
from setuptools.command.build_py import build_py


class BuildWithResources(build_py):
    def run(self):
        super().run()
        source_root = Path(__file__).parent
        target = Path(self.build_lib) / "pca_research_agent" / "_resources"
        for name in ("registry", "schemas"):
            copytree(source_root / name, target / name, dirs_exist_ok=True)


setup(cmdclass={"build_py": BuildWithResources})
