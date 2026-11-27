"""Invoke the packaged first-release R recipe kernel."""

import subprocess
from pathlib import Path


def run_recipe_kernel(
    request_path: Path, output_dir: Path, *, timeout_seconds: int = 600
) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["Rscript", "--vanilla", str(Path(__file__).parent / "r" / "first_release.R"),
         str(request_path), str(output_dir)],
        capture_output=True, text=True, timeout=timeout_seconds, check=False,
    )


class RecipeWorkflow:
    """Registration adapter; recipe execution requires native admission."""

    def __init__(self, method: str) -> None:
        self.method = method

    def run(self, **kwargs):
        raise RuntimeError(
            "Recipe WorkNodes run only through AnalysisPlanExecutor.execute_recipe"
        )
