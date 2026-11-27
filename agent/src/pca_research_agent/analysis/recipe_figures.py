"""Separate figure rendering from recorded recipe results, without statistical refitting."""

import hashlib
import json
import subprocess
from pathlib import Path

from pca_research_agent.analysis.recipes import RECIPES
from pca_research_agent.analysis.result_summary import _summarize, verified_recipe_result
from pca_research_agent.runtime.store_primitives import write_private


def run_figure_script(request):
    """Pass JSON on stdin so only the figures directory is written."""
    return subprocess.run(
        ["Rscript", "--vanilla", str(Path(__file__).parent / "r" / "recipe_figures.R")],
        input=json.dumps(request), text=True, capture_output=True, timeout=600, check=False,
    )


def render_recipe_figures(root, runtime, task_id, plan_id, work_node_id):
    root = Path(root).resolve()
    with verified_recipe_result(root, runtime, task_id, plan_id, work_node_id) as loaded:
        manifest, directory, contents = loaded
        if directory.is_symlink() or not directory.resolve().is_relative_to(root / task_id):
            raise ValueError("Output directory outside recorded task")
        figures = directory.parent / "figures"
        if figures.exists() or figures.is_symlink():
            raise ValueError("figures/ already exists; no overwrite")
        result = json.loads(contents["result.json"])
        if (result.get("method") != manifest["method"]
                or result.get("status") != "SCIENTIFIC_REVIEW_REQUIRED"):
            raise ValueError("Kernel result identity/status mismatch")
        # request.json supplies locations only; the recorded manifest binds their bytes.
        locations = json.loads((directory.parent / "request.json").read_text())["inputs"]
        if (set(locations) != set(manifest["inputs"])
                or set(locations) != set(RECIPES[manifest["method"]]["inputs"])):
            raise ValueError("Bound input roles mismatch")
        inputs = {}
        for role, digest in manifest["inputs"].items():
            path = Path(locations[role])
            if not path.is_absolute() or not path.resolve().is_relative_to(root / task_id):
                raise ValueError("Bound input path outside task")
            path = path.resolve()
            with path.open("rb") as stream:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
            if actual != digest:
                raise ValueError(f"Input hash mismatch: {role}")
            inputs[role] = str(path)
        completed = run_figure_script({
            "method": manifest["method"], "parameters": result["parameters"],
            "inputs": inputs, "outputs_dir": str(directory.resolve()),
            "summary": _summarize(manifest["method"], contents, manifest["outputs"]),
        })
        if completed.returncode:
            raise ValueError(f"Figure renderer failed: {completed.stderr}")
        report = json.loads((figures / "figures.json").read_text())
        for figure in report["figures"]:
            path = figures / figure["file"]
            if path.suffix != ".png" or path.parent != figures or path.is_symlink():
                raise ValueError("Invalid figure path")
            figure["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        # R has already written figures.json. Persist hashes once in a sidecar,
        # without overwriting either the renderer's manifest or existing figures.
        write_private(figures / "figure_hashes.json", json.dumps({
            figure["file"]: figure["sha256"] for figure in report["figures"]
        }).encode(), cleanup_on_error=True)
        return report
