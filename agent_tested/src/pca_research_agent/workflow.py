"""Read-only navigation over native task artifacts, never execution authority."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

_ARGUMENTS = {
    "research_task_plan": {
        "text": "Original researcher question from research_task_intake.",
        "task_id": "This task_id.",
        "research_intent": "research_task_intake research_intent.",
        "selected_nodes": "Host-selected nodes from the intake handoff.",
        "source_assessment": "Host source assessment from the intake handoff.",
        "expected_intent_id": "research_task_intake research_intent.intent_id.",
        "scientific_review": "Host scientific review of the returned question_graph.",
        "expected_graph_id": "research_task_plan question_graph.graph_id.",
        "save_checkpoint": "Set true to persist the reviewed source bundle.",
    },
    "propose_focused_plan": {
        "task_id": "This task_id.",
        "decomposition_bundle_id": "research_task_plan planning_checkpoint.decomposition_bundle_id.",
        "selections": "Host scientific selections from capability_retrieval.node_matches; include node_id, capability_id, version, focus_reason.",
        "proposed_by": "Actual host/reviewer identity.",
        "proposal_reason": "Host scientific reason for this bounded focus.",
    },
    "finalize_focused_plan_review": {
        "task_id": "This task_id.",
        "focused_plan_candidate_id": "propose_focused_plan focused_plan_candidate_id.",
        "scientific_review": "Host independent scientific review using propose_focused_plan model_request and omission packet.",
    },
    "confirm_focused_plan_decision": {
        "task_id": "This task_id.",
        "focused_plan_candidate_id": "propose_focused_plan focused_plan_candidate_id.",
        "focused_plan_review_receipt_id": "finalize_focused_plan_review focused_plan_review_receipt_id.",
        "researcher_decision": "Ask the researcher using finalize_focused_plan_review researcher_decision_contract; never fill their decision yourself.",
    },
    "fetch_public_recipe_inputs": {
        "task_id": "This task_id.",
        "plan_id": "confirm_focused_plan_decision or get_focused_plan_compilation plan_id.",
        "work_node_id": "Compiled research_plan_graph.nodes selected recipe work_node_id.",
        "dataset_id": "Researcher-selected public dataset supported by the pinned upstream assessment.",
        "method": "Compiled node capability_id suffix after pca.recipe.",
        "parameters": "Scientifically specified recipe parameters consistent with the approved question.",
    },
    "prepare_task_analysis_inputs": {
        "task_id": "This task_id.",
        "decomposition_bundle_id": "research_task_plan planning_checkpoint or fetch_public_recipe_inputs decomposition_bundle_id.",
        "expected_graph_id": "Source question_graph.graph_id or fetch_public_recipe_inputs expected_graph_id.",
        "question_node_id": "Compiled recipe node question_node_id or fetch_public_recipe_inputs question_node_id.",
        "method": "Compiled node capability_id suffix after pca.recipe.",
        "parameters": "fetch_public_recipe_inputs parameters, or host-specified local recipe parameters.",
        "inputs": "fetch_public_recipe_inputs inputs, or task-local researcher tables with artifact hashes and LOCAL_RESEARCHER_TABLE declaration.",
    },
    "confirm_local_data_use": {
        "task_id": "This task_id.",
        "plan_id": "confirm_focused_plan_decision or get_focused_plan_compilation plan_id.",
        "work_node_id": "Compiled recipe node work_node_id.",
        "inputs": "prepare_task_analysis_inputs record, including parameters and declared input roles.",
        "researcher_id": "Ask the researcher for their identity.",
        "rights_to_use": "Researcher's own explicit rights-to-use declaration.",
        "ethics_basis": "Researcher's own ethics basis; do not infer.",
        "deidentified": "Researcher's own explicit de-identification declaration.",
    },
    "execute_task_recipe": {
        "task_id": "This task_id.",
        "plan_id": "confirm_focused_plan_decision or get_focused_plan_compilation plan_id.",
        "work_node_id": "Compiled recipe node work_node_id.",
        "decomposition_bundle_id": "research_task_plan planning_checkpoint.decomposition_bundle_id.",
        "method": "prepare_task_analysis_inputs record.method.",
        "parameters": "prepare_task_analysis_inputs record.parameters.",
        "inputs": "prepare_task_analysis_inputs record.inputs (original artifact references).",
        "statistical_unit": "Recipe unit consistent with the approved question and admission binding.",
    },
}
for _tool in ("summarize_recipe_result", "render_recipe_report"):
    _ARGUMENTS[_tool] = {
        "task_id": "This task_id.",
        "plan_id": "execute_task_recipe plan context / compiled plan_id.",
        "work_node_id": "execute_task_recipe plan context / compiled recipe work_node_id.",
    }


def _step(tool: str, **extra: Any) -> dict[str, Any]:
    return {"next_tool": tool, "required_arguments": _ARGUMENTS.get(tool, {}),
            "human_checkpoint": tool in {"confirm_focused_plan_decision", "confirm_local_data_use"},
            **extra}


def pca_next_step(task_id: str, runs_root: Path) -> dict[str, Any]:
    """Inspect persisted state without locks, writes, execution or adoption decisions.

    This is navigation advice, not artifact validation or authorization. Native tools
    still revalidate every binding. Nonpersisted calls remain explicitly unknown.
    """
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", task_id):
        raise ValueError("Invalid task_id: use a single task directory name")
    root = Path(runs_root).expanduser().resolve()
    task = root / task_id
    if task.is_symlink() or not task.is_dir():
        raise ValueError("Unknown task_id: use the task_id returned by a completed task preparation step with a persisted task directory")

    def read(path: Path) -> dict:
        if path.is_symlink() or not path.resolve().is_relative_to(task.resolve()):
            raise ValueError("Unsafe task artifact path")
        value = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(value, dict):
            raise TypeError(f"Invalid task artifact: {path.name}")
        return value

    def records(pattern: str) -> list[tuple[Path, dict]]:
        return [(path, read(path)) for path in sorted(task.glob(pattern))]

    report = task / "REPORT.html"
    result = {
        "stage": "UNKNOWN", "completed_steps": [], "next_tool": None,
        "required_arguments": {}, "human_checkpoint": False,
        "report_path": str(report) if report.is_file() and not report.is_symlink() else None,
        "steps": [
            {"tool": "research_task_intake", "completion": "unknown",
             "note": "Intake has no completion record; repeating this non-executing call is safe."},
            {"tool": "get_focused_plan_compilation", "completion": "unknown",
             "note": "Recovery is read-only with no completion record; repeating it is safe using the focused_plan_candidate_id."},
            {"tool": "prepare_task_analysis_inputs", "completion": "unknown",
             "note": "No completion record is persisted; repeating read-only preparation is safe and rechecks files."},
            {"tool": "summarize_recipe_result", "completion": "unknown",
             "note": "No summary completion record is persisted; repeating the read-only summary is safe."},
        ],
        "note": "Navigation only. Native tools revalidate artifacts and admission. A report file is not scientific approval.",
    }

    def finish(stage: str, tool: str | None = None, **extra: Any) -> dict:
        result.update(stage=stage, **extra)
        if tool:
            result.update(_step(tool))
        return result

    bundles = records("decomposition/*/task_decomposition_bundle_manifest.json")
    candidates = records("focused_plan_candidates/*/candidate/focused_plan_candidate.json")
    compilations = records("focused_plans/*/focused_plan_compilation_manifest.json")
    if len(compilations) > 1 or len(candidates) > 1 or len(bundles) > 1:
        return finish("AMBIGUOUS", note="Multiple source bundles, candidates or compilations exist; inspect their IDs and select the intended context. No latest-by-time guess is made.")
    if not bundles:
        return finish("PLANNING_CHECKPOINT_MISSING", "research_task_plan")
    result["completed_steps"].append("research_task_plan")
    if not candidates:
        return finish("FOCUSED_PLAN_REQUIRED", "propose_focused_plan")
    result["completed_steps"].append("propose_focused_plan")
    candidate_path, candidate = candidates[0]
    reviews = records(f"focused_plan_candidates/{candidate_path.parent.parent.name}/reviews/*/focused_plan_review_receipt.json")
    if len(reviews) > 1:
        return finish("AMBIGUOUS", note="Multiple review receipts exist; inspect the intended receipt rather than guessing.")
    if not reviews:
        return finish("HOST_SCIENTIFIC_REVIEW_REQUIRED", "finalize_focused_plan_review")
    result["completed_steps"].append("finalize_focused_plan_review")
    if not compilations:
        return finish("RESEARCHER_DECISION_REQUIRED", "confirm_focused_plan_decision")
    result["completed_steps"].append("confirm_focused_plan_decision")
    compilation_path, manifest = compilations[0]
    if manifest.get("focused_plan_candidate_id") != candidate.get("focused_plan_candidate_id"):
        return finish("AMBIGUOUS", note="Compilation and candidate identities differ; inspect persisted context.")
    plan = read(compilation_path.parent / "research_plan_graph.json")
    nodes = [node for node in plan["nodes"] if node["capability_id"].startswith("pca.recipe.")]
    if len(nodes) != 1 or len(plan["nodes"]) != 1:
        return finish("AMBIGUOUS", note="Navigation requires one recipe node; inspect the plan to select the intended node and dependencies.")
    node = nodes[0]
    plan_id, work_id = plan["plan_id"], node["work_node_id"]
    result["context"] = {"task_id": task_id, "plan_id": plan_id, "work_node_id": work_id,
                         "decomposition_bundle_id": manifest["source_decomposition_bundle_id"],
                         "expected_graph_id": manifest["source_graph_id"],
                         "question_node_id": node["question_node_id"],
                         "method": node["capability_id"].removeprefix("pca.recipe.")}
    confirmations = [item for item in records("local_data_use/*.json")
                     if item[1].get("binding", {}).get("plan_id") == plan_id
                     and item[1].get("binding", {}).get("work_node_id") == work_id]
    fetches = [item for item in records("public_fetch/*/fetch_manifest.json")
               if item[1].get("plan_id") == plan_id and item[1].get("work_node_id") == work_id]
    if len(confirmations) == 1:
        result["completed_steps"].append("confirm_local_data_use")
    if len(fetches) == 1:
        result["completed_steps"].append("fetch_public_recipe_inputs")
    events_path = task / "plans" / plan_id / "execution" / "events.jsonl"
    events = []
    if events_path.exists():
        if not events_path.resolve().is_relative_to(task.resolve()):
            raise ValueError("Unsafe execution history path")
        events = [json.loads(line) for line in events_path.read_text().splitlines() if line.strip()]
        events = [event for event in events if event.get("work_node_id") == work_id]
    if events:
        last_type = events[-1]["event_type"]
        if last_type in {"EXECUTION_STARTED", "EXECUTION_FAILED", "REVIEW_BLOCKED",
                         "REVIEW_REVISION_REQUIRED", "TERMINAL_PROTOCOL_BLOCKED"}:
            return finish("EXECUTION_REQUIRES_INSPECTION", note=f"Latest recorded event is {last_type}. Execution is not an idempotent retry; inspect the native failure/recovery state.")
        if any(event["event_type"] == "EXECUTION_SUCCEEDED" for event in events):
            result["completed_steps"].append("execute_task_recipe")
            if result["report_path"]:
                result["completed_steps"].append("render_recipe_report")
                return finish("REPORT_PRESENT", note="REPORT.html exists. Verify its scope and scientific interpretation; presence does not imply full-task completion or scientific approval.")
            return finish("RESULT_RECORDED", "summarize_recipe_result",
                          after_success=_step("render_recipe_report", note="After the host has reviewed the summary, render the report; summary completion cannot be inferred from disk."))
    if len(confirmations) > 1:
        return finish("AMBIGUOUS", note="Multiple local input bindings have confirmations; recover the matching preparation record from host context.")
    if confirmations:
        return finish("LOCAL_DECLARATION_RECORDED", "execute_task_recipe",
                      note="Use the exact prepared inputs matching the persisted declaration. Admission is still checked by execution; this navigation is not authorization.")
    if len(fetches) > 1:
        return finish("AMBIGUOUS", note="Multiple fetches exist; select the intended fetch manifest from host context. Fetch is not idempotent and downloads into a new directory each time.")
    after_prepare = [
        _step("confirm_local_data_use", condition="Prepared inputs are all LOCAL_RESEARCHER_TABLE; ask the researcher first.",
              note="Confirmation is immutable, not an idempotent retry. Existing confirmation requires its original binding."),
        _step("execute_task_recipe", condition="Prepared inputs are PUBLIC_RELEASE, or local inputs have a matching researcher declaration; admission still applies."),
    ]
    if fetches:
        result["context"]["fetch_manifest_path"] = str(fetches[0][0])
        return finish("INPUT_PREPARATION_COMPLETION_UNKNOWN", "prepare_task_analysis_inputs",
                      completion="unknown", after_success=after_prepare,
                      note="Repeat read-only preparation safely, or use its previous response and follow the matching after_success branch.")
    return finish("INPUT_SOURCE_REQUIRED", "prepare_task_analysis_inputs", completion="unknown",
                  alternatives=[_step("fetch_public_recipe_inputs", condition="Public route: fetch before preparing; requires a pinned upstream assessment.", note="Not idempotent: repeats download into new directories.")],
                  after_success=after_prepare,
                  note="Input source and preparation completion are not persisted. Use host context: public inputs require fetch first; local tables require preparation then the researcher's own declaration. Repeating preparation is safe.")
