"""Native abstract-only final decision in the existing terminal owner/store.

No full-completion or scientific-certainty claim is available. A reviewed
descriptive report can be accepted as PARTIAL; no-report can be cancelled or
returned for replanning. This adapter never creates researcher input itself.
"""

import hashlib
import os
import shutil
from contextvars import ContextVar
from copy import deepcopy
from functools import wraps

from pca_research_agent.coordinator.abstract_report_review import load_review
from pca_research_agent.coordinator.scientific_receipt_audit import encoded
from pca_research_agent.coordinator.task_boundary_confirmation import packet_sha256
from pca_research_agent.coordinator.task_budget_store import TaskBudgetControlStore
from pca_research_agent.resources import resource_root
from pca_research_agent.runtime.events import RunEventOutcome, RunEventStore, RunStage
from pca_research_agent.task_completion.coverage import (
    _assert_private_regular_or_directory,
    _canonical_json_bytes,
    _fsync_directory,
    _write_private_bytes,
)
from pca_research_agent.task_completion.report_workflow import ResearchTaskReportWorkflow
from pca_research_agent.task_completion.terminal import (
    _parse_utc,
    _scan_credentials,
    _terminal_id,
    _timestamp,
    _verify_single_stage_event,
)

SCHEMA = "abstract_task_terminal_v2.schema.json"
PACKET = "abstract_completion_packet"
DECISION = "abstract_terminal_decision"
STAGES = {"PARTIAL": RunStage.RESEARCH_TASK_PARTIAL, "CANCELLED": RunStage.RESEARCH_TASK_CANCELLED}
PERMISSIONS = {"research_task_completed": False, "hypothesis_validated": False,
               "causal_conclusion_authorized": False, "clinical_utility_authorized": False,
               "clinical_recommendation_authorized": False}

_SOURCE_READS = ContextVar("abstract_terminal_verified_sources", default=None)


def _source_read_operation(function):
    """Ephemeral per-operation reuse, never a durable validity certificate."""
    @wraps(function)
    def run(*args, **kwargs):
        if _SOURCE_READS.get() is not None:
            return function(*args, **kwargs)
        token = _SOURCE_READS.set({})
        try:
            return function(*args, **kwargs)
        finally:
            _SOURCE_READS.reset(token)
    return run


def _source_fingerprint(root, task_id):
    """Hash input bytes, not mtimes; output terminal files are validated separately."""
    task = root / task_id
    project = resource_root()
    entries = []
    for base, label in ((task, "task"), (project / "schemas", "schemas"),
                        (project / "registry", "registry"), (project / "config", "config")):
        if base.is_symlink():
            raise ValueError("Linked input cannot certify native terminal sources")
        meta = base.lstat()
        entries.append((label, ".", meta.st_mode, meta.st_nlink, meta.st_uid, meta.st_gid))
        for path in sorted(base.rglob("*")):
            parts = path.relative_to(base).parts
            if label == "task" and (parts[0] == "task_completion" or
                    len(parts) > 1 and parts[0] == "workflows" and parts[1].startswith("research_task_completion_workflow_")):
                continue
            if path.is_symlink():
                raise ValueError("Linked input cannot certify native terminal sources")
            meta = path.lstat()
            entries.append((label, path.relative_to(base).as_posix(), meta.st_mode, meta.st_nlink,
                            meta.st_uid, meta.st_gid,
                            hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None))
    return hashlib.sha256(encoded(entries)).hexdigest()


def _sources(root, task_id, report_workflow_id):
    cache = _SOURCE_READS.get()
    key = (str(root), task_id, report_workflow_id)
    before = _source_fingerprint(root, task_id) if cache is not None else None
    if cache is not None and key in cache and cache[key][0] == before:
        return deepcopy(cache[key][1])
    source = _uncached_sources(root, task_id, report_workflow_id)
    if cache is not None:
        if _source_fingerprint(root, task_id) != before:
            raise ValueError("Sources changed during terminal verification")
        cache[key] = (before, deepcopy(source))
    return source


def _confirmed_boundary(root, task_id):
    control = TaskBudgetControlStore(root)
    with control.read_state(task_id) as state:
        budget = control._project(state.events, state.session)
        if (state.pending_action_intent is not None or budget is None or budget.pending is not None
                or any(row["result"] is None for row in control._network_rows(state))):
            raise ValueError("Unresolved execution must be recovered before final researcher review")
    return control.confirmed_boundary(task_id)


def _uncached_sources(root, task_id, report_workflow_id):
    confirmation = _confirmed_boundary(root, task_id)
    report_owner = ResearchTaskReportWorkflow(root)
    report = report_owner.load_abstract_review(task_id=task_id, workflow_id=report_workflow_id)
    view = report["packet"]["view"]
    if view["coverage"]["status"] != "ALL_LITERATURE_LANES_ACCOUNTED":
        raise ValueError("Final review requires accounted literature scope")
    review = load_review(report_owner, task_id=task_id, workflow_id=report_workflow_id) if view["classifications"] else None
    ready_at = max(_parse_utc(event.occurred_at_utc) for event in
                   report_owner._events.events(task_id=task_id, workflow_id=report_workflow_id)).isoformat()
    return {"report_workflow_id": report_workflow_id, "plan_id": report["packet"]["plan_id"],
            "boundary_sha256": packet_sha256(confirmation["packet"]),
            "report_packet_artifact": report["packet_artifact"],
            "review_artifact": review["review_artifact"] if review else None,
            "provider_receipt_artifact": review["provider_receipt_artifact"] if review else None,
            "review_action": review["review"]["action"] if review else None,
            "review_assessment": review["review"] if review else None,
            "report_view": view, "rendered_markdown": report["packet"]["markdown"],
            "no_report": not view["classifications"], "ready_at_utc": ready_at}


def _packet(task_id, source, prepared_at):
    allowed = ["CANCEL_TASK", "CONTINUE_OR_REPLAN"]
    if source["review_action"] == "APPROVE" and not source["no_report"]:
        allowed.insert(0, "ACCEPT_PARTIAL_AND_CLOSE")
    wid = "research_task_completion_workflow_" + hashlib.sha256(encoded({"task_id": task_id, "source": source})).hexdigest()[:16]
    return {"schema_version": "2.0.0", "kind": PACKET, "task_id": task_id, "workflow_id": wid,
            "prepared_at_utc": prepared_at, "source": source, "eligible_actions": allowed,
            "research_task_completed": False}


def validate_packet(store, packet):
    store._validate_schema(packet, SCHEMA)
    expected = _packet(packet["task_id"], _sources(store.root, packet["task_id"],
                       packet["source"]["report_workflow_id"]), packet["prepared_at_utc"])
    if encoded(packet) != encoded(expected):
        raise ValueError("Final decision packet differs from current report/boundary sources")
    if _parse_utc(packet["prepared_at_utc"]) < _parse_utc(packet["source"]["ready_at_utc"]):
        raise ValueError("Final decision packet precedes its reviewed report")


def validate_stage(store, *, task_id, workflow_id, artifact_type, payload):
    if payload.get("kind") != artifact_type or payload.get("task_id") != task_id or payload.get("workflow_id") != workflow_id:
        raise ValueError("Native final-stage identity differs from its path")
    if artifact_type == PACKET:
        validate_packet(store, payload)
    else:
        packet = store.load_stage(task_id=task_id, workflow_id=workflow_id, artifact_type=PACKET)
        _check_decision(store, packet, payload)


def _ref(store, task_id, wid, artifact):
    return store.reference(store.stage_path(task_id=task_id, workflow_id=wid, artifact_type=artifact), artifact_type=artifact)


@_source_read_operation
def prepare(owner, *, task_id, report_workflow_id):
    source = _sources(owner.store.root, task_id, report_workflow_id)
    packet = _packet(task_id, source, _timestamp(owner._now()))
    current = owner.store.load_current(task_id=task_id)
    if current is not None and current["current_terminal_decision_id"] != _terminal_id(packet["workflow_id"]):
        raise ValueError("Task already has a different terminal; start a new task")
    path = owner.store.stage_path(task_id=task_id, workflow_id=packet["workflow_id"], artifact_type=PACKET)
    if path.exists() or path.is_symlink():
        packet = owner.store.load_stage(task_id=task_id, workflow_id=packet["workflow_id"], artifact_type=PACKET)
        validate_packet(owner.store, packet)
    ref = owner.store.write_stage(task_id=task_id, workflow_id=packet["workflow_id"], artifact_type=PACKET, payload=packet)
    owner._events.append(task_id=task_id, workflow_id=packet["workflow_id"],
                          stage=RunStage.RESEARCH_TASK_COMPLETION_SOURCES_VERIFIED, outcome=RunEventOutcome.PASS,
                          idempotency_key=packet["workflow_id"] + ":abstract:sources", payload_sha256=ref["sha256"])
    return {"status": "RESEARCHER_FINAL_DECISION_REQUIRED", "packet": packet,
            "packet_artifact": ref, "eligible_actions": packet["eligible_actions"],
            "research_task_completed": False}


def _check_decision(store, packet, decision):
    store._validate_schema(decision, SCHEMA)
    reference = _ref(store, packet["task_id"], packet["workflow_id"], PACKET)
    if (decision["task_id"] != packet["task_id"] or decision["workflow_id"] != packet["workflow_id"]
            or decision["source_packet_sha256"] != reference["sha256"]
            or decision["action"] not in packet["eligible_actions"]
            or not decision["decision_reason"].strip()
            or _parse_utc(decision["decided_at_utc"]) < _parse_utc(packet["prepared_at_utc"])):
        raise ValueError("Researcher decision differs from exact packet, eligibility or timing")


def _manifest(store, packet, decision, event):
    task, wid = packet["task_id"], packet["workflow_id"]
    status = "PARTIAL" if decision["action"] == "ACCEPT_PARTIAL_AND_CLOSE" else "CANCELLED"
    tid = _terminal_id(wid)
    source = packet["source"]
    refs = [source[key] for key in ("report_packet_artifact", "review_artifact", "provider_receipt_artifact") if source[key] is not None]
    return {"schema_version": "2.0.0", "kind": "abstract_terminal_manifest", "task_id": task, "workflow_id": wid,
            "terminal_decision_id": tid, "boundary_sha256": source["boundary_sha256"],
            "task_status": status, "researcher_action": decision["action"],
            "stage_artifacts": [_ref(store, task, wid, PACKET), _ref(store, task, wid, DECISION)],
            "source_artifacts": refs, "report_artifact": source["report_packet_artifact"] if status == "PARTIAL" else None,
            "previous_terminal": None,
            "artifact_index_relative_path": (store._terminal_directory(task, tid) / "artifact_index.json").relative_to(store.root).as_posix(),
            "run_event_log_relative_path": RunEventStore(store.root).state(task_id=task, workflow_id=wid).event_log_relative_path,
            "researcher_id": decision["researcher_id"], "researcher_decision_event_at_utc": event.occurred_at_utc,
            "permissions": dict(PERMISSIONS)}


@_source_read_operation
def decide(owner, *, task_id, workflow_id, researcher_input):
    with owner.store.execution_lock(task_id=task_id):
        return _decide_locked(owner, task_id=task_id, workflow_id=workflow_id, researcher_input=researcher_input)


def _decide_locked(owner, *, task_id, workflow_id, researcher_input):
    packet = owner.store.load_stage(task_id=task_id, workflow_id=workflow_id, artifact_type=PACKET)
    validate_packet(owner.store, packet)
    fields = {"researcher_id", "action", "source_packet_sha256", "confirmed_limits", "decision_reason"}
    if set(researcher_input) != fields:
        raise ValueError("Final researcher input requires the exact displayed packet and limits")
    path = owner.store.stage_path(task_id=task_id, workflow_id=workflow_id, artifact_type=DECISION)
    decided_at = _timestamp(owner._now())
    if path.exists() or path.is_symlink():
        existing = owner.store.load_stage(task_id=task_id, workflow_id=workflow_id, artifact_type=DECISION)
        decided_at = existing["decided_at_utc"]
    decision = {"schema_version": "2.0.0", "kind": DECISION, "task_id": task_id,
                "workflow_id": workflow_id, **researcher_input, "decided_at_utc": decided_at}
    _check_decision(owner.store, packet, decision)
    ref = owner.store.write_stage(task_id=task_id, workflow_id=workflow_id, artifact_type=DECISION, payload=decision)
    event, _ = owner._events.append(task_id=task_id, workflow_id=workflow_id,
                                    stage=RunStage.RESEARCHER_RESEARCH_TASK_TERMINAL_DECIDED,
                                    outcome=RunEventOutcome.PASS, idempotency_key=workflow_id + ":abstract:decision",
                                    payload_sha256=ref["sha256"])
    if decision["action"] == "CONTINUE_OR_REPLAN":
        return {"status": "CONTINUE_OR_REPLAN", "research_task_completed": False, "terminal_created": False}
    manifest = _manifest(owner.store, packet, decision, event)
    ref = persist(owner.store, manifest)
    owner._events.append(task_id=task_id, workflow_id=workflow_id, stage=STAGES[manifest["task_status"]],
                          outcome=RunEventOutcome.PASS, idempotency_key=workflow_id + ":abstract:terminal",
                          payload_sha256=ref["sha256"])
    current = update_current(owner.store, manifest)
    return {"status": manifest["task_status"], "manifest": manifest, "current": current,
            "research_task_completed": False, "terminal_created": True}


def _index(manifest, ref):
    return {"schema_version": "2.0.0", "kind": "abstract_terminal_index",
            **{key: manifest[key] for key in ("task_id", "workflow_id", "terminal_decision_id", "source_artifacts", "stage_artifacts", "report_artifact")},
            "terminal_manifest_artifact": ref}


@_source_read_operation
def verify(store, manifest, *, require_terminal_event=True, current_sources=False):
    # Native v2 always verifies current exact sources; it has no historical-registry fallback.
    store._validate_schema(manifest, SCHEMA)
    task, wid = manifest["task_id"], manifest["workflow_id"]
    packet = store.load_stage(task_id=task, workflow_id=wid, artifact_type=PACKET)
    decision = store.load_stage(task_id=task, workflow_id=wid, artifact_type=DECISION)
    validate_packet(store, packet)
    _check_decision(store, packet, decision)
    if decision["action"] == "CONTINUE_OR_REPLAN":
        raise ValueError("Replanning is not a terminal outcome")
    events = RunEventStore(store.root)
    first = _verify_single_stage_event(events, task_id=task, workflow_id=wid,
                                       stage=RunStage.RESEARCH_TASK_COMPLETION_SOURCES_VERIFIED,
                                       expected_sha256=_ref(store, task, wid, PACKET)["sha256"])
    final = _verify_single_stage_event(events, task_id=task, workflow_id=wid,
                                       stage=RunStage.RESEARCHER_RESEARCH_TASK_TERMINAL_DECIDED,
                                       expected_sha256=_ref(store, task, wid, DECISION)["sha256"])
    if (_parse_utc(first.occurred_at_utc) < _parse_utc(packet["prepared_at_utc"])
            or _parse_utc(final.occurred_at_utc) < _parse_utc(decision["decided_at_utc"])
            or encoded(manifest) != encoded(_manifest(store, packet, decision, final))):
        raise ValueError("Native terminal does not reconstruct from its source and decision")
    directory = store._terminal_directory(task, manifest["terminal_decision_id"])
    if sorted(p.name for p in directory.iterdir()) != ["artifact_index.json", "research_task_terminal_manifest.json"]:
        raise ValueError("Native terminal has unexpected files")
    for path in [directory, *directory.iterdir()]:
        _assert_private_regular_or_directory(path)
    if list(directory.parent.glob("." + manifest["terminal_decision_id"] + ".*")):
        raise ValueError("Native terminal has orphaned staging")
    ref = store.reference(directory / "research_task_terminal_manifest.json", artifact_type="research_task_terminal_manifest")
    index = store._read_canonical_private_json(directory / "artifact_index.json", label="native terminal index")
    if encoded(index) != encoded(_index(manifest, ref)):
        raise ValueError("Native terminal index differs")
    for source in manifest["source_artifacts"] + manifest["stage_artifacts"]:
        store.verify_reference(source)
    if require_terminal_event:
        _verify_single_stage_event(events, task_id=task, workflow_id=wid,
                                   stage=STAGES[manifest["task_status"]], expected_sha256=ref["sha256"])


@_source_read_operation
def persist(store, manifest):
    store._validate_schema(manifest, SCHEMA)
    directory = store._terminal_directory(manifest["task_id"], manifest["terminal_decision_id"])
    if directory.parent.exists() and any(p != directory for p in directory.parent.iterdir()):
        raise ValueError("Native boundary task cannot mix terminal histories; start a new task")
    content = _canonical_json_bytes(manifest)
    _scan_credentials(content)
    created = not directory.exists()
    if created:
        directory.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(directory.parent, 0o700)
        staging = store._terminal_root(manifest["task_id"]) / ("." + manifest["terminal_decision_id"] + ".pending")
        if staging.exists() or staging.is_symlink():
            raise ValueError("Native terminal staging requires explicit recovery")
        staging.mkdir(mode=0o700)
        # Reference identity is to the final path, not the temporary directory.
        ref = {"artifact_type": "research_task_terminal_manifest", "relative_path": (directory / "research_task_terminal_manifest.json").relative_to(store.root).as_posix(),
               "sha256": hashlib.sha256(content).hexdigest(), "byte_size": len(content), "media_type": "application/json"}
        try:
            _write_private_bytes(staging / "research_task_terminal_manifest.json", content)
            _write_private_bytes(staging / "artifact_index.json", _canonical_json_bytes(_index(manifest, ref)))
            _fsync_directory(staging)
            os.rename(staging, directory)
            _fsync_directory(directory.parent)
        finally:
            if staging.exists():
                shutil.rmtree(staging)
    actual = store._read_canonical_private_json(directory / "research_task_terminal_manifest.json", label="native terminal")
    if encoded(actual) != encoded(manifest):
        raise ValueError("Immutable native terminal differs")
    try:
        verify(store, manifest, require_terminal_event=False)
    except Exception:
        if created and directory.exists():
            shutil.rmtree(directory)
            _fsync_directory(directory.parent)
        raise
    return store.reference(directory / "research_task_terminal_manifest.json", artifact_type="research_task_terminal_manifest")


def _pointer(store, manifest):
    return {"schema_version": "2.0.0", "kind": "abstract_current_terminal", "task_id": manifest["task_id"],
            "current_terminal_decision_id": manifest["terminal_decision_id"], "boundary_sha256": manifest["boundary_sha256"],
            "task_status": manifest["task_status"], "previous_terminal_decision_id": None,
            "updated_at_utc": manifest["researcher_decision_event_at_utc"],
            "terminal_manifest_artifact": store.reference(store._terminal_directory(manifest["task_id"], manifest["terminal_decision_id"]) / "research_task_terminal_manifest.json", artifact_type="research_task_terminal_manifest")}


def verify_pointer(store, state, manifest):
    store._validate_schema(state, SCHEMA)
    if encoded(state) != encoded(_pointer(store, manifest)):
        raise ValueError("Native terminal pointer differs from its exact manifest")


@_source_read_operation
def update_current(store, manifest):
    verify(store, manifest)
    folder = store._state_directory(manifest["task_id"])
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(folder, 0o700)
    with store.execution_lock(task_id=manifest["task_id"]):
        current = store._load_current_unlocked(manifest["task_id"], missing_ok=True)
        expected = _pointer(store, manifest)
        if current is not None:
            verify_pointer(store, current, manifest)
            return current
        temporary = folder / ".current.json.tmp"
        if temporary.exists() or temporary.is_symlink():
            raise ValueError("Current terminal staging requires explicit recovery")
        _write_private_bytes(temporary, _canonical_json_bytes(expected))
        os.replace(temporary, folder / "current.json")
        _fsync_directory(folder)
        return store.load_current(task_id=manifest["task_id"])
