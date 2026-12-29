"""Execution-free typed Artifact binding for dependent WorkNodes."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import stat
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator, FormatChecker
from jsonschema.exceptions import SchemaError, ValidationError

from pca_research_agent.capabilities.registry import CapabilityRegistry
from pca_research_agent.contract_errors import key_error
from pca_research_agent.planning.models import ResearchPlanGraph, WorkNode, work_node_sha256
from pca_research_agent.planning.store import ResearchPlanStore, ResearchPlanStoreError
from pca_research_agent.resources import resource_root
from pca_research_agent.runtime.store_primitives import (
    FileLock,
    artifact_reference,
    canonical_json_bytes,
    fsync_directory,
    reject_sensitive_json_fields,
    write_private,
)
from pca_research_agent.schema_validation import check_schema

_TASK_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
_BINDING_ID_PATTERN = re.compile(r"^input_binding_[0-9a-f]{16}$")
_ARTIFACT_KEYS = frozenset(
    {"artifact_type", "relative_path", "sha256", "byte_size", "media_type"}
)


class WorkNodeInputBindingError(RuntimeError):
    """Raised when typed input authority cannot be trusted."""

    def __init__(self, code: str, message: str | None = None) -> None:
        super().__init__(message or code)
        self.code = code


class WorkNodeIOContractCatalog:
    """Load closed binding metadata without exposing a workflow factory."""

    def __init__(
        self,
        capability_registry: CapabilityRegistry,
        *,
        contract_root: Path | None = None,
    ) -> None:
        project_root = resource_root()
        self._schema_path = project_root / "schemas" / "work_node_io_contract.schema.json"
        self._contract_root = (
            contract_root.expanduser().resolve()
            if contract_root is not None
            else project_root / "contracts" / "work_node_io"
        )
        self._capabilities = capability_registry
        self._contracts = self._load()

    def contracts(self) -> tuple[dict[str, Any], ...]:
        return tuple(dict(item) for item in self._contracts)

    def for_consumer(self, capability_id: str, capability_version: str) -> dict[str, Any]:
        matches = [
            item
            for item in self._contracts
            if item["consumer"]["capability_id"] == capability_id
            and item["consumer"]["capability_version"] == capability_version
        ]
        if len(matches) != 1:
            raise WorkNodeInputBindingError(
                "TYPED_INPUT_CONTRACT_REQUIRED",
                "The dependent Capability has no unique typed I/O contract",
            )
        return dict(matches[0])

    def _load(self) -> tuple[dict[str, Any], ...]:
        try:
            schema = json.loads(self._schema_path.read_text(encoding="utf-8"))
            check_schema(schema)
            validator = Draft202012Validator(schema, format_checker=FormatChecker())
            paths = sorted(self._contract_root.glob("*.json"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, SchemaError) as error:
            raise WorkNodeInputBindingError(
                "IO_CONTRACT_CATALOG_UNAVAILABLE",
                "The I/O contract Catalog or Schema cannot be loaded",
            ) from error
        contracts: list[dict[str, Any]] = []
        for path in paths:
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(payload, dict):
                    raise TypeError
                _reject_unsupported_contract_shape(payload)
                validator.validate(payload)
            except WorkNodeInputBindingError:
                raise
            except (
                OSError,
                UnicodeDecodeError,
                json.JSONDecodeError,
                TypeError,
                ValidationError,
            ) as error:
                raise WorkNodeInputBindingError(
                    "IO_CONTRACT_INVALID",
                    f"Invalid typed I/O contract: {path.name}",
                ) from error
            if payload["io_contract_sha256"] != _io_contract_sha256(payload):
                raise WorkNodeInputBindingError(
                    "IO_CONTRACT_HASH_MISMATCH",
                    f"I/O contract hash failed replay: {path.name}",
                )
            self._validate_contract_semantics(payload)
            contracts.append(payload)
        self._validate_catalog_semantics(contracts)
        return tuple(contracts)

    def _validate_contract_semantics(self, contract: Mapping[str, Any]) -> None:
        slots = contract["source_bundle_slots"]
        slot = slots[0]
        producer = contract["producer"]
        if slot["allowed_producer"] != {
            "capability_id": producer["capability_id"],
            "capability_version": producer["capability_version"],
        }:
            raise WorkNodeInputBindingError(
                "M4C_CONTRACT_NOT_SUPPORTED",
                "The source slot and producer identities differ",
            )
        output_by_type = {item["artifact_type"]: item for item in producer["output_contract"]}
        if len(output_by_type) != len(producer["output_contract"]):
            raise WorkNodeInputBindingError(
                "M4C_CONTRACT_NOT_SUPPORTED",
                "A producer output type is repeated",
            )
        specs = slot["artifact_specs"]
        if len({item["artifact_type"] for item in specs}) != len(specs):
            raise WorkNodeInputBindingError(
                "M4C_CONTRACT_NOT_SUPPORTED",
                "A source-slot Artifact type is repeated",
            )
        for spec in specs:
            output = output_by_type.get(spec["artifact_type"])
            if output is None or any(
                output[field] != spec[field]
                for field in ("semantic_type", "media_type")
            ) or output["analysis_unit"] != slot["analysis_unit"]:
                raise WorkNodeInputBindingError(
                    "M4C_CONTRACT_NOT_SUPPORTED",
                    "Producer and consumer-side Artifact semantics differ",
                )
        for endpoint in (contract["producer"], contract["consumer"]):
            if len(_descriptors(self._capabilities, endpoint)) != 1:
                raise WorkNodeInputBindingError(
                    "IO_CONTRACT_CAPABILITY_UNTRUSTED",
                    "An I/O contract Capability descriptor is absent or duplicated",
                )

    @staticmethod
    def _validate_catalog_semantics(contracts: list[dict[str, Any]]) -> None:
        ids = [(item["io_contract_id"], item["io_contract_version"]) for item in contracts]
        if len(ids) != len(set(ids)):
            raise WorkNodeInputBindingError(
                "IO_CONTRACT_CATALOG_AMBIGUOUS",
                "The Catalog repeats an I/O contract identity",
            )
        consumers = [
            (item["consumer"]["capability_id"], item["consumer"]["capability_version"])
            for item in contracts
        ]
        if len(consumers) != len(set(consumers)):
            raise WorkNodeInputBindingError(
                "IO_CONTRACT_CATALOG_AMBIGUOUS",
                "The Catalog maps one consumer to multiple contracts",
            )
        semantics: dict[tuple[str, str, str], tuple[str, str, str]] = {}
        for contract in contracts:
            producer = contract["producer"]
            for output in producer["output_contract"]:
                key = (
                    producer["capability_id"],
                    producer["capability_version"],
                    output["artifact_type"],
                )
                value = (
                    output["semantic_type"],
                    output["media_type"],
                    output["analysis_unit"],
                )
                if key in semantics and semantics[key] != value:
                    raise WorkNodeInputBindingError(
                        "M4C_CONTRACT_NOT_SUPPORTED",
                        "The Catalog assigns conflicting producer output semantics",
                    )
                semantics[key] = value


class WorkNodeInputBindingBuilder:
    """Rebuild one deterministic dependent-input candidate from frozen authority."""

    def __init__(
        self,
        runs_root: Path,
        *,
        capability_registry: CapabilityRegistry,
        io_catalog: WorkNodeIOContractCatalog | None = None,
    ) -> None:
        self._root = runs_root.expanduser().resolve()
        self._capabilities = capability_registry
        self._catalog = io_catalog or WorkNodeIOContractCatalog(capability_registry)
        self._plans = ResearchPlanStore(self._root)
        self._schema_path = (
            resource_root()
            / "schemas"
            / "work_node_input_binding.schema.json"
        )

    def build(
        self,
        *,
        snapshot: Any,
        consumer_node: WorkNode,
        scope_binding: Mapping[str, Any],
    ) -> dict[str, Any]:
        plan: ResearchPlanGraph = snapshot.current_plan
        history = snapshot.current_history
        contract = self._catalog.for_consumer(
            consumer_node.capability_id,
            consumer_node.capability_version,
        )
        blockers: list[str] = []
        checks: list[dict[str, str]] = []
        dependencies = list(consumer_node.dependencies)
        source_bundles: list[dict[str, Any]] = []
        provenance = {
            "classification": "UNKNOWN",
            "resource_ids": [],
            "source": "IO_CONTRACT_AND_VERIFIED_STAGE",
        }

        if len(dependencies) != 1:
            blockers.append("DEPENDENCY_CARDINALITY_MISMATCH")
            checks.append({"check_id": "direct_dependency_cardinality", "status": "BLOCKED"})
        else:
            checks.append({"check_id": "direct_dependency_cardinality", "status": "PASS"})
            producer_id = dependencies[0]
            producer_runtime = history.state.node(producer_id)
            if producer_runtime.completion_artifact is None:
                blockers.append("DEPENDENCY_COMPLETION_ABSENT")
            else:
                source, source_blockers, source_checks, provenance = self._build_source_bundle(
                    snapshot=snapshot,
                    consumer_node=consumer_node,
                    producer_id=producer_id,
                    completion_artifact=producer_runtime.completion_artifact.to_dict(),
                    contract=contract,
                )
                blockers.extend(source_blockers)
                checks.extend(source_checks)
                if source is not None:
                    source_bundles.append(source)

        event_head = history.events[-1] if history.events else None
        classification = provenance["classification"]
        passport = {
            "status": (
                "NOT_REQUIRED" if classification == "LOCAL_TEST" else "REQUIRED_BUT_UNAVAILABLE"
            ),
            "intended_use": None,
            "dataset_passport_artifact": None,
        }
        payload: dict[str, Any] = {
            "schema_version": "1.0.0",
            "work_node_input_binding_id": "",
            "binding_status": "BLOCKED" if blockers else "PASS",
            "task_id": plan.task_id,
            "plan_id": plan.plan_id,
            "plan_version": plan.plan_version,
            "plan_artifact": dict(snapshot.current_plan_artifact),
            "lineage_plan_ids": list(snapshot.lineage_plan_ids),
            "plan_execution_event_count": len(history.events),
            "plan_execution_event_head_id": event_head.event_id if event_head else None,
            "plan_execution_event_head_sha256": (
                _sha256_object(event_head.to_dict()) if event_head else None
            ),
            "consumer_work_node_id": consumer_node.work_node_id,
            "consumer_work_node_sha256": work_node_sha256(
                consumer_node,
                plan_schema_version=plan.schema_version,
            ),
            "consumer_capability_id": consumer_node.capability_id,
            "consumer_capability_version": consumer_node.capability_version,
            "capability_registry_sha256": self._capabilities.registry_sha256,
            "io_contract_id": contract["io_contract_id"],
            "io_contract_version": contract["io_contract_version"],
            "io_contract_sha256": contract["io_contract_sha256"],
            "scope_binding": dict(scope_binding),
            "direct_dependency_work_node_ids": dependencies,
            "source_bundle_bindings": source_bundles,
            "provenance": provenance,
            "dataset_passport_admission": passport,
            "validation_receipt": {
                "checks": checks or [{"check_id": "binding_candidate", "status": "BLOCKED"}],
                "blocker_codes": sorted(set(blockers)),
            },
        }
        payload["work_node_input_binding_id"] = (
            "input_binding_" + _sha256_object(payload)[:16]
        )
        _validate_schema(self._schema_path, payload)
        validate_work_node_input_binding_identity(payload)
        return payload

    def _build_source_bundle(
        self,
        *,
        snapshot: Any,
        consumer_node: WorkNode,
        producer_id: str,
        completion_artifact: Mapping[str, Any],
        contract: Mapping[str, Any],
    ) -> tuple[dict[str, Any] | None, list[str], list[dict[str, str]], dict[str, Any]]:
        blockers: list[str] = []
        checks: list[dict[str, str]] = []
        completion = _load_json_reference(
            self._root,
            completion_artifact,
            expected_type="work_node_completion",
        )
        producer_plan_id = str(completion.get("plan_id", ""))
        source_histories = [
            item for item in snapshot.histories if item.plan.plan_id == producer_plan_id
        ]
        if len(source_histories) != 1:
            raise WorkNodeInputBindingError(
                "DEPENDENCY_COMPLETION_LINEAGE_UNTRUSTED",
                "The completion source Plan is absent or duplicated in the locked lineage",
            )
        source_history = source_histories[0]
        producer_nodes = [
            node for node in source_history.plan.nodes if node.work_node_id == producer_id
        ]
        if len(producer_nodes) != 1:
            raise WorkNodeInputBindingError(
                "DEPENDENCY_COMPLETION_LINEAGE_UNTRUSTED",
                "The producer WorkNode is absent or duplicated in its source Plan",
            )
        producer = producer_nodes[0]
        allowed = contract["source_bundle_slots"][0]["allowed_producer"]
        if (
            producer.capability_id != allowed["capability_id"]
            or producer.capability_version != allowed["capability_version"]
            or completion.get("capability_id") != producer.capability_id
            or completion.get("capability_version") != producer.capability_version
            or completion.get("outcome") != "APPROVED"
            or completion.get("work_node_id") != producer_id
        ):
            blockers.append("PRODUCER_CAPABILITY_OR_TERMINAL_MISMATCH")
            checks.append({"check_id": "producer_identity_and_terminal", "status": "BLOCKED"})
        else:
            checks.append({"check_id": "producer_identity_and_terminal", "status": "PASS"})

        stage_ref = _required_reference(completion, "stage_manifest")
        final_ref = _required_reference(completion, "final_manifest")
        final_index_ref = _required_reference(completion, "final_artifact_index")
        stage = _load_json_reference(self._root, stage_ref, expected_type="analysis_stage_manifest")
        final = _load_json_reference(self._root, final_ref, expected_type="analysis_final_manifest")
        _load_json_reference(
            self._root,
            final_index_ref,
            expected_type="analysis_final_artifact_index",
        )
        if (
            stage.get("analysis_id") != completion.get("analysis_id")
            or stage.get("workflow_id") != producer.capability_id
            or stage.get("workflow_version") != producer.capability_version
            or final.get("status") != "APPROVED"
            or final.get("stage_manifest_sha256") != stage_ref["sha256"]
        ):
            raise WorkNodeInputBindingError(
                "DEPENDENCY_COMPLETION_SOURCES_UNTRUSTED",
                "The producer completion, stage and final identities differ",
            )

        artifacts = stage.get("artifacts")
        if not isinstance(artifacts, list) or not all(isinstance(item, Mapping) for item in artifacts):
            raise WorkNodeInputBindingError(
                "PRODUCER_STAGE_UNTRUSTED",
                "The producer stage has no valid Artifact list",
            )
        workflow_refs = [
            dict(item) for item in artifacts if item.get("artifact_type") == "analysis_workflow_contract"
        ]
        if len(workflow_refs) != 1:
            blockers.append("PRODUCER_WORKFLOW_CONTRACT_AMBIGUOUS")
            workflow_ref = None
        else:
            workflow_ref = workflow_refs[0]
            workflow = _load_json_reference(
                self._root,
                workflow_ref,
                expected_type="analysis_workflow_contract",
            )
            if (
                workflow.get("workflow_id") != producer.capability_id
                or workflow.get("version") != producer.capability_version
            ):
                blockers.append("PRODUCER_WORKFLOW_CONTRACT_MISMATCH")

        slot = contract["source_bundle_slots"][0]
        output_by_type = {
            item["artifact_type"]: item for item in contract["producer"]["output_contract"]
        }
        selected: list[dict[str, Any]] = []
        unit = str(stage.get("analysis_unit", ""))
        if unit != slot["analysis_unit"]:
            blockers.append("ANALYSIS_UNIT_MISMATCH")
        for spec in slot["artifact_specs"]:
            matches = [
                dict(item) for item in artifacts if item.get("artifact_type") == spec["artifact_type"]
            ]
            if len(matches) != 1:
                blockers.append("REQUIRED_PRODUCER_ARTIFACT_CARDINALITY_MISMATCH")
                continue
            reference = matches[0]
            _verify_reference(self._root, reference)
            output = output_by_type[spec["artifact_type"]]
            if (
                reference["media_type"] != spec["media_type"]
                or output["semantic_type"] != spec["semantic_type"]
                or output["analysis_unit"] != unit
            ):
                blockers.append("PRODUCER_ARTIFACT_SEMANTIC_MISMATCH")
                continue
            selected.append(
                {
                    "artifact": reference,
                    "semantic_type": spec["semantic_type"],
                    "producer_analysis_unit": unit,
                    "consumer_analysis_unit": slot["analysis_unit"],
                    "cardinality": 1,
                }
            )
        checks.append(
            {
                "check_id": "required_artifact_mapping",
                "status": "PASS" if len(selected) == len(slot["artifact_specs"]) else "BLOCKED",
            }
        )
        producer_descriptor = _descriptors(
            self._capabilities,
            {"capability_id": producer.capability_id, "capability_version": producer.capability_version},
        )[0]
        consumer_descriptor = _descriptors(
            self._capabilities,
            {"capability_id": consumer_node.capability_id, "capability_version": consumer_node.capability_version},
        )[0]
        semantic_types = {item["semantic_type"] for item in slot["artifact_specs"]}
        checks.append(
            {
                "check_id": "producer_descriptor_output_consistency",
                "status": (
                    "PASS"
                    if semantic_types.issubset(set(producer_descriptor.output_types))
                    else "NOT_DECLARED"
                ),
            }
        )
        checks.append(
            {
                "check_id": "consumer_descriptor_input_consistency",
                "status": (
                    "PASS"
                    if semantic_types.issubset(set(consumer_descriptor.input_types))
                    else "NOT_DECLARED"
                ),
            }
        )

        declared_classification = contract["provenance_classification"]
        resource_id = stage.get("resource_id")
        resource_ids = [str(resource_id)] if isinstance(resource_id, str) and resource_id else []
        classification = declared_classification if resource_ids else "UNKNOWN"
        if resource_ids:
            if declared_classification == "REGISTERED_PUBLIC" and (
                len(resource_ids) != 1
                or resource_ids[0] not in producer_descriptor.resource_ids
            ):
                blockers.append("PRODUCER_PROVENANCE_CONFLICT")
            if declared_classification == "LOCAL_TEST" and (
                producer_descriptor.network_required
                or producer_descriptor.resource_ids
                or len(resource_ids) != 1
                or not resource_ids[0].startswith("local.")
            ):
                blockers.append("PRODUCER_PROVENANCE_CONFLICT")
        provenance = {
            "classification": classification,
            "resource_ids": resource_ids,
            "source": "IO_CONTRACT_AND_VERIFIED_STAGE",
        }
        checks.append(
            {
                "check_id": "producer_provenance",
                "status": "BLOCKED" if "PRODUCER_PROVENANCE_CONFLICT" in blockers else "PASS",
            }
        )

        try:
            source_plan, source_plan_artifact = self._plans.load_with_artifact(
                task_id=source_history.plan.task_id,
                plan_id=source_history.plan.plan_id,
            )
        except ResearchPlanStoreError as error:
            raise WorkNodeInputBindingError(
                "PRODUCER_PLAN_UNTRUSTED",
                "The producer Plan Artifact cannot be replayed",
            ) from error
        inherited = next(
            (
                record.to_dict()
                for record in snapshot.current_plan.inherited_completion_records
                if record.work_node_id == producer_id
                and record.ancestor_plan_id == source_plan.plan_id
            ),
            None,
        )
        if source_plan.plan_id != snapshot.current_plan.plan_id and inherited is None:
            raise WorkNodeInputBindingError(
                "DEPENDENCY_COMPLETION_LINEAGE_UNTRUSTED",
                "An ancestor completion lacks the current Plan inheritance record",
            )
        source = None
        if workflow_ref is not None:
            source = {
                "slot_name": slot["slot_name"],
                "producer_work_node_id": producer_id,
                "producer_work_node_sha256": work_node_sha256(
                    producer,
                    plan_schema_version=source_plan.schema_version,
                ),
                "producer_capability_id": producer.capability_id,
                "producer_capability_version": producer.capability_version,
                "producer_plan_id": source_plan.plan_id,
                "producer_plan_version": source_plan.plan_version,
                "producer_plan_artifact": source_plan_artifact,
                "producer_plan_registry_version": source_plan.registry_version,
                "inherited_completion_record": inherited,
                "completion": dict(completion_artifact),
                "stage_manifest": stage_ref,
                "final_manifest": final_ref,
                "final_artifact_index": final_index_ref,
                "workflow_contract": workflow_ref,
                "selected_artifacts": selected,
                "adapter_projection": {"analysis_id": completion["analysis_id"]},
            }
        return source, blockers, checks, provenance


class WorkNodeInputBindingStore:
    """Persist immutable binding candidates and deep-verify every frozen reference."""

    def __init__(
        self,
        runs_root: Path,
        *,
        contract_root: Path | None = None,
    ) -> None:
        self._root = runs_root.expanduser().resolve()
        self._contract_root = (
            contract_root.expanduser().resolve()
            if contract_root is not None
            else Path(__file__).resolve().parents[3]
            / "contracts"
            / "work_node_io"
        )
        self._schema_path = (
            resource_root()
            / "schemas"
            / "work_node_input_binding.schema.json"
        )

    def persist(self, binding: Mapping[str, Any]) -> dict[str, Any]:
        payload = dict(binding)
        _validate_schema(self._schema_path, payload)
        validate_work_node_input_binding_identity(payload)
        task_id = str(payload["task_id"])
        binding_id = str(payload["work_node_input_binding_id"])
        _validate_path_identity(task_id, binding_id)
        content = _canonical_bytes(payload)
        _reject_credentials(content)
        _deep_verify_artifact_references(self._root, payload)
        _verify_frozen_binding_sources(
            self._root,
            payload,
            contract_root=self._contract_root,
        )
        task_root = self._root / task_id
        _assert_private_directory(task_root, "task root")
        store_root = task_root / "work_node_input_bindings"
        existed = store_root.exists()
        try:
            store_root.mkdir(mode=0o700, exist_ok=True)
            if not existed:
                os.chmod(store_root, 0o700)
        except OSError as error:
            raise WorkNodeInputBindingError(
                "INPUT_BINDING_STORAGE_UNSAFE",
                "Cannot create the input-binding root",
            ) from error
        _assert_private_directory(store_root, "input-binding root")
        target = store_root / binding_id
        with FileLock(
            store_root / ".work_node_input_bindings.lock",
            error_type=WorkNodeInputBindingError,
            invalid_lock_message="The input-binding lock is unsafe",
        ):
            if target.exists():
                stored, reference = self.load(task_id=task_id, binding_id=binding_id)
                if stored != payload:
                    raise WorkNodeInputBindingError(
                        "INPUT_BINDING_ID_COLLISION",
                        "The input-binding ID already binds different content",
                    )
                return reference
            staging = Path(tempfile.mkdtemp(prefix=".binding_staging_", dir=store_root))
            os.chmod(staging, 0o700)
            try:
                write_private(staging / "work_node_input_binding.json", content)
                fsync_directory(staging)
                os.rename(staging, target)
                fsync_directory(store_root)
            except OSError as error:
                raise WorkNodeInputBindingError(
                    "INPUT_BINDING_PERSISTENCE_FAILED",
                    "Cannot atomically persist the input binding",
                ) from error
            finally:
                if staging.exists():
                    shutil.rmtree(staging)
        return artifact_reference(
            artifact_type="work_node_input_binding",
            relative_path=(target / "work_node_input_binding.json").relative_to(self._root).as_posix(),
            content=content,
        )

    def load(self, *, task_id: str, binding_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
        _validate_path_identity(task_id, binding_id)
        task_root = self._root / task_id
        store_root = task_root / "work_node_input_bindings"
        _assert_private_directory(task_root, "task root")
        _assert_private_directory(store_root, "input-binding root")
        target = store_root / binding_id
        _assert_private_directory(target, "input-binding bundle")
        try:
            names = {path.name for path in target.iterdir()}
        except OSError as error:
            raise WorkNodeInputBindingError(
                "INPUT_BINDING_UNTRUSTED",
                "Cannot enumerate the input-binding bundle",
            ) from error
        if names != {"work_node_input_binding.json"}:
            raise WorkNodeInputBindingError(
                "INPUT_BINDING_UNTRUSTED",
                "The input-binding bundle has unexpected files",
            )
        path = target / "work_node_input_binding.json"
        _assert_private_regular_file(path, "input binding")
        try:
            content = path.read_bytes()
            payload = json.loads(content)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
            raise WorkNodeInputBindingError(
                "INPUT_BINDING_UNTRUSTED",
                "Cannot read the input binding",
            ) from error
        if not isinstance(payload, dict) or content != _canonical_bytes(payload):
            raise WorkNodeInputBindingError(
                "INPUT_BINDING_UNTRUSTED",
                "The input binding is not canonical JSON",
            )
        _validate_schema(self._schema_path, payload)
        validate_work_node_input_binding_identity(payload)
        if payload["task_id"] != task_id or payload["work_node_input_binding_id"] != binding_id:
            raise WorkNodeInputBindingError(
                "INPUT_BINDING_UNTRUSTED",
                "The input-binding identity differs from its path",
            )
        _deep_verify_artifact_references(self._root, payload)
        _verify_frozen_binding_sources(
            self._root,
            payload,
            contract_root=self._contract_root,
        )
        reference = artifact_reference(
            artifact_type="work_node_input_binding",
            relative_path=path.relative_to(self._root).as_posix(),
            content=content,
        )
        return payload, reference


def validate_work_node_input_binding_identity(payload: Mapping[str, Any]) -> None:
    identity = dict(payload)
    stored = identity.get("work_node_input_binding_id")
    identity["work_node_input_binding_id"] = ""
    expected = "input_binding_" + _sha256_object(identity)[:16]
    if stored != expected:
        raise WorkNodeInputBindingError(
            "INPUT_BINDING_IDENTITY_MISMATCH",
            "The input-binding identity failed deterministic replay",
        )


def _reject_unsupported_contract_shape(payload: Mapping[str, Any]) -> None:
    slots = payload.get("source_bundle_slots")
    if (
        payload.get("external_inputs_allowed") is not False
        or not isinstance(slots, list)
        or len(slots) != 1
        or not isinstance(slots[0], Mapping)
        or slots[0].get("cardinality") != 1
    ):
        raise WorkNodeInputBindingError(
            "M4C_CONTRACT_NOT_SUPPORTED",
            "M4c supports one scalar source slot and no external inputs",
        )
    specs = slots[0].get("artifact_specs")
    if (
        not isinstance(specs, list)
        or not specs
        or any(
            not isinstance(item, Mapping) or item.get("cardinality") != 1
            for item in specs
        )
    ):
        raise WorkNodeInputBindingError(
            "M4C_CONTRACT_NOT_SUPPORTED",
            "M4c supports only scalar required Artifact specifications",
        )


def _descriptors(registry: CapabilityRegistry, endpoint: Mapping[str, Any]) -> list[Any]:
    return [
        item
        for item in registry.capabilities()
        if item.capability_id == endpoint["capability_id"]
        and item.version == endpoint["capability_version"]
    ]


def _required_reference(payload: Mapping[str, Any], field: str) -> dict[str, Any]:
    value = payload.get(field)
    if not isinstance(value, Mapping) or set(value) != _ARTIFACT_KEYS:
        raise WorkNodeInputBindingError(
            "DEPENDENCY_COMPLETION_SOURCES_UNTRUSTED",
            f"The producer completion omitted {field}",
        )
    return dict(value)


def _load_json_reference(
    root: Path,
    reference: Mapping[str, Any],
    *,
    expected_type: str,
) -> dict[str, Any]:
    if reference.get("artifact_type") != expected_type or reference.get("media_type") != "application/json":
        raise WorkNodeInputBindingError(
            "ARTIFACT_REFERENCE_UNTRUSTED",
            f"Expected {expected_type}",
        )
    path = _verify_reference(root, reference)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise WorkNodeInputBindingError(
            "ARTIFACT_REFERENCE_UNTRUSTED",
            f"Cannot read {expected_type}",
        ) from error
    if not isinstance(payload, dict):
        raise WorkNodeInputBindingError(
            "ARTIFACT_REFERENCE_UNTRUSTED",
            f"{expected_type} is not a JSON object",
        )
    return payload


def _verify_reference(root: Path, reference: Mapping[str, Any]) -> Path:
    if set(reference) != _ARTIFACT_KEYS:
        raise WorkNodeInputBindingError(
            "ARTIFACT_REFERENCE_UNTRUSTED",
            key_error("Artifact reference", reference, _ARTIFACT_KEYS),
        )
    relative = Path(str(reference["relative_path"]))
    if relative.is_absolute() or ".." in relative.parts or relative.as_posix() != str(reference["relative_path"]):
        raise WorkNodeInputBindingError(
            "ARTIFACT_REFERENCE_UNTRUSTED",
            "Artifact reference path is unsafe",
        )
    path = root / relative
    current = root
    for part in relative.parts[:-1]:
        current = current / part
        if current.is_symlink() or not current.is_dir():
            raise WorkNodeInputBindingError(
                "ARTIFACT_REFERENCE_UNTRUSTED",
                "Artifact reference parent is missing or unsafe",
            )
    _assert_private_regular_file(path, "bound Artifact")
    try:
        content = path.read_bytes()
    except OSError as error:
        raise WorkNodeInputBindingError(
            "ARTIFACT_REFERENCE_UNTRUSTED",
            "Cannot read a bound Artifact",
        ) from error
    if len(content) != reference["byte_size"] or hashlib.sha256(content).hexdigest() != reference["sha256"]:
        raise WorkNodeInputBindingError(
            "ARTIFACT_REFERENCE_UNTRUSTED",
            "A bound Artifact changed",
        )
    return path


def _deep_verify_artifact_references(root: Path, payload: Any) -> None:
    if isinstance(payload, Mapping):
        if set(payload) == _ARTIFACT_KEYS:
            _verify_reference(root, payload)
            return
        for value in payload.values():
            _deep_verify_artifact_references(root, value)
    elif isinstance(payload, list):
        for value in payload:
            _deep_verify_artifact_references(root, value)


def _verify_frozen_binding_sources(
    root: Path,
    payload: Mapping[str, Any],
    *,
    contract_root: Path,
) -> None:
    """Rebuild frozen Plan/completion/stage/final relationships on reload."""

    contract = _load_frozen_io_contract(contract_root, payload)
    current_plan_payload = _load_json_reference(
        root,
        payload["plan_artifact"],
        expected_type="research_plan_graph",
    )
    try:
        current_plan = ResearchPlanGraph.from_dict(current_plan_payload)
    except (KeyError, TypeError, ValueError) as error:
        raise WorkNodeInputBindingError(
            "INPUT_BINDING_UNTRUSTED",
            "The bound current Plan cannot be reconstructed",
        ) from error
    if (
        current_plan.task_id != payload["task_id"]
        or current_plan.plan_id != payload["plan_id"]
        or current_plan.plan_version != payload["plan_version"]
        or current_plan.plan_id not in payload["lineage_plan_ids"]
    ):
        raise WorkNodeInputBindingError(
            "INPUT_BINDING_UNTRUSTED",
            "The bound current Plan identity differs from the binding",
        )
    consumers = [
        node
        for node in current_plan.nodes
        if node.work_node_id == payload["consumer_work_node_id"]
    ]
    if len(consumers) != 1:
        raise WorkNodeInputBindingError(
            "INPUT_BINDING_UNTRUSTED",
            "The bound consumer is absent or duplicated in the current Plan",
        )
    consumer = consumers[0]
    if (
        consumer.capability_id != payload["consumer_capability_id"]
        or consumer.capability_version != payload["consumer_capability_version"]
        or work_node_sha256(
            consumer,
            plan_schema_version=current_plan.schema_version,
        )
        != payload["consumer_work_node_sha256"]
        or list(consumer.dependencies)
        != payload["direct_dependency_work_node_ids"]
        or contract["consumer"]
        != {
            "capability_id": consumer.capability_id,
            "capability_version": consumer.capability_version,
        }
    ):
        raise WorkNodeInputBindingError(
            "INPUT_BINDING_UNTRUSTED",
            "The frozen consumer identity or dependency order differs",
        )

    source_ids: list[str] = []
    observed_resource_ids: list[str] = []
    for source in payload["source_bundle_bindings"]:
        source_plan_payload = _load_json_reference(
            root,
            source["producer_plan_artifact"],
            expected_type="research_plan_graph",
        )
        try:
            source_plan = ResearchPlanGraph.from_dict(source_plan_payload)
        except (KeyError, TypeError, ValueError) as error:
            raise WorkNodeInputBindingError(
                "INPUT_BINDING_UNTRUSTED",
                "A frozen producer Plan cannot be reconstructed",
            ) from error
        producers = [
            node
            for node in source_plan.nodes
            if node.work_node_id == source["producer_work_node_id"]
        ]
        if len(producers) != 1:
            raise WorkNodeInputBindingError(
                "INPUT_BINDING_UNTRUSTED",
                "A frozen producer is absent or duplicated",
            )
        producer = producers[0]
        if (
            source_plan.task_id != payload["task_id"]
            or source_plan.plan_id != source["producer_plan_id"]
            or source_plan.plan_version != source["producer_plan_version"]
            or source_plan.registry_version
            != source["producer_plan_registry_version"]
            or producer.capability_id != source["producer_capability_id"]
            or producer.capability_version
            != source["producer_capability_version"]
            or work_node_sha256(
                producer,
                plan_schema_version=source_plan.schema_version,
            )
            != source["producer_work_node_sha256"]
            or contract["producer"]["capability_id"]
            != producer.capability_id
            or contract["producer"]["capability_version"]
            != producer.capability_version
        ):
            raise WorkNodeInputBindingError(
                "INPUT_BINDING_UNTRUSTED",
                "A frozen producer Plan or WorkNode identity differs",
            )

        completion = _load_json_reference(
            root,
            source["completion"],
            expected_type="work_node_completion",
        )
        if (
            completion.get("plan_id") != source_plan.plan_id
            or completion.get("plan_version") != source_plan.plan_version
            or completion.get("work_node_id") != producer.work_node_id
            or completion.get("capability_id") != producer.capability_id
            or completion.get("capability_version")
            != producer.capability_version
            or completion.get("outcome") != "APPROVED"
            or completion.get("stage_manifest") != source["stage_manifest"]
            or completion.get("final_manifest") != source["final_manifest"]
            or completion.get("final_artifact_index")
            != source["final_artifact_index"]
        ):
            raise WorkNodeInputBindingError(
                "INPUT_BINDING_UNTRUSTED",
                "A frozen completion differs from its producer source bundle",
            )
        stage = _load_json_reference(
            root,
            source["stage_manifest"],
            expected_type="analysis_stage_manifest",
        )
        final = _load_json_reference(
            root,
            source["final_manifest"],
            expected_type="analysis_final_manifest",
        )
        _load_json_reference(
            root,
            source["final_artifact_index"],
            expected_type="analysis_final_artifact_index",
        )
        workflow = _load_json_reference(
            root,
            source["workflow_contract"],
            expected_type="analysis_workflow_contract",
        )
        stage_artifacts = stage.get("artifacts")
        selected_references = [
            item["artifact"] for item in source["selected_artifacts"]
        ]
        slot = contract["source_bundle_slots"][0]
        specs = slot["artifact_specs"]
        selected_semantics_match = (
            source["slot_name"] == slot["slot_name"]
            and len(source["selected_artifacts"]) == len(specs)
            and all(
                selected["artifact"]["artifact_type"] == spec["artifact_type"]
                and selected["artifact"]["media_type"] == spec["media_type"]
                and selected["semantic_type"] == spec["semantic_type"]
                and selected["producer_analysis_unit"] == slot["analysis_unit"]
                and selected["consumer_analysis_unit"] == slot["analysis_unit"]
                and selected["cardinality"] == spec["cardinality"] == 1
                for selected, spec in zip(
                    source["selected_artifacts"],
                    specs,
                    strict=True,
                )
            )
        )
        if (
            stage.get("analysis_id") != completion.get("analysis_id")
            or stage.get("workflow_id") != producer.capability_id
            or stage.get("workflow_version") != producer.capability_version
            or not isinstance(stage_artifacts, list)
            or source["workflow_contract"] not in stage_artifacts
            or not all(
                reference in stage_artifacts for reference in selected_references
            )
            or final.get("status") != "APPROVED"
            or final.get("stage_manifest_sha256")
            != source["stage_manifest"]["sha256"]
            or workflow.get("workflow_id") != producer.capability_id
            or workflow.get("version") != producer.capability_version
            or source["adapter_projection"].get("analysis_id")
            != completion.get("analysis_id")
            or stage.get("analysis_unit") != slot["analysis_unit"]
            or not selected_semantics_match
        ):
            raise WorkNodeInputBindingError(
                "INPUT_BINDING_UNTRUSTED",
                "The frozen stage, final, workflow, or selected Artifact relation differs",
            )

        resource_id = stage.get("resource_id")
        observed_resource_ids = (
            [resource_id]
            if isinstance(resource_id, str) and resource_id
            else []
        )

        inherited = source["inherited_completion_record"]
        if source_plan.plan_id == current_plan.plan_id:
            if inherited is not None:
                raise WorkNodeInputBindingError(
                    "INPUT_BINDING_UNTRUSTED",
                    "A current-Plan completion cannot claim inheritance",
                )
        elif inherited not in [
            record.to_dict() for record in current_plan.inherited_completion_records
        ]:
            raise WorkNodeInputBindingError(
                "INPUT_BINDING_UNTRUSTED",
                "An ancestor completion lacks exact current-Plan inheritance proof",
            )
        source_ids.append(producer.work_node_id)

    if payload["binding_status"] == "PASS" and source_ids != list(
        payload["direct_dependency_work_node_ids"]
    ):
        raise WorkNodeInputBindingError(
            "INPUT_BINDING_UNTRUSTED",
            "A PASS binding does not represent every direct dependency exactly once",
        )
    expected_classification = (
        contract["provenance_classification"]
        if observed_resource_ids
        else "UNKNOWN"
    )
    expected_passport = (
        "NOT_REQUIRED"
        if expected_classification == "LOCAL_TEST"
        else "REQUIRED_BUT_UNAVAILABLE"
    )
    if (
        payload["provenance"]["classification"] != expected_classification
        or payload["provenance"]["resource_ids"] != observed_resource_ids
        or payload["dataset_passport_admission"]["status"]
        != expected_passport
    ):
        raise WorkNodeInputBindingError(
            "INPUT_BINDING_UNTRUSTED",
            "Frozen provenance or DatasetPassport admission differs from the stage",
        )


def _load_frozen_io_contract(
    contract_root: Path,
    binding: Mapping[str, Any],
) -> dict[str, Any]:
    matches: list[dict[str, Any]] = []
    try:
        paths = sorted(contract_root.glob("*.json"))
        for path in paths:
            candidate = json.loads(path.read_text(encoding="utf-8"))
            if (
                isinstance(candidate, dict)
                and candidate.get("io_contract_id") == binding["io_contract_id"]
                and candidate.get("io_contract_version")
                == binding["io_contract_version"]
                and candidate.get("io_contract_sha256")
                == binding["io_contract_sha256"]
            ):
                matches.append(candidate)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise WorkNodeInputBindingError(
            "INPUT_BINDING_UNTRUSTED",
            "The frozen I/O contract cannot be read",
        ) from error
    if len(matches) != 1 or _io_contract_sha256(matches[0]) != binding[
        "io_contract_sha256"
    ]:
        raise WorkNodeInputBindingError(
            "INPUT_BINDING_UNTRUSTED",
            "The exact frozen I/O contract is absent, duplicated, or changed",
        )
    return matches[0]


def _io_contract_sha256(contract: Mapping[str, Any]) -> str:
    identity = dict(contract)
    identity["io_contract_sha256"] = ""
    return _sha256_object(identity)


def _sha256_object(payload: Mapping[str, Any]) -> str:
    return hashlib.sha256(_canonical_bytes(payload)).hexdigest()


def _canonical_bytes(payload: Mapping[str, Any]) -> bytes:
    try:
        return canonical_json_bytes(
            payload,
            error_type=ValueError,
            error_message="Cannot canonicalize M4c identity",
        )
    except ValueError as error:
        raise WorkNodeInputBindingError(
            "M4C_IDENTITY_NOT_CANONICAL",
            "Cannot canonicalize M4c identity",
        ) from error


def _validate_schema(path: Path, payload: Mapping[str, Any]) -> None:
    try:
        schema = json.loads(path.read_text(encoding="utf-8"))
        check_schema(schema)
        Draft202012Validator(schema, format_checker=FormatChecker()).validate(dict(payload))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, SchemaError) as error:
        raise WorkNodeInputBindingError(
            "INPUT_BINDING_SCHEMA_UNAVAILABLE",
            "The input-binding Schema cannot be loaded",
        ) from error
    except ValidationError as error:
        raise WorkNodeInputBindingError(
            "INPUT_BINDING_INVALID",
            f"The input binding is invalid: {error.message}",
        ) from error


def _validate_path_identity(task_id: str, binding_id: str) -> None:
    if not _TASK_ID_PATTERN.fullmatch(task_id) or ".." in task_id or not _BINDING_ID_PATTERN.fullmatch(binding_id):
        raise WorkNodeInputBindingError(
            "INPUT_BINDING_IDENTITY_INVALID",
            "The input-binding path identity is invalid",
        )


def _reject_credentials(content: bytes) -> None:
    reject_sensitive_json_fields(
        content,
        error_type=WorkNodeInputBindingError,
        invalid_json_message="The input binding is not valid JSON",
        sensitive_field_message="The input binding contains a credential field",
        nesting_message="The input binding nesting is too deep",
    )


def _assert_private_directory(path: Path, label: str) -> None:
    if path.is_symlink():
        raise WorkNodeInputBindingError("INPUT_BINDING_STORAGE_UNSAFE", f"The {label} cannot be a symlink")
    try:
        metadata = path.stat()
    except OSError as error:
        raise WorkNodeInputBindingError("INPUT_BINDING_STORAGE_UNSAFE", f"The {label} is absent") from error
    if not stat.S_ISDIR(metadata.st_mode) or stat.S_IMODE(metadata.st_mode) & 0o077:
        raise WorkNodeInputBindingError("INPUT_BINDING_STORAGE_UNSAFE", f"The {label} is not private")


def _assert_private_regular_file(path: Path, label: str) -> None:
    if path.is_symlink():
        raise WorkNodeInputBindingError("INPUT_BINDING_STORAGE_UNSAFE", f"The {label} cannot be a symlink")
    try:
        metadata = path.stat()
    except OSError as error:
        raise WorkNodeInputBindingError("INPUT_BINDING_STORAGE_UNSAFE", f"The {label} is absent") from error
    if (
        not stat.S_ISREG(metadata.st_mode)
        or metadata.st_nlink != 1
        or stat.S_IMODE(metadata.st_mode) & 0o077
    ):
        raise WorkNodeInputBindingError(
            "INPUT_BINDING_STORAGE_UNSAFE",
            f"The {label} is not a private regular file",
        )
