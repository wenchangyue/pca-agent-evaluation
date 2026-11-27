"""Immutable persistence and deep verification for E2n scope contracts."""

from __future__ import annotations

import errno
import fcntl
import hashlib
import json
import os
import re
import shutil
import stat
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType
from typing import Any, BinaryIO, Self

from jsonschema import Draft202012Validator, FormatChecker
from jsonschema.exceptions import SchemaError, ValidationError

from pca_research_agent.analysis.registry import AnalysisWorkflowRegistry
from pca_research_agent.capabilities.registry import CapabilityRegistry
from pca_research_agent.decomposition.store import (
    TaskDecompositionBundleStore,
    TaskDecompositionBundleStoreError,
)
from pca_research_agent.planning.focus_store import (
    FocusedPlanCompilationBundle,
    FocusedPlanCompilationStore,
    FocusedPlanCompilationStoreError,
)
from pca_research_agent.planning.models import (
    ResearchPlanGraph,
    derive_root_plan_series_id,
)
from pca_research_agent.planning.runtime import (
    PlanExecutionError,
    PlanExecutionStore,
    WorkNodeEvent,
    WorkNodeEventType,
)
from pca_research_agent.planning.store import (
    ResearchPlanStore,
    ResearchPlanStoreError,
)
from pca_research_agent.resources import resource_root
from pca_research_agent.runtime.store_primitives import reject_sensitive_json_fields, write_private
from pca_research_agent.schema_validation import check_schema
from pca_research_agent.task_completion.delivery_scope import (
    FOCUSED_RECORD_PRODUCER_PAIRS,
    DeliveryScopeContractError,
    belongs_to_root_lineage,
    compile_delivery_scope_items,
)

DELIVERY_SCOPE_CONTRACT_ID_PATTERN = re.compile(r"^delivery_scope_contract_[0-9a-f]{16}$")
_TASK_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
_SENSITIVE_FIELD_NAMES_V1 = (
    "api_key",
    "apikey",
    "authorization",
    "email",
    "ncbi_api_key",
    "ncbi_email",
    "secret",
    "token",
)
_CONTRACT_FILENAME = "research_task_delivery_scope_contract.json"
_INDEX_FILENAME = "artifact_index.json"
_BUNDLE_FILENAMES = frozenset({_CONTRACT_FILENAME, _INDEX_FILENAME})
_VERSION_SOURCE_IDENTITY_FIELDS = (
    "task_id",
    "decomposition_bundle_id",
    "decomposition_bundle_artifact",
    "intent_id",
    "graph_id",
    "review_id",
    "root_plan_id",
    "root_plan_artifact",
    "plan_series_id",
    "focused_plan_compilation_id",
    "focused_plan_compilation_artifact",
    "execution_graph_id",
    "execution_review_id",
)


class DeliveryScopeContractStoreError(RuntimeError):
    """Raised when an E2n contract cannot be persisted or deeply verified."""


@dataclass(frozen=True, slots=True)
class DeliveryScopeContractBundle:
    task_id: str
    delivery_scope_contract_id: str
    contract: dict[str, Any]
    artifact_index: dict[str, Any]
    contract_artifact: dict[str, Any]
    artifact_index_artifact: dict[str, Any]


class DeliveryScopeContractStore:
    """Persist one canonical contract bundle without mutating its sources."""

    def __init__(
        self,
        runs_root: Path,
        *,
        capability_registry: CapabilityRegistry | None = None,
        workflow_registry: AnalysisWorkflowRegistry | None = None,
        now: Callable[[], datetime] | None = None,
    ) -> None:
        self._runs_root = runs_root.expanduser().resolve()
        capability_registry = capability_registry or CapabilityRegistry()
        workflow_registry = workflow_registry or AnalysisWorkflowRegistry(capability_registry)
        self._schema_root = resource_root() / "schemas"
        self._bundles = TaskDecompositionBundleStore(self._runs_root)
        self._plans = ResearchPlanStore(self._runs_root)
        self._execution = PlanExecutionStore(
            self._runs_root,
            capability_registry=capability_registry,
            workflow_registry=workflow_registry,
        )
        self._focused = FocusedPlanCompilationStore(
            self._runs_root,
            capability_registry=capability_registry,
            workflow_registry=workflow_registry,
        )
        self._now = now or (lambda: datetime.now(UTC))

    def persist(
        self,
        *,
        contract: Mapping[str, Any],
    ) -> DeliveryScopeContractBundle:
        payload = _json_object(contract)
        try:
            task_id = str(payload["task_id"])
            contract_id = str(payload["delivery_scope_contract_id"])
        except KeyError as error:
            raise DeliveryScopeContractStoreError(
                "Delivery-scope contract identity is absent"
            ) from error
        _validate_identity(task_id, contract_id)
        _assert_no_symlink_components(
            self._runs_root / task_id,
            runs_root=self._runs_root,
        )
        self._verify_contract(
            payload,
            enforce_current_root_inventory=True,
            read_only_verification=False,
        )
        target = self._contract_path(task_id, contract_id)
        contract_content = _canonical_json_bytes(payload)
        _reject_credentials(contract_content)
        contract_reference = _artifact_reference(
            artifact_type="research_task_delivery_scope_contract",
            relative_path=(target / _CONTRACT_FILENAME).relative_to(self._runs_root).as_posix(),
            content=contract_content,
        )
        persisted_at = _runtime_timestamp(self._now())
        if _parse_datetime(persisted_at) < _parse_datetime(str(payload["created_at_utc"])):
            raise DeliveryScopeContractStoreError(
                "Contract persistence time precedes contract creation"
            )
        index = _artifact_index(
            contract=payload,
            persisted_at_utc=persisted_at,
            contract_reference=contract_reference,
        )
        self._validate_schema(
            index,
            "research_task_delivery_scope_artifact_index.schema.json",
        )
        index_content = _canonical_json_bytes(index)
        _reject_credentials(index_content)

        task_root = self._runs_root / task_id
        _assert_existing_directory(task_root, runs_root=self._runs_root)
        delivery_root = task_root / "delivery_scope"
        _ensure_private_directory(delivery_root, runs_root=self._runs_root)
        contracts_root = delivery_root / "contracts"
        _ensure_private_directory(contracts_root, runs_root=self._runs_root)
        with _FileLock(delivery_root / ".delivery_scope.lock"):
            if target.exists():
                existing = self.load(
                    task_id=task_id,
                    delivery_scope_contract_id=contract_id,
                )
                if existing.contract != payload:
                    raise DeliveryScopeContractStoreError("Delivery-scope contract ID collision")
                return existing
            self._assert_no_successor_fork(payload, contracts_root=contracts_root)
            staging = Path(tempfile.mkdtemp(prefix=".scope_staging_", dir=contracts_root))
            os.chmod(staging, 0o700)
            try:
                _write_private(staging / _CONTRACT_FILENAME, contract_content)
                _write_private(staging / _INDEX_FILENAME, index_content)
                _fsync_directory(staging)
                os.rename(staging, target)
                _fsync_directory(contracts_root)
            except OSError as error:
                if error.errno in {errno.EEXIST, errno.ENOTEMPTY}:
                    existing = self.load(
                        task_id=task_id,
                        delivery_scope_contract_id=contract_id,
                    )
                    if existing.contract != payload:
                        raise DeliveryScopeContractStoreError(
                            "Delivery-scope contract ID collision"
                        )
                    return existing
                raise DeliveryScopeContractStoreError(
                    "Cannot persist delivery-scope contract"
                ) from error
            finally:
                if staging.exists():
                    shutil.rmtree(staging)
        return self.load(
            task_id=task_id,
            delivery_scope_contract_id=contract_id,
        )

    def load(
        self,
        *,
        task_id: str,
        delivery_scope_contract_id: str,
        enforce_current_root_inventory: bool = False,
        _read_only_verification: bool = False,
    ) -> DeliveryScopeContractBundle:
        _validate_identity(task_id, delivery_scope_contract_id)
        target = self._contract_path(task_id, delivery_scope_contract_id)
        _assert_no_symlink_components(target, runs_root=self._runs_root)
        _assert_private_directory(target)
        try:
            actual_names = {path.name for path in target.iterdir()}
        except OSError as error:
            raise DeliveryScopeContractStoreError(
                "Cannot enumerate delivery-scope contract bundle"
            ) from error
        if actual_names != _BUNDLE_FILENAMES:
            raise DeliveryScopeContractStoreError(
                "Delivery-scope bundle contains unindexed or missing files"
            )
        contract_path = target / _CONTRACT_FILENAME
        index_path = target / _INDEX_FILENAME
        contract, stored_contract_bytes = _read_json_artifact(contract_path)
        index, stored_index_bytes = _read_json_artifact(index_path)
        if (
            contract.get("task_id") != task_id
            or contract.get("delivery_scope_contract_id") != delivery_scope_contract_id
        ):
            raise DeliveryScopeContractStoreError(
                "Delivery-scope contract identity does not match its path"
            )
        contract_content = _canonical_json_bytes(contract)
        index_content = _canonical_json_bytes(index)
        if stored_contract_bytes != contract_content or stored_index_bytes != index_content:
            raise DeliveryScopeContractStoreError("Delivery-scope bundle is not canonical JSON")
        _reject_credentials(contract_content)
        _reject_credentials(index_content)
        self._verify_contract(
            contract,
            enforce_current_root_inventory=enforce_current_root_inventory,
            read_only_verification=_read_only_verification,
        )
        self._validate_schema(
            index,
            "research_task_delivery_scope_artifact_index.schema.json",
        )
        persisted_at = str(index["persisted_at_utc"])
        _validate_utc_datetime(persisted_at, "persisted_at_utc")
        if _parse_datetime(persisted_at) < _parse_datetime(str(contract["created_at_utc"])):
            raise DeliveryScopeContractStoreError(
                "Contract persistence time precedes contract creation"
            )
        contract_reference = _artifact_reference(
            artifact_type="research_task_delivery_scope_contract",
            relative_path=contract_path.relative_to(self._runs_root).as_posix(),
            content=contract_content,
        )
        expected_index = _artifact_index(
            contract=contract,
            persisted_at_utc=persisted_at,
            contract_reference=contract_reference,
        )
        if index != expected_index:
            raise DeliveryScopeContractStoreError(
                "Delivery-scope Artifact Index failed integrity check"
            )
        index_reference = _artifact_reference(
            artifact_type="research_task_delivery_scope_artifact_index",
            relative_path=index_path.relative_to(self._runs_root).as_posix(),
            content=index_content,
        )
        return DeliveryScopeContractBundle(
            task_id=task_id,
            delivery_scope_contract_id=delivery_scope_contract_id,
            contract=contract,
            artifact_index=index,
            contract_artifact=contract_reference,
            artifact_index_artifact=index_reference,
        )

    def successor_for_parent(
        self,
        *,
        task_id: str,
        parent_delivery_scope_contract_id: str,
    ) -> DeliveryScopeContractBundle | None:
        """Return the unique immutable successor of one exact parent, if present."""

        parent = self.load(
            task_id=task_id,
            delivery_scope_contract_id=parent_delivery_scope_contract_id,
        )
        contracts_root = self._contract_path(
            task_id,
            parent.delivery_scope_contract_id,
        ).parent
        delivery_root = contracts_root.parent
        with _FileLock(delivery_root / ".delivery_scope.lock"):
            successor_id = self._successor_id(
                task_id=task_id,
                parent_id=parent.delivery_scope_contract_id,
                contracts_root=contracts_root,
            )
            if successor_id is None:
                return None
            return self.load(
                task_id=task_id,
                delivery_scope_contract_id=successor_id,
            )

    def lineage(self, *, task_id: str) -> tuple[DeliveryScopeContractBundle, ...]:
        """Return the one closed root-to-head contract chain for a task."""

        _validate_identity(task_id, "delivery_scope_contract_0000000000000000")
        contracts_root = self._contract_path(
            task_id,
            "delivery_scope_contract_0000000000000000",
        ).parent
        _assert_no_symlink_components(contracts_root, runs_root=self._runs_root)
        if not contracts_root.exists():
            return ()
        _assert_private_directory(contracts_root)
        try:
            paths = tuple(contracts_root.iterdir())
        except OSError as error:
            raise DeliveryScopeContractStoreError(
                "Cannot enumerate delivery-scope contract inventory"
            ) from error
        if any(
            not path.is_dir()
            or path.is_symlink()
            or not DELIVERY_SCOPE_CONTRACT_ID_PATTERN.fullmatch(path.name)
            for path in paths
        ):
            raise DeliveryScopeContractStoreError(
                "Delivery-scope contract inventory contains an unexpected entry"
            )
        if not paths:
            return ()

        bundles = {
            path.name: self.load(
                task_id=task_id,
                delivery_scope_contract_id=path.name,
                _read_only_verification=True,
            )
            for path in paths
        }
        roots = [
            bundle
            for bundle in bundles.values()
            if bundle.contract["parent_delivery_scope_contract_id"] is None
        ]
        if len(roots) != 1:
            raise DeliveryScopeContractStoreError(
                "Delivery-scope contract inventory does not have one root"
            )
        root = roots[0]
        if int(root.contract["delivery_scope_version"]) != 1:
            raise DeliveryScopeContractStoreError("Delivery-scope root contract version is not one")

        child_by_parent: dict[str, DeliveryScopeContractBundle] = {}
        for bundle in bundles.values():
            parent = bundle.contract["parent_delivery_scope_contract_id"]
            if parent is None:
                continue
            if parent not in bundles:
                raise DeliveryScopeContractStoreError(
                    "Delivery-scope contract inventory has an absent parent"
                )
            if parent in child_by_parent:
                raise DeliveryScopeContractStoreError(
                    "Delivery-scope contract inventory has a successor fork"
                )
            child_by_parent[str(parent)] = bundle

        lineage: list[DeliveryScopeContractBundle] = []
        seen: set[str] = set()
        current = root
        while True:
            if current.delivery_scope_contract_id in seen:
                raise DeliveryScopeContractStoreError(
                    "Delivery-scope contract inventory contains a cycle"
                )
            lineage.append(current)
            seen.add(current.delivery_scope_contract_id)
            child = child_by_parent.get(current.delivery_scope_contract_id)
            if child is None:
                break
            if int(child.contract["delivery_scope_version"]) != len(lineage) + 1:
                raise DeliveryScopeContractStoreError(
                    "Delivery-scope contract versions are not contiguous"
                )
            current = child
        if seen != set(bundles):
            raise DeliveryScopeContractStoreError(
                "Delivery-scope contract inventory contains an orphan"
            )
        return tuple(lineage)

    def _verify_contract(
        self,
        contract: Mapping[str, Any],
        *,
        enforce_current_root_inventory: bool,
        read_only_verification: bool,
    ) -> None:
        self._validate_schema(
            contract,
            "research_task_delivery_scope_contract.schema.json",
        )
        task_id = str(contract["task_id"])
        contract_id = str(contract["delivery_scope_contract_id"])
        _validate_identity(task_id, contract_id)
        if _contract_id(contract) != contract_id:
            raise DeliveryScopeContractStoreError("Delivery-scope contract content hash is invalid")
        _validate_utc_datetime(str(contract["created_at_utc"]), "created_at_utc")
        focused: FocusedPlanCompilationBundle | None = None
        try:
            bundle = self._bundles.load(
                task_id=task_id,
                decomposition_bundle_id=str(contract["decomposition_bundle_id"]),
            )
            root = self._plans.load(
                task_id=task_id,
                plan_id=str(contract["root_plan_id"]),
            )
            focused_id = contract.get("focused_plan_compilation_id")
            if isinstance(focused_id, str):
                focused = self._focused.load(
                    task_id=task_id,
                    focused_plan_compilation_id=focused_id,
                )
                if not read_only_verification:
                    focused = self._focused.verify_current(focused)
        except (
            FocusedPlanCompilationStoreError,
            TaskDecompositionBundleStoreError,
            ResearchPlanStoreError,
        ) as error:
            raise DeliveryScopeContractStoreError(str(error)) from error
        if (
            contract["decomposition_bundle_artifact"] != bundle.artifact_index_artifact
            or contract["intent_id"] != bundle.intent["intent_id"]
            or contract["graph_id"] != bundle.question_graph["graph_id"]
            or contract["review_id"] != bundle.scientific_review["review_id"]
        ):
            raise DeliveryScopeContractStoreError(
                "Delivery-scope decomposition source identity is inconsistent"
            )
        root_plan_path, root_plan_content = self._verify_plan_storage(root)
        expected_root_reference = _artifact_reference(
            artifact_type="research_plan_graph",
            relative_path=root_plan_path.relative_to(self._runs_root).as_posix(),
            content=root_plan_content,
        )
        expected_series_id = derive_root_plan_series_id(
            task_id=task_id,
            root_plan_id=root.plan_id,
        )
        expected_graph_id = str(contract["graph_id"])
        expected_review_id = str(contract["review_id"])
        if focused is not None:
            focused_result = focused.result
            focused_manifest = focused_result.manifest
            if (
                contract["focused_plan_compilation_artifact"] != focused.artifact_index_artifact
                or focused_manifest.source_decomposition_bundle_id != bundle.decomposition_bundle_id
                or focused_result.candidate.source_decomposition_bundle_artifact
                != bundle.artifact_index_artifact
                or focused_manifest.source_graph_id != contract["graph_id"]
                or focused_manifest.plan_id != root.plan_id
                or contract["execution_graph_id"] != focused_manifest.focused_graph_id
                or contract["execution_review_id"] != focused_manifest.focused_review_id
                or focused_result.plan != root
            ):
                raise DeliveryScopeContractStoreError(
                    "Focused delivery-scope provenance is inconsistent"
                )
            expected_graph_id = str(contract["execution_graph_id"])
            expected_review_id = str(contract["execution_review_id"])
            self._verify_focused_scope_seed(contract, focused)
        if (
            root.parent_plan_id is not None
            or root.graph_id != expected_graph_id
            or root.review_id != expected_review_id
            or root.plan_series_id not in {None, expected_series_id}
            or contract["plan_series_id"] != expected_series_id
            or contract["root_plan_artifact"] != expected_root_reference
        ):
            raise DeliveryScopeContractStoreError(
                "Delivery-scope root plan identity is inconsistent"
            )
        self._verify_items(contract, bundle.question_graph)
        self._verify_timing(
            contract,
            root_plan_id=root.plan_id,
            enforce_current_root_inventory=enforce_current_root_inventory,
            read_only_verification=read_only_verification,
        )
        self._verify_version_lineage(
            contract,
            read_only_verification=read_only_verification,
        )

    def _verify_version_lineage(
        self,
        contract: Mapping[str, Any],
        *,
        read_only_verification: bool,
    ) -> None:
        version = int(contract["delivery_scope_version"])
        if version == 1:
            return
        parent_id = str(contract["parent_delivery_scope_contract_id"])
        try:
            parent = self.load(
                task_id=str(contract["task_id"]),
                delivery_scope_contract_id=parent_id,
                _read_only_verification=read_only_verification,
            )
        except DeliveryScopeContractStoreError as error:
            raise DeliveryScopeContractStoreError(
                "Delivery-scope successor parent is invalid"
            ) from error
        if version != int(parent.contract["delivery_scope_version"]) + 1:
            raise DeliveryScopeContractStoreError(
                "Delivery-scope successor version is not parent version plus one"
            )
        for field in _VERSION_SOURCE_IDENTITY_FIELDS:
            if contract.get(field) != parent.contract.get(field):
                raise DeliveryScopeContractStoreError(
                    f"Delivery-scope successor changed immutable source field: {field}"
                )
        if contract["parent_delivery_scope_contract_artifact"] != parent.contract_artifact:
            raise DeliveryScopeContractStoreError(
                "Delivery-scope successor parent Artifact changed"
            )

        # Local imports avoid making approval.py and store.py import each other
        # during module initialization. Recursive verification always walks to
        # a smaller version, so it terminates at the version-one contract.
        from pca_research_agent.task_completion.approval import (
            DeliveryScopeApprovalError,
            DeliveryScopeApprovalStore,
            derive_delivery_scope_approval_id,
            derive_delivery_scope_approval_workflow_id,
        )
        from pca_research_agent.task_completion.versioning import (
            DeliveryScopeContractVersionError,
            classify_delivery_scope_change,
        )

        workflow_id = derive_delivery_scope_approval_workflow_id(parent)
        approval_id = derive_delivery_scope_approval_id(workflow_id)
        approvals = DeliveryScopeApprovalStore(self._runs_root)
        try:
            manifest = approvals.load_manifest(
                task_id=parent.task_id,
                workflow_id=workflow_id,
                approval_id=approval_id,
                _verified_contract_bundle=parent,
            )
            manifest_path = (
                approvals.workflow_directory(parent.task_id, workflow_id)
                / "final"
                / approval_id
                / "delivery_scope_approval_manifest.json"
            )
            manifest_artifact = approvals.reference(
                manifest_path,
                artifact_type="research_task_delivery_scope_approval_manifest",
            )
        except (DeliveryScopeApprovalError, OSError) as error:
            raise DeliveryScopeContractStoreError(
                "Delivery-scope successor parent approval is invalid"
            ) from error

        if (
            manifest["status"] != "DELIVERY_SCOPE_APPROVED"
            or manifest["permissions"]["can_enter_e2o"] is not True
            or manifest["contract_artifact"] != parent.contract_artifact
            or manifest["contract_artifact_index"] != parent.artifact_index_artifact
            or contract["parent_delivery_scope_approval_id"] != approval_id
            or contract["parent_delivery_scope_approval_artifact"] != manifest_artifact
        ):
            raise DeliveryScopeContractStoreError(
                "Delivery-scope successor does not bind the exact approved parent"
            )
        created_at = _parse_datetime(str(contract["created_at_utc"]))
        if created_at <= _parse_datetime(
            str(parent.contract["created_at_utc"])
        ) or created_at <= _parse_datetime(str(manifest["researcher_decided_at_utc"])):
            raise DeliveryScopeContractStoreError(
                "Delivery-scope successor predates its parent approval"
            )
        try:
            summary = classify_delivery_scope_change(
                parent_contract=parent.contract,
                candidate_contract=contract,
                delivery_scope_version=version,
            )
        except DeliveryScopeContractVersionError as error:
            raise DeliveryScopeContractStoreError(
                "Delivery-scope successor change summary cannot be reconstructed"
            ) from error
        if contract["fieldwise_change_summary"] != summary:
            raise DeliveryScopeContractStoreError("Delivery-scope successor change summary changed")
        has_reduction = bool(summary["has_scope_reduction"])
        has_strengthening = bool(summary["has_scope_expansion_or_strengthening"])
        expected_classification = (
            "MIXED_SCOPE_CHANGE"
            if has_reduction and has_strengthening
            else "SCOPE_REDUCTION"
            if has_reduction
            else "SCOPE_EXPANSION_OR_CRITERIA_STRENGTHENING"
            if has_strengthening
            else "NON_SCOPE_CHANGE"
        )
        if contract["change_classification"] != expected_classification:
            raise DeliveryScopeContractStoreError("Delivery-scope successor classification changed")
        expected_post_execution_change = (
            has_reduction and contract["contract_timing"] == "RETROSPECTIVE_MIGRATION"
        )
        if contract["post_execution_scope_change"] is not expected_post_execution_change:
            raise DeliveryScopeContractStoreError(
                "Delivery-scope successor execution-change disclosure changed"
            )

    def _verify_focused_scope_seed(
        self,
        contract: Mapping[str, Any],
        focused: FocusedPlanCompilationBundle,
    ) -> None:
        seed = {
            item.source_question_node_id: item for item in focused.result.manifest.e2n_scope_seed
        }
        scopes = {str(item["question_node_id"]): item for item in contract["scope_items"]}
        if len(scopes) != len(contract["scope_items"]) or set(scopes) != set(seed):
            raise DeliveryScopeContractStoreError(
                "Focused delivery scope does not preserve every locked source question"
            )
        deliveries = {str(item["delivery_item_id"]): item for item in contract["delivery_items"]}
        for node_id, locked in seed.items():
            item = scopes[node_id]
            if (
                item["priority"] != locked.priority
                or item["disposition"] != locked.delivery_scope_disposition.value
                or item["inclusion_or_exclusion_reason"] != locked.delivery_scope_reason
            ):
                raise DeliveryScopeContractStoreError(
                    "Focused delivery scope differs from its immutable E2n seed"
                )
            bindings = item["expected_record_bindings"]
            if any(
                (binding["claim_record_type"], binding["producer_type"])
                not in FOCUSED_RECORD_PRODUCER_PAIRS
                for binding in bindings
            ):
                raise DeliveryScopeContractStoreError(
                    "Focused delivery scope uses an incompatible record producer"
                )
            if locked.coverage_state.value == "UNCOVERED" and (
                not any(
                    binding["claim_record_type"] == "UNANSWERED"
                    and binding["producer_type"] == "CERTAINTY_WORKFLOW"
                    for binding in bindings
                )
                or any(binding["claim_record_type"] == "ANALYSIS_RESULT" for binding in bindings)
                or not any(
                    deliveries.get(delivery_id, {}).get("delivery_type")
                    == "LIMITATIONS_AND_UNANSWERED_QUESTIONS"
                    for delivery_id in item["required_delivery_item_ids"]
                )
            ):
                raise DeliveryScopeContractStoreError(
                    "UNCOVERED focused scope is not explicitly unanswered"
                )

    def _assert_no_successor_fork(
        self,
        contract: Mapping[str, Any],
        *,
        contracts_root: Path,
    ) -> None:
        if int(contract["delivery_scope_version"]) == 1:
            return
        parent_id = str(contract["parent_delivery_scope_contract_id"])
        successor_id = self._successor_id(
            task_id=str(contract["task_id"]),
            parent_id=parent_id,
            contracts_root=contracts_root,
            excluded_contract_id=str(contract["delivery_scope_contract_id"]),
        )
        if successor_id is not None:
            raise DeliveryScopeContractStoreError(
                "Parent delivery-scope contract already has another successor"
            )

    def _successor_id(
        self,
        *,
        task_id: str,
        parent_id: str,
        contracts_root: Path,
        excluded_contract_id: str | None = None,
    ) -> str | None:
        try:
            paths = tuple(contracts_root.iterdir())
        except OSError as error:
            raise DeliveryScopeContractStoreError(
                "Cannot enumerate delivery-scope successor inventory"
            ) from error
        successor_id: str | None = None
        for path in paths:
            if (
                path.name == excluded_contract_id
                or not DELIVERY_SCOPE_CONTRACT_ID_PATTERN.fullmatch(path.name)
            ):
                continue
            existing_contract = self._load_inventory_contract(
                task_id=task_id,
                contract_id=path.name,
            )
            if existing_contract.get("parent_delivery_scope_contract_id") == parent_id:
                if successor_id is not None:
                    raise DeliveryScopeContractStoreError(
                        "Parent delivery-scope contract has multiple successors"
                    )
                successor_id = path.name
        return successor_id

    def _load_inventory_contract(
        self,
        *,
        task_id: str,
        contract_id: str,
    ) -> dict[str, Any]:
        """Verify a stored bundle without recursively walking its ancestry."""

        target = self._contract_path(task_id, contract_id)
        _assert_no_symlink_components(target, runs_root=self._runs_root)
        _assert_private_directory(target)
        try:
            names = {path.name for path in target.iterdir()}
        except OSError as error:
            raise DeliveryScopeContractStoreError(
                "Cannot enumerate delivery-scope successor inventory entry"
            ) from error
        if names != _BUNDLE_FILENAMES:
            raise DeliveryScopeContractStoreError(
                "Delivery-scope successor inventory entry is not closed"
            )
        contract_path = target / _CONTRACT_FILENAME
        index_path = target / _INDEX_FILENAME
        contract, stored_contract_bytes = _read_json_artifact(contract_path)
        index, stored_index_bytes = _read_json_artifact(index_path)
        contract_content = _canonical_json_bytes(contract)
        index_content = _canonical_json_bytes(index)
        if stored_contract_bytes != contract_content or stored_index_bytes != index_content:
            raise DeliveryScopeContractStoreError(
                "Delivery-scope successor inventory is not canonical JSON"
            )
        _reject_credentials(contract_content)
        _reject_credentials(index_content)
        self._validate_schema(
            contract,
            "research_task_delivery_scope_contract.schema.json",
        )
        self._validate_schema(
            index,
            "research_task_delivery_scope_artifact_index.schema.json",
        )
        if (
            contract.get("task_id") != task_id
            or contract.get("delivery_scope_contract_id") != contract_id
            or _contract_id(contract) != contract_id
        ):
            raise DeliveryScopeContractStoreError(
                "Delivery-scope successor inventory identity is inconsistent"
            )
        persisted_at = str(index["persisted_at_utc"])
        _validate_utc_datetime(persisted_at, "persisted_at_utc")
        if _parse_datetime(persisted_at) < _parse_datetime(str(contract["created_at_utc"])):
            raise DeliveryScopeContractStoreError(
                "Delivery-scope successor inventory predates contract creation"
            )
        contract_reference = _artifact_reference(
            artifact_type="research_task_delivery_scope_contract",
            relative_path=contract_path.relative_to(self._runs_root).as_posix(),
            content=contract_content,
        )
        if index != _artifact_index(
            contract=contract,
            persisted_at_utc=persisted_at,
            contract_reference=contract_reference,
        ):
            raise DeliveryScopeContractStoreError(
                "Delivery-scope successor inventory index changed"
            )
        return contract

    def _verify_items(
        self,
        contract: Mapping[str, Any],
        graph: Mapping[str, Any],
    ) -> None:
        scopes = contract["scope_items"]
        deliveries = contract["delivery_items"]
        scope_by_id = {item["scope_item_id"]: item for item in scopes}
        delivery_by_id = {item["delivery_item_id"]: item for item in deliveries}
        if len(scope_by_id) != len(scopes) or len(delivery_by_id) != len(deliveries):
            raise DeliveryScopeContractStoreError("Delivery-scope item identities are duplicated")
        try:
            scope_proposals = [
                {
                    "question_node_id": scope["question_node_id"],
                    "priority": scope["priority"],
                    "disposition": scope["disposition"],
                    "inclusion_or_exclusion_reason": scope["inclusion_or_exclusion_reason"],
                    "required_delivery_keys": [
                        delivery_by_id[item_id]["delivery_key"]
                        for item_id in scope["required_delivery_item_ids"]
                    ],
                    "expected_record_bindings": scope["expected_record_bindings"],
                    "researcher_confirmation_required": scope["researcher_confirmation_required"],
                }
                for scope in scopes
            ]
            delivery_proposals = [
                {
                    "delivery_key": delivery["delivery_key"],
                    "delivery_type": delivery["delivery_type"],
                    "description": delivery["description"],
                    "required_for_task_completion": delivery["required_for_task_completion"],
                    "source_question_node_ids": [
                        scope_by_id[item_id]["question_node_id"]
                        for item_id in delivery["source_scope_item_ids"]
                    ],
                    "required_artifact_types": delivery["required_artifact_types"],
                    "required_validator_ids": delivery["required_validator_ids"],
                    "acceptance_criteria": [
                        {key: value for key, value in criterion.items() if key != "criterion_id"}
                        for criterion in delivery["acceptance_criteria"]
                    ],
                    "human_acceptance_required": delivery["human_acceptance_required"],
                }
                for delivery in deliveries
            ]
        except KeyError as error:
            raise DeliveryScopeContractStoreError(
                "Delivery-scope item reference is absent"
            ) from error
        try:
            expected_scopes, expected_deliveries = compile_delivery_scope_items(
                task_id=str(contract["task_id"]),
                graph=graph,
                proposal={
                    "scope_items": scope_proposals,
                    "delivery_items": delivery_proposals,
                },
            )
        except DeliveryScopeContractError as error:
            raise DeliveryScopeContractStoreError(str(error)) from error
        if scopes != expected_scopes or deliveries != expected_deliveries:
            raise DeliveryScopeContractStoreError(
                "Delivery-scope items failed deterministic reconstruction"
            )

    def _verify_timing(
        self,
        contract: Mapping[str, Any],
        *,
        root_plan_id: str,
        enforce_current_root_inventory: bool,
        read_only_verification: bool,
    ) -> None:
        task_id = str(contract["task_id"])
        started: list[tuple[WorkNodeEvent, ResearchPlanGraph, str, str]] = []
        try:
            lineage_lock = (
                self._plans.lineage_read_lock(task_id=task_id)
                if read_only_verification
                else self._plans.lineage_lock(task_id=task_id)
            )
            with lineage_lock:
                plans = self._plans.plans(task_id=task_id)
                plan_by_id = {plan.plan_id: plan for plan in plans}
                recorded_non_selected = contract["non_selected_root_plan_ids"]
                if "focused_plan_compilation_id" in contract:
                    exact_roots = [
                        plan.plan_id
                        for plan in plans
                        if plan.parent_plan_id is None
                        and plan.plan_id == root_plan_id
                        and plan.graph_id == contract["execution_graph_id"]
                        and plan.review_id == contract["execution_review_id"]
                    ]
                    if len(exact_roots) != 1 or recorded_non_selected:
                        raise DeliveryScopeContractStoreError(
                            "Focused delivery-scope root selection is inconsistent"
                        )
                else:
                    matching_root_ids = sorted(
                        plan.plan_id
                        for plan in plans
                        if plan.parent_plan_id is None
                        and plan.graph_id == contract["graph_id"]
                        and plan.review_id == contract["review_id"]
                    )
                    all_other_matching_roots = [
                        plan_id for plan_id in matching_root_ids if plan_id != root_plan_id
                    ]
                    if (
                        matching_root_ids.count(root_plan_id) != 1
                        or any(
                            plan_id not in all_other_matching_roots
                            for plan_id in recorded_non_selected
                        )
                        or (
                            enforce_current_root_inventory
                            and recorded_non_selected != all_other_matching_roots
                        )
                        or (
                            recorded_non_selected
                            and not str(contract["root_plan_selection_reason"] or "").strip()
                        )
                    ):
                        raise DeliveryScopeContractStoreError(
                            "Delivery-scope root selection is inconsistent"
                        )
                for plan in plans:
                    self._verify_plan_storage(plan)
                    history_lock = (
                        self._execution.read_locked_history(
                            task_id=task_id,
                            plan_id=plan.plan_id,
                            _validate_scope_bindings=False,
                        )
                        if read_only_verification
                        else self._execution.locked_history(
                            task_id=task_id,
                            plan_id=plan.plan_id,
                            _validate_scope_bindings=False,
                        )
                    )
                    with history_lock as (locked_plan, state, events):
                        if events:
                            event_log_path = self._runs_root / state.event_log_relative_path
                            _assert_no_symlink_components(
                                event_log_path,
                                runs_root=self._runs_root,
                            )
                            _read_regular_file(event_log_path)
                        for event in events:
                            if event.event_type is WorkNodeEventType.EXECUTION_STARTED:
                                started.append(
                                    (
                                        event,
                                        locked_plan,
                                        state.event_log_relative_path,
                                        _normalized_utc_datetime(
                                            event.occurred_at_utc,
                                            "WorkNode event occurred_at_utc",
                                        ),
                                    )
                                )
                earliest = (
                    min(
                        started,
                        key=lambda item: (
                            _parse_datetime(item[3]),
                            item[1].plan_version,
                            item[0].sequence,
                            item[0].event_id,
                        ),
                    )
                    if started
                    else None
                )
                timing = contract["timing_evidence"]
                created_at = _parse_datetime(str(contract["created_at_utc"]))
                if contract["contract_timing"] == "PROSPECTIVE":
                    if earliest is not None and _parse_datetime(earliest[3]) <= created_at:
                        raise DeliveryScopeContractStoreError(
                            "Prospective contract was not created before execution"
                        )
                    return
                if earliest is None:
                    raise DeliveryScopeContractStoreError(
                        "Retrospective contract has no execution event"
                    )
                event, plan, relative_path, occurred_at = earliest
                expected_in_series = belongs_to_root_lineage(
                    plan=plan,
                    plan_by_id=plan_by_id,
                    root_plan_id=root_plan_id,
                )
                if (
                    timing["first_execution_event_id"] != event.event_id
                    or timing["occurred_at_utc"] != occurred_at
                    or timing["plan_id"] != plan.plan_id
                    or timing["plan_version"] != plan.plan_version
                    or timing["event_plan_in_selected_series"] is not expected_in_series
                    or created_at <= _parse_datetime(occurred_at)
                ):
                    raise DeliveryScopeContractStoreError(
                        "Retrospective timing evidence is inconsistent"
                    )
                self._verify_event_log_prefix(
                    reference=timing["event_log_artifact"],
                    expected_relative_path=relative_path,
                    event_id=event.event_id,
                )
        except (ResearchPlanStoreError, PlanExecutionError) as error:
            raise DeliveryScopeContractStoreError(str(error)) from error
        except DeliveryScopeContractError as error:
            raise DeliveryScopeContractStoreError(str(error)) from error

    def _verify_event_log_prefix(
        self,
        *,
        reference: Mapping[str, Any],
        expected_relative_path: str,
        event_id: str,
    ) -> None:
        if (
            reference.get("artifact_type") != "work_node_event_log_prefix"
            or reference.get("relative_path") != expected_relative_path
            or reference.get("media_type") != "application/x-ndjson"
        ):
            raise DeliveryScopeContractStoreError("Event-log prefix identity is inconsistent")
        event_log_path = self._runs_root / expected_relative_path
        _assert_no_symlink_components(
            event_log_path,
            runs_root=self._runs_root,
        )
        content = _read_regular_file(event_log_path)
        size = reference.get("byte_size")
        if not isinstance(size, int) or isinstance(size, bool) or size < 1:
            raise DeliveryScopeContractStoreError("Event-log prefix byte size is invalid")
        prefix = content[:size]
        if (
            len(content) < size
            or not prefix.endswith(b"\n")
            or hashlib.sha256(prefix).hexdigest() != reference.get("sha256")
        ):
            raise DeliveryScopeContractStoreError("Event-log prefix failed integrity check")
        try:
            prefix_event_ids = {json.loads(line)["event_id"] for line in prefix.splitlines()}
        except (json.JSONDecodeError, KeyError, TypeError) as error:
            raise DeliveryScopeContractStoreError(
                "Event-log prefix is not valid event JSON"
            ) from error
        if event_id not in prefix_event_ids:
            raise DeliveryScopeContractStoreError(
                "Event-log prefix omits the first execution event"
            )

    def _verify_plan_storage(
        self,
        plan: ResearchPlanGraph,
    ) -> tuple[Path, bytes]:
        plan_path = (
            self._runs_root / plan.task_id / "plans" / plan.plan_id / "research_plan_graph.json"
        )
        _assert_no_symlink_components(plan_path, runs_root=self._runs_root)
        content = _canonical_json_bytes(plan.to_dict())
        if _read_regular_file(plan_path) != content:
            raise DeliveryScopeContractStoreError(
                "Delivery-scope plan source is not canonical or changed"
            )
        _read_regular_file(plan_path.parent / "artifact_index.json")
        return plan_path, content

    def _validate_schema(
        self,
        payload: Mapping[str, Any],
        schema_name: str,
    ) -> None:
        try:
            schema = json.loads((self._schema_root / schema_name).read_text(encoding="utf-8"))
            check_schema(schema)
            Draft202012Validator(
                schema,
                format_checker=FormatChecker(),
            ).validate(payload)
        except (
            OSError,
            json.JSONDecodeError,
            RecursionError,
            SchemaError,
            ValidationError,
        ) as error:
            raise DeliveryScopeContractStoreError(
                f"Delivery-scope Store failed schema validation: {schema_name}"
            ) from error

    def _contract_path(self, task_id: str, contract_id: str) -> Path:
        _validate_identity(task_id, contract_id)
        return self._runs_root / task_id / "delivery_scope" / "contracts" / contract_id


def _artifact_index(
    *,
    contract: Mapping[str, Any],
    persisted_at_utc: str,
    contract_reference: dict[str, Any],
) -> dict[str, Any]:
    credential_scan = {
        "status": "PASS",
        "rejected_field_names": list(_SENSITIVE_FIELD_NAMES_V1),
    }
    identity = {
        "schema_version": "1.0.0",
        "task_id": contract["task_id"],
        "delivery_scope_contract_id": contract["delivery_scope_contract_id"],
        "delivery_scope_version": contract["delivery_scope_version"],
        "contract_status": contract["status"],
        "persisted_at_utc": persisted_at_utc,
        "credential_scan": credential_scan,
        "files": [contract_reference],
    }
    return {
        **identity,
        "artifact_index_id": (
            "delivery_scope_index_"
            f"{hashlib.sha256(_canonical_json_bytes(identity)).hexdigest()[:16]}"
        ),
    }


def _contract_id(contract: Mapping[str, Any]) -> str:
    payload = _json_object(contract)
    payload["delivery_scope_contract_id"] = ""
    digest = hashlib.sha256(_canonical_identity_bytes(payload)).hexdigest()[:16]
    return f"delivery_scope_contract_{digest}"


def _artifact_reference(
    *,
    artifact_type: str,
    relative_path: str,
    content: bytes,
) -> dict[str, Any]:
    return {
        "artifact_type": artifact_type,
        "relative_path": relative_path,
        "sha256": hashlib.sha256(content).hexdigest(),
        "byte_size": len(content),
        "media_type": "application/json",
    }


def _validate_identity(task_id: str, contract_id: str) -> None:
    if (
        not isinstance(task_id, str)
        or not _TASK_ID_PATTERN.fullmatch(task_id)
        or task_id in {".", ".."}
        or ".." in task_id
    ):
        raise DeliveryScopeContractStoreError("Invalid task_id")
    if not isinstance(contract_id, str) or not DELIVERY_SCOPE_CONTRACT_ID_PATTERN.fullmatch(
        contract_id
    ):
        raise DeliveryScopeContractStoreError("Invalid delivery_scope_contract_id")


def _canonical_identity_bytes(payload: Mapping[str, Any]) -> bytes:
    try:
        return json.dumps(
            payload,
            allow_nan=False,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    except (RecursionError, TypeError, ValueError) as error:
        raise DeliveryScopeContractStoreError(
            "Delivery-scope payload is not strict JSON"
        ) from error


def _canonical_json_bytes(payload: Mapping[str, Any]) -> bytes:
    return _canonical_identity_bytes(payload) + b"\n"


def _json_object(payload: Mapping[str, Any]) -> dict[str, Any]:
    try:
        normalized = json.loads(_canonical_identity_bytes(payload))
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise DeliveryScopeContractStoreError("Delivery-scope payload is invalid JSON") from error
    if not isinstance(normalized, dict):
        raise DeliveryScopeContractStoreError("Delivery-scope payload must be an object")
    return normalized


def _read_json_artifact(path: Path) -> tuple[dict[str, Any], bytes]:
    content = _read_regular_file(path)
    try:
        payload = json.loads(content.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as error:
        raise DeliveryScopeContractStoreError(
            f"Cannot read delivery-scope Artifact: {path.name}"
        ) from error
    if not isinstance(payload, dict):
        raise DeliveryScopeContractStoreError(
            f"Delivery-scope Artifact must be an object: {path.name}"
        )
    return payload, content


def _read_regular_file(path: Path) -> bytes:
    if path.is_symlink():
        raise DeliveryScopeContractStoreError("Delivery-scope source must not be a symlink")
    descriptor: int | None = None
    try:
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        metadata = os.fstat(descriptor)
        if not stat.S_ISREG(metadata.st_mode) or metadata.st_nlink != 1 or metadata.st_mode & 0o077:
            raise DeliveryScopeContractStoreError(
                "Delivery-scope source must be one private, regular, unlinked file"
            )
        with os.fdopen(descriptor, "rb", closefd=True) as handle:
            descriptor = None
            return handle.read()
    except DeliveryScopeContractStoreError:
        raise
    except OSError as error:
        raise DeliveryScopeContractStoreError(
            f"Cannot read delivery-scope source: {path.name}"
        ) from error
    finally:
        if descriptor is not None:
            os.close(descriptor)


def _assert_no_symlink_components(path: Path, *, runs_root: Path) -> None:
    try:
        relative = path.absolute().relative_to(runs_root)
    except ValueError as error:
        raise DeliveryScopeContractStoreError("Delivery-scope path escapes runs root") from error
    current = runs_root
    for part in relative.parts:
        current /= part
        try:
            metadata = current.lstat()
        except FileNotFoundError:
            return
        except OSError as error:
            raise DeliveryScopeContractStoreError("Cannot inspect delivery-scope path") from error
        if stat.S_ISLNK(metadata.st_mode):
            raise DeliveryScopeContractStoreError("Delivery-scope path must not contain symlinks")


def _assert_private_directory(path: Path) -> None:
    try:
        metadata = path.lstat()
    except OSError as error:
        raise DeliveryScopeContractStoreError(
            "Cannot inspect delivery-scope contract directory"
        ) from error
    if not stat.S_ISDIR(metadata.st_mode) or metadata.st_mode & 0o077:
        raise DeliveryScopeContractStoreError("Delivery-scope contract directory must be private")


def _ensure_private_directory(path: Path, *, runs_root: Path) -> None:
    _assert_no_symlink_components(path, runs_root=runs_root)
    try:
        path.mkdir(mode=0o700)
    except FileExistsError:
        pass
    except OSError as error:
        raise DeliveryScopeContractStoreError("Cannot create delivery-scope directory") from error
    _assert_no_symlink_components(path, runs_root=runs_root)
    try:
        metadata = path.lstat()
        if not stat.S_ISDIR(metadata.st_mode):
            raise DeliveryScopeContractStoreError(
                "Delivery-scope path component must be a directory"
            )
        descriptor = os.open(
            path,
            os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0),
        )
        try:
            os.fchmod(descriptor, 0o700)
        finally:
            os.close(descriptor)
    except DeliveryScopeContractStoreError:
        raise
    except OSError as error:
        raise DeliveryScopeContractStoreError("Cannot secure delivery-scope directory") from error


def _assert_existing_directory(path: Path, *, runs_root: Path) -> None:
    _assert_no_symlink_components(path, runs_root=runs_root)
    try:
        metadata = path.lstat()
    except OSError as error:
        raise DeliveryScopeContractStoreError("Delivery-scope task directory is absent") from error
    if not stat.S_ISDIR(metadata.st_mode):
        raise DeliveryScopeContractStoreError("Delivery-scope task path must be a directory")


def _reject_credentials(content: bytes) -> None:
    reject_sensitive_json_fields(
        content,
        error_type=DeliveryScopeContractStoreError,
        invalid_json_message="Delivery-scope Artifact is not valid JSON",
        sensitive_field_message="Delivery-scope Artifact contains a sensitive field",
        nesting_message="Delivery-scope Artifact nesting is too deep",
    )


def _runtime_timestamp(value: datetime) -> str:
    if value.tzinfo is None or value.utcoffset() is None:
        raise DeliveryScopeContractStoreError("Runtime clock must return an aware date-time")
    return value.astimezone(UTC).isoformat()


def _normalized_utc_datetime(value: str, field: str) -> str:
    _validate_utc_datetime(value, field)
    return _parse_datetime(value).astimezone(UTC).isoformat()


def _validate_utc_datetime(value: str, field: str) -> None:
    parsed = _parse_datetime(value)
    if "T" not in value or parsed.utcoffset() is None or parsed.utcoffset().total_seconds() != 0:
        raise DeliveryScopeContractStoreError(f"{field} must be an ISO-8601 UTC date-time")


def _parse_datetime(value: str) -> datetime:
    try:
        return datetime.fromisoformat(value)
    except ValueError as error:
        raise DeliveryScopeContractStoreError("Invalid ISO-8601 date-time") from error


def _write_private(path: Path, content: bytes) -> None:
    write_private(path, content)


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


class _FileLock:
    def __init__(self, path: Path) -> None:
        self._path = path
        self._handle: BinaryIO | None = None

    def __enter__(self) -> Self:
        try:
            descriptor = os.open(
                self._path,
                os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0),
                0o600,
            )
            metadata = os.fstat(descriptor)
            if not stat.S_ISREG(metadata.st_mode) or metadata.st_nlink != 1:
                os.close(descriptor)
                raise DeliveryScopeContractStoreError(
                    "Delivery-scope lock must be one regular file"
                )
            os.fchmod(descriptor, 0o600)
        except DeliveryScopeContractStoreError:
            raise
        except OSError as error:
            raise DeliveryScopeContractStoreError("Cannot acquire delivery-scope lock") from error
        self._handle = os.fdopen(descriptor, "r+b", closefd=True)
        fcntl.flock(self._handle.fileno(), fcntl.LOCK_EX)
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if self._handle is not None:
            fcntl.flock(self._handle.fileno(), fcntl.LOCK_UN)
            self._handle.close()
