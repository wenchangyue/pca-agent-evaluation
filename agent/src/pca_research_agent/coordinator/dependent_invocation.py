"""Closed invocation authority for bounded dependent WorkNode protocols."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from pca_research_agent.analysis.lifelines_verifier_v1_1 import (
    LifelinesCoxVerifierWorkflowV1_1,
    load_context_bound_lifelines_verifier_result_v1_1,
)
from pca_research_agent.analysis.spop_erg import AnalysisWorkflowError
from pca_research_agent.runtime.store_primitives import canonical_json_bytes


class DependentInvocationError(RuntimeError):
    """Raised when dependent invocation authority is absent or untrusted."""

    def __init__(self, code: str, message: str | None = None) -> None:
        super().__init__(message or code)
        self.code = code


class DependentWorkflow(Protocol):
    def run(
        self,
        *,
        task_id: str,
        analysis_id: str,
        runs_root: Path,
        verification_id: str | None = None,
        attempt_context: Mapping[str, Any] | None = None,
    ) -> Mapping[str, Any]: ...


DependentWorkflowFactory = Callable[[], DependentWorkflow]


@dataclass(frozen=True, slots=True)
class DependentInvocationRegistration:
    """One exact serializable authority plus its local factory."""

    capability_id: str
    capability_version: str
    adapter: str
    io_contract_id: str
    io_contract_version: str
    io_contract_sha256: str
    terminal_protocol: str
    invocation_kind: str
    result_artifact_type: str
    result_schema_version: str
    requires_leaf: bool
    factory: DependentWorkflowFactory

    @property
    def authority(self) -> dict[str, Any]:
        return {
            "capability_id": self.capability_id,
            "capability_version": self.capability_version,
            "adapter": self.adapter,
            "io_contract_id": self.io_contract_id,
            "io_contract_version": self.io_contract_version,
            "io_contract_sha256": self.io_contract_sha256,
            "terminal_protocol": self.terminal_protocol,
            "invocation_kind": self.invocation_kind,
            "result_artifact_type": self.result_artifact_type,
            "result_schema_version": self.result_schema_version,
            "requires_leaf": self.requires_leaf,
        }

    @property
    def registration_id(self) -> str:
        return f"dependent_invocation_{_sha256(self.authority)[:16]}"

    @property
    def registration_sha256(self) -> str:
        return _sha256(
            {"registration_id": self.registration_id, **self.authority}
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "registration_id": self.registration_id,
            "registration_sha256": self.registration_sha256,
            **self.authority,
        }


class DependentWorkNodeInvocationRegistry:
    """Closed Registry for terminal protocols outside analysis-stage review."""

    def __init__(
        self,
        registrations: Sequence[DependentInvocationRegistration] | None = None,
    ) -> None:
        self._registrations = tuple(
            registrations
            if registrations is not None
            else (_production_lifelines_registration(),)
        )
        self._validate()
        self.registry_sha256 = _sha256(
            [item.to_dict() for item in self._registrations]
        )

    def registrations(self) -> tuple[DependentInvocationRegistration, ...]:
        return self._registrations

    def resolve(
        self,
        *,
        capability_id: str,
        capability_version: str,
        adapter: str,
        io_contract: Mapping[str, Any],
        terminal_protocol: str,
    ) -> DependentInvocationRegistration:
        matches = [
            item
            for item in self._registrations
            if item.capability_id == capability_id
            and item.capability_version == capability_version
        ]
        if not matches:
            raise DependentInvocationError(
                "DEPENDENT_INVOCATION_NOT_REGISTERED",
                "The dependent Capability has no invocation registration",
            )
        if len(matches) != 1:
            raise DependentInvocationError(
                "DEPENDENT_INVOCATION_AMBIGUOUS",
                "The dependent Capability has multiple invocation registrations",
            )
        item = matches[0]
        if (
            item.adapter != adapter
            or item.io_contract_id != io_contract.get("io_contract_id")
            or item.io_contract_version != io_contract.get("io_contract_version")
            or item.io_contract_sha256 != io_contract.get("io_contract_sha256")
            or item.terminal_protocol != terminal_protocol
            or item.invocation_kind != "SOURCE_ANALYSIS_ID"
            or not item.requires_leaf
        ):
            raise DependentInvocationError(
                "DEPENDENT_INVOCATION_UNTRUSTED",
                "The dependent invocation differs from the selected adapter or contract",
            )
        return item

    def exact(
        self,
        *,
        registry_sha256: str,
        registration_id: str,
        registration_sha256: str,
    ) -> DependentInvocationRegistration:
        if self.registry_sha256 != registry_sha256:
            raise DependentInvocationError(
                "DEPENDENT_INVOCATION_UNTRUSTED",
                "The frozen dependent invocation Registry hash changed",
            )
        matches = [
            item
            for item in self._registrations
            if item.registration_id == registration_id
        ]
        if len(matches) != 1:
            raise DependentInvocationError(
                "DEPENDENT_INVOCATION_UNTRUSTED",
                "The frozen invocation registration is absent or ambiguous",
            )
        item = matches[0]
        if item.registration_sha256 != registration_sha256:
            raise DependentInvocationError(
                "DEPENDENT_INVOCATION_UNTRUSTED",
                "The frozen invocation registration hash changed",
            )
        return item

    def _validate(self) -> None:
        if any(
            not item.capability_id
            or not item.capability_version
            or not item.adapter
            or not item.io_contract_id
            or not item.io_contract_version
            or len(item.io_contract_sha256) != 64
            or item.terminal_protocol != "OPTIONAL_VERIFIER"
            or item.invocation_kind != "SOURCE_ANALYSIS_ID"
            or not item.result_artifact_type
            or not item.result_schema_version
            or not item.requires_leaf
            or not callable(item.factory)
            for item in self._registrations
        ):
            raise DependentInvocationError(
                "DEPENDENT_INVOCATION_UNTRUSTED",
                "A dependent invocation registration is invalid",
            )
        unique_surfaces = (
            lambda item: (
                item.capability_id,
                item.capability_version,
            ),
            lambda item: item.registration_id,
            lambda item: (
                item.io_contract_id,
                item.io_contract_version,
                item.terminal_protocol,
            ),
        )
        for surface in unique_surfaces:
            identities = [surface(item) for item in self._registrations]
            if len(identities) != len(set(identities)):
                raise DependentInvocationError(
                    "DEPENDENT_INVOCATION_AMBIGUOUS",
                    "The dependent invocation Registry repeats an authority",
                )


def invoke_source_analysis_verifier(
    *,
    registration: DependentInvocationRegistration,
    task_id: str,
    runs_root: Path,
    analysis_id: str,
    verification_id: str,
    attempt_context: Mapping[str, Any],
) -> dict[str, Any]:
    """Invoke the one M4d argument shape without free-form forwarding."""

    _validate_dependent_result_identity(task_id, analysis_id, verification_id)
    if registration.invocation_kind != "SOURCE_ANALYSIS_ID":
        raise DependentInvocationError(
            "DEPENDENT_INVOCATION_UNTRUSTED",
            "M4d supports only SOURCE_ANALYSIS_ID invocation",
        )
    workflow = registration.factory()
    result = workflow.run(
        task_id=task_id,
        analysis_id=analysis_id,
        runs_root=runs_root,
        verification_id=verification_id,
        attempt_context=dict(attempt_context),
    )
    if not isinstance(result, Mapping):
        raise DependentInvocationError(
            "DEPENDENT_INVOCATION_RESULT_INVALID",
            "The dependent verifier returned no manifest object",
        )
    return dict(result)


def adopt_source_analysis_verifier(
    *,
    registration: DependentInvocationRegistration,
    task_id: str,
    runs_root: Path,
    analysis_id: str,
    verification_id: str,
    attempt_context: Mapping[str, Any],
) -> dict[str, Any]:
    """Adopt the exact deterministic production target without factory creation."""

    _validate_dependent_result_identity(task_id, analysis_id, verification_id)
    production = _production_lifelines_registration()
    if any(
        getattr(registration, field) != getattr(production, field)
        for field in (
            "capability_id",
            "capability_version",
            "adapter",
            "terminal_protocol",
            "invocation_kind",
            "result_artifact_type",
            "result_schema_version",
            "requires_leaf",
        )
    ):
        raise DependentInvocationError(
            "DEPENDENT_TERMINAL_ADOPTION_UNSUPPORTED",
            "No read-only adopter is registered for this dependent invocation",
        )
    if (
        not registration.requires_leaf
        or registration.io_contract_id != attempt_context.get("io_contract_id")
        or registration.io_contract_version
        != attempt_context.get("io_contract_version")
        or registration.io_contract_sha256
        != attempt_context.get("io_contract_sha256")
    ):
        raise DependentInvocationError(
            "DEPENDENT_TERMINAL_ADOPTION_UNSUPPORTED",
            "The adopter registration differs from the frozen attempt contract",
        )
    target = (
        runs_root.expanduser().resolve()
        / task_id
        / "analyses"
        / analysis_id
        / "optional_verifiers"
        / "lifelines"
        / verification_id
    )
    if not target.exists():
        raise DependentInvocationError(
            "DEPENDENT_TERMINAL_NOT_AVAILABLE",
            "The deterministic dependent target is absent",
        )
    try:
        return load_context_bound_lifelines_verifier_result_v1_1(
            task_id=task_id,
            analysis_id=analysis_id,
            runs_root=runs_root,
            verification_id=verification_id,
            attempt_context=attempt_context,
        )
    except AnalysisWorkflowError as error:
        raise DependentInvocationError(
            "DEPENDENT_TERMINAL_TRUST_FAILURE",
            "The deterministic dependent target exists but failed trust validation",
        ) from error


def _validate_dependent_result_identity(
    task_id: str,
    analysis_id: str,
    verification_id: str,
) -> None:
    if (
        re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}", task_id) is None
        or re.fullmatch(r"analysis_[0-9a-f]{16}", analysis_id) is None
        or re.fullmatch(r"verification_[0-9a-f]{16}", verification_id) is None
    ):
        raise DependentInvocationError(
            "DEPENDENT_INVOCATION_PATH_INVALID",
            "The dependent verifier result identity is invalid",
        )


def _production_lifelines_registration() -> DependentInvocationRegistration:
    return DependentInvocationRegistration(
        capability_id="pca.survival.cox_lifelines_verifier",
        capability_version="0.1.1",
        adapter=(
            "pca_research_agent.analysis.lifelines_verifier_v1_1."
            "LifelinesCoxVerifierWorkflowV1_1"
        ),
        io_contract_id="pca.io.tp53_pfs_to_lifelines",
        io_contract_version="1.0.0",
        io_contract_sha256=(
            "badd839391c51637c227f98c9bec598b839b58bcc5897746e2e8fce0d9becf05"
        ),
        terminal_protocol="OPTIONAL_VERIFIER",
        invocation_kind="SOURCE_ANALYSIS_ID",
        result_artifact_type="optional_cox_verifier_manifest",
        result_schema_version="1.1.0",
        requires_leaf=True,
        factory=LifelinesCoxVerifierWorkflowV1_1,
    )


def _sha256(value: Any) -> str:
    return hashlib.sha256(
        canonical_json_bytes(
            value,
            error_type=DependentInvocationError,
            error_message="Dependent invocation authority is not serializable",
        )
    ).hexdigest()
