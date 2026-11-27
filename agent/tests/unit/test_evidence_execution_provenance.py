from __future__ import annotations

import json
import shutil
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from jsonschema import Draft202012Validator

from pca_research_agent.capabilities.registry import CapabilityRegistry
from pca_research_agent.decomposition.store import (
    DecompositionBundleSourceType,
    TaskDecompositionBundleStore,
)
from pca_research_agent.evidence.artifacts import (
    EvidenceArtifactIntegrityError,
    EvidenceArtifactStore,
)
from pca_research_agent.evidence.citations import PubMedCitationVerifier
from pca_research_agent.evidence.models import (
    PubMedSearchRequest,
    QuestionBoundPubMedSearchRequest,
)
from pca_research_agent.evidence.provenance import (
    PUBMED_SEARCH_CAPABILITY,
    EvidenceProvenanceError,
    compile_evidence_execution_provenance,
    pubmed_search_execution_request,
)
from pca_research_agent.evidence.pubmed import PubMedEUtilitiesAdapter
from pca_research_agent.host_bridge import CodexHostBridge
from pca_research_agent.planning.evidence_completion_import import (
    EvidenceCompletionImportDeterministicChecker,
)
from pca_research_agent.planning.evidence_projection import (
    EvidenceLaneProjectionRequest,
    EvidenceLaneProjector,
    EvidencePlanStage,
)
from pca_research_agent.review.service import ScientificReviewer
from tests.unit.test_citation_verification import (
    _efetch_xml,
    _esearch,
    _esummary,
    _FakeClient,
    _FakeResponse,
)
from tests.unit.test_delivery_scope_contract import _ReviewClient, _sources

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class EvidenceExecutionProvenanceTests(unittest.TestCase):
    def setUp(self) -> None:
        self._temporary = TemporaryDirectory()
        self.root = Path(self._temporary.name) / "runs"

    def tearDown(self) -> None:
        self._temporary.cleanup()

    def test_bound_search_and_citation_are_import_candidates(self) -> None:
        bundle, graph, request, store, search, citation = self._bound_chain(
            "bound-evidence-chain"
        )

        self.assertEqual(search.schema_version, "2.0.0")
        self.assertEqual(citation.schema_version, "2.0.0")
        self.assertEqual(
            search.execution_provenance.source_decomposition_bundle_id,
            bundle.decomposition_bundle_id,
        )
        self.assertEqual(
            citation.execution_provenance.upstream_manifest_artifact,
            store.evidence_manifest_reference(search),
        )
        self.assertIn(
            "EVIDENCE_EXECUTION_PROVENANCE_VERIFIED",
            store.verify(search),
        )
        self.assertIn(
            "CITATION_EXECUTION_PROVENANCE_VERIFIED",
            store.verify_citation(citation),
        )

        projection = EvidenceLaneProjector(self.root).project(
            EvidenceLaneProjectionRequest(
                task_id="bound-evidence-chain",
                research_question_graph_id=graph.graph_id,
                research_question_node_id=graph.nodes[0].node_id,
                evidence_manifest_id=search.manifest_id,
                citation_verification_id=citation.verification_id,
            )
        )
        for node in projection["nodes"][:2]:
            source = node["completion_import_candidate"]["source_terminal"]
            self.assertTrue(source["question_binding_verified"])
            self.assertTrue(source["capability_provenance_verified"])
            self.assertEqual(
                node["completion_import_candidate"]["candidate_status"],
                "READY_FOR_DETERMINISTIC_CHECK",
            )
        self._validate_schema("evidence_search_manifest.schema.json", search.to_dict())
        self._validate_schema(
            "citation_verification_manifest.schema.json",
            citation.to_dict(),
        )
        self.assertEqual(request.query, search.query)

    def test_bound_search_and_citation_candidates_pass_deterministic_checks(
        self,
    ) -> None:
        _, graph, _, _, search, citation = self._bound_chain(
            "bound-evidence-checks"
        )
        request = EvidenceLaneProjectionRequest(
            task_id="bound-evidence-checks",
            research_question_graph_id=graph.graph_id,
            research_question_node_id=graph.nodes[0].node_id,
            evidence_manifest_id=search.manifest_id,
            citation_verification_id=citation.verification_id,
        )
        projection = EvidenceLaneProjector(self.root).project(request)
        checker = EvidenceCompletionImportDeterministicChecker(self.root)
        check_ids: list[str] = []
        for stage, node in zip(
            (EvidencePlanStage.SEARCH, EvidencePlanStage.CITATION),
            projection["nodes"][:2],
            strict=True,
        ):
            candidate = node["completion_import_candidate"]
            result = checker.prepare(
                request=request,
                stage=stage,
                completion_import_candidate_id=candidate[
                    "completion_import_candidate_id"
                ],
                candidate_sha256=candidate["candidate_sha256"],
            )
            check = result["completion_import_check"]
            check_ids.append(check["completion_import_check_id"])
            self.assertEqual(check["status"], "PASS")
            self.assertTrue(
                check["candidate_snapshot"]["source_terminal"][
                    "question_binding_verified"
                ]
            )
            self.assertTrue(
                check["candidate_snapshot"]["source_terminal"][
                    "capability_provenance_verified"
                ]
            )
        self.assertEqual(len(set(check_ids)), 2)

    def test_provenance_compilation_is_deterministic(self) -> None:
        bundle, graph = self._approved_source("deterministic-provenance")
        request = self._request(bundle.decomposition_bundle_id, graph)
        execution_request = pubmed_search_execution_request(
            task_id="deterministic-provenance",
            request=request,
        )
        kwargs = {
            "runs_root": self.root,
            "task_id": "deterministic-provenance",
            "source_decomposition_bundle_id": bundle.decomposition_bundle_id,
            "research_question_graph_id": graph.graph_id,
            "research_question_node_id": graph.nodes[0].node_id,
            "capability_id": PUBMED_SEARCH_CAPABILITY[0],
            "capability_version": PUBMED_SEARCH_CAPABILITY[1],
            "execution_request": execution_request,
        }

        first = compile_evidence_execution_provenance(**kwargs)
        second = compile_evidence_execution_provenance(**kwargs)

        self.assertEqual(first, second)
        self.assertEqual(first.execution_request_sha256, second.execution_request_sha256)

    def test_unknown_question_fails_before_network(self) -> None:
        bundle, graph = self._approved_source("unknown-question")
        client = _FakeClient([])
        request = replace(
            self._request(bundle.decomposition_bundle_id, graph),
            research_question_node_id="foreign-question-node",
        )

        with self.assertRaisesRegex(
            EvidenceProvenanceError,
            "one exact approved question node",
        ):
            PubMedEUtilitiesAdapter(
                email="researcher@example.org",
                client=client,
                enforce_rate_limit=False,
            ).search(
                request,
                artifact_store=EvidenceArtifactStore(self.root),
                task_id="unknown-question",
            )

        self.assertFalse(client.calls)

    def test_search_only_question_fails_before_network(self) -> None:
        bundle, graph = self._approved_source(
            "search-only-question",
            capability_classes=("evidence_search",),
        )
        client = _FakeClient([])

        with self.assertRaisesRegex(EvidenceProvenanceError, "complete Search/Citation"):
            PubMedEUtilitiesAdapter(
                email="researcher@example.org",
                client=client,
                enforce_rate_limit=False,
            ).search(
                self._request(bundle.decomposition_bundle_id, graph),
                artifact_store=EvidenceArtifactStore(self.root),
                task_id="search-only-question",
            )

        self.assertFalse(client.calls)

    def test_descriptor_drift_keeps_artifact_readable_but_closes_import(self) -> None:
        capability_root = Path(self._temporary.name) / "capabilities"
        playbook_root = Path(self._temporary.name) / "playbooks"
        policy_root = Path(self._temporary.name) / "policies"
        shutil.copytree(PROJECT_ROOT / "registry" / "capabilities", capability_root)
        shutil.copytree(PROJECT_ROOT / "registry" / "research_playbooks", playbook_root)
        shutil.copytree(PROJECT_ROOT / "registry" / "capability_policies", policy_root)
        original_registry = CapabilityRegistry(
            capability_root,
            playbook_registry_path=playbook_root,
            selection_policy_registry_path=policy_root / "selection.json",
        )
        _, graph, _, _, search, citation = self._bound_chain(
            "descriptor-drift",
            capability_registry=original_registry,
        )
        descriptor_path = capability_root / "pubmed_evidence_search.json"
        descriptor = json.loads(descriptor_path.read_text(encoding="utf-8"))
        descriptor["description"] += " Documentation-only clarification."
        descriptor_path.write_text(
            json.dumps(descriptor, indent=2) + "\n",
            encoding="utf-8",
        )
        changed_registry = CapabilityRegistry(
            capability_root,
            playbook_registry_path=playbook_root,
            selection_policy_registry_path=policy_root / "selection.json",
        )
        changed_store = EvidenceArtifactStore(
            self.root,
            capability_registry=changed_registry,
        )

        loaded = changed_store.load_evidence_manifest(
            task_id="descriptor-drift",
            manifest_id=search.manifest_id,
        )
        self.assertEqual(loaded.to_dict(), search.to_dict())
        projection = EvidenceLaneProjector(
            self.root,
            capability_registry=changed_registry,
        ).project(
            EvidenceLaneProjectionRequest(
                task_id="descriptor-drift",
                research_question_graph_id=graph.graph_id,
                research_question_node_id=graph.nodes[0].node_id,
                evidence_manifest_id=search.manifest_id,
                citation_verification_id=citation.verification_id,
            )
        )
        source = projection["nodes"][0]["completion_import_candidate"][
            "source_terminal"
        ]
        self.assertTrue(source["question_binding_verified"])
        self.assertFalse(source["capability_provenance_verified"])
        self.assertEqual(
            projection["nodes"][0]["completion_import_candidate"][
                "candidate_status"
            ],
            "SOURCE_PROVENANCE_NOT_READY",
        )

    def test_legacy_read_does_not_construct_capability_registry(self) -> None:
        store = EvidenceArtifactStore(self.root)
        manifest = PubMedEUtilitiesAdapter(
            email="researcher@example.org",
            client=_FakeClient(
                [
                    _FakeResponse(200, payload=_esearch("111")),
                    _FakeResponse(200, payload=_esummary("111")),
                ]
            ),
            enforce_rate_limit=False,
        ).search(
            PubMedSearchRequest(query="prostate cancer", retmax=1),
            artifact_store=store,
            task_id="legacy-no-registry",
        )

        self.assertIsNone(store._capability_registry)
        store.load_evidence_manifest(
            task_id="legacy-no-registry",
            manifest_id=manifest.manifest_id,
        )
        self.assertIsNone(store._capability_registry)

    def test_host_rejects_partial_question_identity(self) -> None:
        with self.assertRaisesRegex(ValueError, "identities together"):
            CodexHostBridge().search_pubmed(
                "TP53 prostate cancer",
                "partial-host-identity",
                source_decomposition_bundle_id="decomposition_1111111111111111",
            )

    def test_cross_question_projection_fails_closed(self) -> None:
        _, _, _, _, search, citation = self._bound_chain("cross-question")
        projection = EvidenceLaneProjector(self.root).project(
            EvidenceLaneProjectionRequest(
                task_id="cross-question",
                research_question_graph_id="foreign-graph",
                research_question_node_id="foreign-node",
                evidence_manifest_id=search.manifest_id,
                citation_verification_id=citation.verification_id,
            )
        )

        for node in projection["nodes"][:2]:
            candidate = node["completion_import_candidate"]
            self.assertEqual(
                candidate["candidate_status"],
                "SOURCE_PROVENANCE_NOT_READY",
            )
            self.assertFalse(candidate["source_terminal"]["question_binding_verified"])
            self.assertTrue(
                candidate["source_terminal"]["capability_provenance_verified"]
            )

    def test_search_request_tamper_is_rejected_after_index_rehash(self) -> None:
        _, _, _, store, search, _ = self._bound_chain("search-request-tamper")
        manifest_path = self._search_manifest_path(search)
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        payload["query"] = "a different query"
        self._rewrite_manifest_and_index(
            manifest_path,
            payload,
            artifact_type="evidence_search_manifest",
        )

        with self.assertRaisesRegex(
            EvidenceArtifactIntegrityError,
            "execution provenance failed",
        ):
            store.load_evidence_manifest(
                task_id="search-request-tamper",
                manifest_id=search.manifest_id,
            )

    def test_capability_provenance_tamper_is_rejected(self) -> None:
        _, _, _, store, search, _ = self._bound_chain("capability-tamper")
        manifest_path = self._search_manifest_path(search)
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        payload["execution_provenance"]["capability_descriptor_sha256"] = "0" * 64
        self._rewrite_manifest_and_index(
            manifest_path,
            payload,
            artifact_type="evidence_search_manifest",
        )

        with self.assertRaisesRegex(
            EvidenceArtifactIntegrityError,
            "execution provenance failed",
        ):
            store.load_evidence_manifest(
                task_id="capability-tamper",
                manifest_id=search.manifest_id,
            )

    def test_citation_upstream_artifact_tamper_is_rejected(self) -> None:
        _, _, _, store, search, citation = self._bound_chain("citation-upstream-tamper")
        manifest_path = (
            self.root
            / "citation-upstream-tamper"
            / "evidence"
            / search.manifest_id
            / "citation_verification"
            / citation.verification_id
            / "citation_verification_manifest.json"
        )
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        payload["execution_provenance"]["upstream_manifest_artifact"]["sha256"] = (
            "0" * 64
        )
        self._rewrite_manifest_and_index(
            manifest_path,
            payload,
            artifact_type="citation_verification_manifest",
        )

        with self.assertRaisesRegex(
            EvidenceArtifactIntegrityError,
            "execution provenance failed",
        ):
            store.load_citation_manifest(
                task_id="citation-upstream-tamper",
                evidence_manifest_id=search.manifest_id,
                verification_id=citation.verification_id,
            )

    def _bound_chain(
        self,
        task_id: str,
        *,
        capability_registry: CapabilityRegistry | None = None,
    ):
        bundle, graph = self._approved_source(task_id)
        request = self._request(bundle.decomposition_bundle_id, graph)
        store = EvidenceArtifactStore(
            self.root,
            capability_registry=capability_registry,
        )
        search = PubMedEUtilitiesAdapter(
            email="researcher@example.org",
            client=_FakeClient(
                [
                    _FakeResponse(200, payload=_esearch("111")),
                    _FakeResponse(200, payload=_esummary("111")),
                ]
            ),
            enforce_rate_limit=False,
        ).search(request, artifact_store=store, task_id=task_id)
        citation = PubMedCitationVerifier(
            PubMedEUtilitiesAdapter(
                email="researcher@example.org",
                client=_FakeClient(
                    [_FakeResponse(200, content=_efetch_xml("111"))]
                ),
                enforce_rate_limit=False,
            )
        ).verify(search, artifact_store=store)
        return bundle, graph, request, store, search, citation

    def _approved_source(
        self,
        task_id: str,
        *,
        capability_classes: tuple[str, ...] = (
            "evidence_search",
            "citation_verification",
        ),
    ):
        intent, graph, _ = _sources()
        node = replace(
            graph.nodes[0],
            candidate_capability_classes=capability_classes,
            dependencies=(),
        )
        graph = replace(graph, nodes=(node,), edges=())
        review = ScientificReviewer(_ReviewClient()).review(graph)
        bundle = TaskDecompositionBundleStore(self.root).persist(
            task_id=task_id,
            intent=intent,
            question_graph=graph,
            scientific_review=review,
            source_type=DecompositionBundleSourceType.MIGRATED_SOURCE,
        )
        return bundle, graph

    @staticmethod
    def _request(bundle_id, graph):
        return QuestionBoundPubMedSearchRequest(
            query='"TP53"[Title/Abstract] AND "prostate cancer"[Title/Abstract]',
            source_decomposition_bundle_id=bundle_id,
            research_question_graph_id=graph.graph_id,
            research_question_node_id=graph.nodes[0].node_id,
            retmax=1,
        )

    def _search_manifest_path(self, search):
        return (
            self.root
            / search.task_id
            / "evidence"
            / search.manifest_id
            / "evidence_manifest.json"
        )

    @staticmethod
    def _rewrite_manifest_and_index(
        manifest_path: Path,
        payload: dict[str, object],
        *,
        artifact_type: str,
    ) -> None:
        content = json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        manifest_path.write_bytes(content)
        index_path = manifest_path.parent / "artifact_index.json"
        index = json.loads(index_path.read_text(encoding="utf-8"))
        reference = next(
            item for item in index["files"] if item["artifact_type"] == artifact_type
        )
        import hashlib

        reference["sha256"] = hashlib.sha256(content).hexdigest()
        reference["byte_size"] = len(content)
        index_path.write_text(
            json.dumps(index, sort_keys=True, separators=(",", ":")),
            encoding="utf-8",
        )

    @staticmethod
    def _validate_schema(name: str, payload: dict[str, object]) -> None:
        schema = json.loads((PROJECT_ROOT / "schemas" / name).read_text())
        Draft202012Validator.check_schema(schema)
        Draft202012Validator(schema).validate(payload)


if __name__ == "__main__":
    unittest.main()
