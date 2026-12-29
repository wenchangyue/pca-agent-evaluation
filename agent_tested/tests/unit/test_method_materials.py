from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from datetime import UTC, datetime, timedelta
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import httpx
import jsonschema
from pypdf import PdfWriter
from pypdf.generic import (
    DecodedStreamObject,
    DictionaryObject,
    NameObject,
)

from pca_research_agent.evidence.artifacts import (
    EvidenceArtifactIntegrityError,
)
from pca_research_agent.evidence.method_materials import (
    DownloadedMethodMaterial,
    HTTPMethodMaterialDownloadClient,
    MethodMaterialCache,
    MethodMaterialCatalog,
    MethodMaterialError,
    MethodMaterialWorkflowStore,
    OfficialMethodMaterialWorkflow,
    PDFInspection,
    PDFMethodMaterialInspector,
    locate_default_method_material_catalog,
)
from pca_research_agent.runtime.events import RunEventStore, RunStage
from pca_research_agent.task_completion.current_state import (
    ResearchTaskCompletionStateResolver,
)
from tests.unit.test_full_text import (
    FIXED_TIME,
    PMID,
    FakePMCAdapter,
    _approved_appraisal,
    _workflow,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _synthetic_method_pdf() -> bytes:
    writer = PdfWriter()
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    font_reference = writer._add_object(font)
    for page_number in range(1, 71):
        page = writer.add_blank_page(width=612, height=792)
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_reference})}
        )
        stream = DecodedStreamObject()
        stream.set_data(
            (
                f"BT /F1 12 Tf 72 720 Td (Synthetic ROBINS-E fixture page {page_number}) Tj ET"
            ).encode("ascii")
        )
        page[NameObject("/Contents")] = writer._add_object(stream)
    output = BytesIO()
    writer.write(output)
    return output.getvalue()


FAKE_PDF = _synthetic_method_pdf()


class FakeDownloader:
    def __init__(
        self,
        *,
        response_media_type: str = "application/pdf",
    ) -> None:
        self.response_media_type = response_media_type
        self.calls = 0

    def download(self, binding: object) -> DownloadedMethodMaterial:
        del binding
        self.calls += 1
        return DownloadedMethodMaterial(
            content=FAKE_PDF,
            final_host="drive.usercontent.google.com",
            response_media_type=self.response_media_type,
            request_attempts=2,
        )


class FakeInspector:
    def __init__(self) -> None:
        self.calls = 0

    def inspect(
        self,
        content: bytes,
        *,
        max_pages: int,
        required_markers: tuple[str, ...],
    ) -> PDFInspection:
        self.calls += 1
        if content != FAKE_PDF or max_pages != 100 or len(required_markers) != 3:
            raise AssertionError("Workflow changed the catalog-controlled input")
        return PDFInspection(
            page_count=70,
            extracted_character_count=135_674,
            normalized_text_sha256="a" * 64,
            required_markers_verified=True,
            encrypted=False,
            javascript_present=False,
        )


def _complete_full_text(root: Path, task_id: str) -> dict[str, object]:
    source = _approved_appraisal(root, task_id=task_id)
    return _workflow(root, FakePMCAdapter()).materialize(
        task_id=task_id,
        appraisal_workflow_id=source[0],
        appraisal_id=source[1],
    )["full_text_method_manifest"]


def _rewrite_terminal_payload_sha256(event_path: Path, payload_sha256: str) -> None:
    lines = event_path.read_text(encoding="utf-8").splitlines()
    terminal = json.loads(lines[-1])
    terminal["payload_sha256"] = payload_sha256
    event_identity = dict(terminal)
    event_identity.pop("event_id")
    terminal["event_id"] = "event_" + hashlib.sha256(
        json.dumps(
            event_identity,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()[:16]
    lines[-1] = json.dumps(terminal, separators=(",", ":"), sort_keys=True)
    event_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _material_workflow(
    root: Path,
    cache_root: Path,
    *,
    catalog: MethodMaterialCatalog | None = None,
    downloader: FakeDownloader | None = None,
    inspector: FakeInspector | None = None,
    clock: object = None,
) -> OfficialMethodMaterialWorkflow:
    return OfficialMethodMaterialWorkflow(
        runs_root=root,
        cache_root=cache_root,
        catalog=catalog,
        downloader=downloader or FakeDownloader(),
        inspector=inspector or FakeInspector(),
        clock=clock or (lambda: FIXED_TIME),
    )


def _pending_robins_e_catalog(directory: Path) -> MethodMaterialCatalog:
    payload = json.loads(locate_default_method_material_catalog().read_text(encoding="utf-8"))
    for binding in payload["bindings"]:
        if binding["method_id"] != "pca.method.robins_e_2024":
            continue
        binding["status"] = "PENDING_VERIFICATION"
        for field in (
            "download_url",
            "media_type",
            "max_bytes",
            "max_pages",
            "extraction_strategy",
            "verified_on",
        ):
            binding[field] = None
        binding["allowed_hosts"] = []
        binding["required_markers"] = []
        binding["rationale"] = "Fixture leaves this binding unverified."
    path = directory / "catalog.json"
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return MethodMaterialCatalog(path)


def _minimal_pdf(text: str) -> bytes:
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    writer = PdfWriter()
    page = writer.add_blank_page(width=612, height=792)
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    page[NameObject("/Resources")] = DictionaryObject(
        {NameObject("/Font"): DictionaryObject({NameObject("/F1"): writer._add_object(font)})}
    )
    stream = DecodedStreamObject()
    stream.set_data(f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("ascii"))
    page[NameObject("/Contents")] = writer._add_object(stream)
    output = BytesIO()
    writer.write(output)
    return output.getvalue()


class OfficialMethodMaterialWorkflowTests(unittest.TestCase):
    def test_complete_result_is_auditable_schema_valid_and_idempotent(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = Path(temp_dir)
            root = workspace / "runs"
            cache = workspace / "cache"
            task_id = "method-material-complete"
            source = _complete_full_text(root, task_id)
            downloader = FakeDownloader()
            inspector = FakeInspector()
            workflow = _material_workflow(
                root,
                cache,
                downloader=downloader,
                inspector=inspector,
            )

            first = workflow.materialize(
                task_id=task_id,
                full_text_workflow_id=str(source["workflow_id"]),
                full_text_materialization_id=str(source["materialization_id"]),
            )
            second = workflow.materialize(
                task_id=task_id,
                full_text_workflow_id=str(source["workflow_id"]),
                full_text_materialization_id=str(source["materialization_id"]),
            )

            self.assertEqual(first, second)
            self.assertEqual(first["status"], "COMPLETE")
            manifest = first["method_material_manifest"]
            self.assertEqual(manifest["unique_method_count"], 1)
            self.assertEqual(manifest["verified_material_count"], 1)
            self.assertEqual(manifest["unavailable_material_count"], 0)
            self.assertTrue(manifest["can_proceed_to_appraisal_dossier"])
            for field in (
                "risk_of_bias_assessed",
                "applicability_assessed",
                "grade_certainty_assessed",
                "body_of_evidence_synthesized",
                "human_adjudication_completed",
                "can_enter_claim_ledger",
            ):
                self.assertFalse(manifest[field])
            record = manifest["records"][0]
            self.assertEqual(
                record["material_status"],
                "VERIFIED_EXTERNAL_MATERIAL",
            )
            self.assertFalse(Path(record["cache_key"]).is_absolute())
            self.assertNotIn(str(cache), json.dumps(manifest))
            self.assertEqual((downloader.calls, inspector.calls), (1, 1))
            self.assertEqual(list(root.rglob("*.pdf")), [])
            cached = list(cache.rglob("*.pdf"))
            self.assertEqual(len(cached), 1)
            self.assertEqual(cached[0].read_bytes(), FAKE_PDF)

            workflow_id = manifest["workflow_id"]
            events = RunEventStore(root).events(
                task_id=task_id,
                workflow_id=workflow_id,
            )
            self.assertEqual(
                [event.stage for event in events],
                [
                    RunStage.FULL_TEXT_METHOD_APPROVED,
                    RunStage.METHOD_MATERIAL_CATALOG_SNAPSHOTTED,
                    RunStage.METHOD_MATERIAL_RESOLUTION_COMPLETED,
                    RunStage.APPROVED,
                ],
            )
            event_schema = json.loads((PROJECT_ROOT / "schemas/run_event.schema.json").read_text())
            for event in events:
                jsonschema.validate(event.to_dict(), event_schema)

            store = MethodMaterialWorkflowStore(root)
            loaded = store.load_manifest(
                task_id=task_id,
                workflow_id=workflow_id,
                resolution_id=manifest["resolution_id"],
            )
            self.assertEqual(loaded, manifest)
            before_inventory = tuple(root.rglob("*"))
            inventory = store.terminal_inventory(task_id=task_id)
            current = ResearchTaskCompletionStateResolver(root).discover(
                task_id=task_id
            )
            after_inventory = tuple(root.rglob("*"))
            self.assertEqual(len(inventory), 1)
            self.assertEqual(inventory[0][0], manifest)
            self.assertEqual(
                inventory[0][1].sha256,
                hashlib.sha256(
                    (root / inventory[0][1].relative_path).read_bytes()
                ).hexdigest(),
            )
            self.assertEqual(current["schema_version"], "1.1.0")
            self.assertEqual(current["status"], "UPSTREAM_EVIDENCE_READY")
            self.assertEqual(current["next_action"], "PREPARE_APPRAISAL_DOSSIER")
            self.assertEqual(current["upstream_frontier"]["status"], "COMPLETE")
            self.assertEqual(before_inventory, after_inventory)
            for artifact_type, schema_name in (
                (
                    "method_material_catalog_snapshot",
                    "method_material_catalog_snapshot.schema.json",
                ),
                (
                    "method_material_resolution",
                    "method_material_resolution.schema.json",
                ),
            ):
                payload = store.load_stage(
                    task_id=task_id,
                    workflow_id=workflow_id,
                    artifact_type=artifact_type,
                )
                schema = json.loads((PROJECT_ROOT / "schemas" / schema_name).read_text())
                jsonschema.validate(payload, schema)
            manifest_schema = json.loads(
                (PROJECT_ROOT / "schemas/method_material_manifest.schema.json").read_text()
            )
            jsonschema.validate(manifest, manifest_schema)

    def test_pending_binding_blocks_entire_batch_without_download(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = Path(temp_dir)
            root = workspace / "runs"
            task_id = "method-material-pending"
            source = _complete_full_text(root, task_id)
            downloader = FakeDownloader()
            inspector = FakeInspector()
            catalog = _pending_robins_e_catalog(workspace)
            result = _material_workflow(
                root,
                workspace / "cache",
                catalog=catalog,
                downloader=downloader,
                inspector=inspector,
            ).materialize(
                task_id=task_id,
                full_text_workflow_id=str(source["workflow_id"]),
                full_text_materialization_id=str(source["materialization_id"]),
            )

            self.assertEqual(result["status"], "BLOCKED")
            manifest = result["method_material_manifest"]
            self.assertEqual(manifest["verified_material_count"], 0)
            self.assertEqual(manifest["unavailable_material_count"], 1)
            self.assertFalse(manifest["can_proceed_to_appraisal_dossier"])
            self.assertEqual(
                manifest["records"][0]["material_status"],
                "MATERIAL_BINDING_UNAVAILABLE",
            )
            self.assertEqual((downloader.calls, inspector.calls), (0, 0))
            self.assertEqual(
                result["run_state"]["current_stage"],
                RunStage.BLOCKED.value,
            )
            before_discovery = tuple(root.rglob("*"))
            current = ResearchTaskCompletionStateResolver(
                root,
                method_material_catalog=catalog,
            ).discover(task_id=task_id)
            after_discovery = tuple(root.rglob("*"))
            self.assertEqual(current["schema_version"], "1.1.0")
            self.assertEqual(current["status"], "UPSTREAM_EVIDENCE_BLOCKED")
            self.assertEqual(current["next_action"], "RESOLVE_METHOD_MATERIAL")
            self.assertEqual(
                current["upstream_frontier"]["result_id"],
                manifest["resolution_id"],
            )
            self.assertEqual(
                current["upstream_frontier"]["unavailable_material_count"],
                1,
            )
            self.assertFalse(any(current["permissions"].values()))
            self.assertEqual(before_discovery, after_discovery)

    def test_current_state_selects_latest_terminal_for_same_source_and_catalog(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = Path(temp_dir)
            root = workspace / "runs"
            task_id = "method-material-ambiguous"
            source = _complete_full_text(root, task_id)
            results = []
            for index, resolved_at in enumerate(
                (FIXED_TIME, FIXED_TIME + timedelta(days=1))
            ):
                results.append(
                    _material_workflow(
                        root,
                        workspace / f"cache-{index}",
                        clock=lambda value=resolved_at: value,
                    ).materialize(
                        task_id=task_id,
                        full_text_workflow_id=str(source["workflow_id"]),
                        full_text_materialization_id=str(source["materialization_id"]),
                    )
                )

            current = ResearchTaskCompletionStateResolver(root).discover(task_id=task_id)
            self.assertEqual(current["status"], "UPSTREAM_EVIDENCE_READY")
            self.assertEqual(current["upstream_frontier"]["terminal_count"], 2)
            self.assertTrue(current["upstream_frontier"]["current_catalog_match"])
            self.assertEqual(
                current["upstream_frontier"]["result_id"],
                results[-1]["method_material_manifest"]["resolution_id"],
            )

    def test_current_state_marks_noncurrent_catalog_terminal_stale(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = Path(temp_dir)
            root = workspace / "runs"
            task_id = "method-material-stale"
            source = _complete_full_text(root, task_id)
            custom_catalog = _pending_robins_e_catalog(workspace)
            result = _material_workflow(
                root,
                workspace / "cache",
                catalog=custom_catalog,
            ).materialize(
                task_id=task_id,
                full_text_workflow_id=str(source["workflow_id"]),
                full_text_materialization_id=str(source["materialization_id"]),
            )
            self.assertEqual(result["status"], "BLOCKED")

            current = ResearchTaskCompletionStateResolver(root).discover(task_id=task_id)
            self.assertEqual(current["status"], "UPSTREAM_EVIDENCE_STALE")
            self.assertEqual(
                current["next_action"],
                "RERUN_METHOD_MATERIAL_RESOLUTION",
            )
            self.assertFalse(current["upstream_frontier"]["current_catalog_match"])

    def test_terminal_inventory_rejects_tampered_event_chain(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = Path(temp_dir)
            root = workspace / "runs"
            task_id = "method-material-inventory-tamper"
            source = _complete_full_text(root, task_id)
            result = _material_workflow(
                root,
                workspace / "cache",
            ).materialize(
                task_id=task_id,
                full_text_workflow_id=str(source["workflow_id"]),
                full_text_materialization_id=str(source["materialization_id"]),
            )
            workflow_id = result["method_material_manifest"]["workflow_id"]
            event_path = root / task_id / "workflows" / workflow_id / "events.jsonl"
            lines = event_path.read_text(encoding="utf-8").splitlines()
            terminal = json.loads(lines[-1])
            terminal["payload_sha256"] = "0" * 64
            lines[-1] = json.dumps(terminal, separators=(",", ":"), sort_keys=True)
            event_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

            with self.assertRaisesRegex(
                MethodMaterialError,
                "terminal event chain is invalid",
            ):
                MethodMaterialWorkflowStore(root).terminal_inventory(task_id=task_id)

    def test_terminal_inventory_rejects_tampered_e2b_source_event_chain(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = Path(temp_dir)
            root = workspace / "runs"
            task_id = "method-material-source-event-tamper"
            source = _complete_full_text(root, task_id)
            _material_workflow(
                root,
                workspace / "cache",
            ).materialize(
                task_id=task_id,
                full_text_workflow_id=str(source["workflow_id"]),
                full_text_materialization_id=str(source["materialization_id"]),
            )
            event_path = (
                root
                / task_id
                / "workflows"
                / str(source["workflow_id"])
                / "events.jsonl"
            )
            lines = event_path.read_text(encoding="utf-8").splitlines()
            terminal = json.loads(lines[-1])
            terminal["payload_sha256"] = "0" * 64
            lines[-1] = json.dumps(terminal, separators=(",", ":"), sort_keys=True)
            event_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

            with self.assertRaisesRegex(
                MethodMaterialError,
                "source E2b event chain is invalid",
            ):
                MethodMaterialWorkflowStore(root).terminal_inventory(task_id=task_id)

    def test_terminal_inventory_ignores_incomplete_staging_and_stray_entries(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir) / "runs"
            task_id = "method-material-in-flight"
            workflows = root / task_id / "workflows"
            incomplete_id = "method_material_1111111111111111"
            (workflows / incomplete_id).mkdir(parents=True)
            staging_id = "method_material_2222222222222222"
            resolution_id = "method_material_result_" + hashlib.sha256(
                staging_id.encode()
            ).hexdigest()[:16]
            (
                workflows
                / staging_id
                / "final"
                / f".{resolution_id}.interrupted"
            ).mkdir(parents=True)
            (workflows / staging_id / "final" / ".DS_Store").write_text(
                "finder metadata",
                encoding="utf-8",
            )
            (workflows / staging_id / "final" / "unrelated-result").mkdir()

            before = tuple(root.rglob("*"))
            inventory = MethodMaterialWorkflowStore(root).terminal_inventory(
                task_id=task_id
            )
            current = ResearchTaskCompletionStateResolver(root).discover(
                task_id=task_id
            )
            after = tuple(root.rglob("*"))

            self.assertEqual(inventory, ())
            self.assertEqual(current["status"], "NOT_STARTED")
            self.assertEqual(before, after)

    def test_terminal_inventory_suppresses_e2c0_when_e2c1_exists(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir) / "runs"
            task_id = "method-material-downstream"
            (
                root
                / task_id
                / "workflows"
                / "dossier_1111111111111111"
            ).mkdir(parents=True)

            inventory = MethodMaterialWorkflowStore(root).terminal_inventory(
                task_id=task_id
            )
            current = ResearchTaskCompletionStateResolver(root).discover(
                task_id=task_id
            )

            self.assertEqual(inventory, ())
            self.assertEqual(current["status"], "NOT_STARTED")
            self.assertEqual(
                current["next_action"],
                "PROPOSE_INITIAL_DELIVERY_SCOPE",
            )

    def test_terminal_inventory_rejects_intact_chain_with_wrong_terminal_binding(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = Path(temp_dir)
            root = workspace / "runs"
            task_id = "method-material-binding-tamper"
            source = _complete_full_text(root, task_id)
            result = _material_workflow(
                root,
                workspace / "cache",
            ).materialize(
                task_id=task_id,
                full_text_workflow_id=str(source["workflow_id"]),
                full_text_materialization_id=str(source["materialization_id"]),
            )
            workflow_id = str(result["method_material_manifest"]["workflow_id"])
            event_path = root / task_id / "workflows" / workflow_id / "events.jsonl"
            _rewrite_terminal_payload_sha256(event_path, "0" * 64)

            with self.assertRaisesRegex(
                MethodMaterialError,
                "terminal event does not bind its manifest",
            ):
                MethodMaterialWorkflowStore(root).terminal_inventory(task_id=task_id)

    def test_terminal_inventory_rejects_e2b_intact_chain_with_wrong_binding(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = Path(temp_dir)
            root = workspace / "runs"
            task_id = "method-material-source-binding-tamper"
            source = _complete_full_text(root, task_id)
            _material_workflow(
                root,
                workspace / "cache",
            ).materialize(
                task_id=task_id,
                full_text_workflow_id=str(source["workflow_id"]),
                full_text_materialization_id=str(source["materialization_id"]),
            )
            event_path = (
                root
                / task_id
                / "workflows"
                / str(source["workflow_id"])
                / "events.jsonl"
            )
            _rewrite_terminal_payload_sha256(event_path, "0" * 64)

            with self.assertRaisesRegex(
                MethodMaterialError,
                "source E2b terminal does not bind its manifest",
            ):
                MethodMaterialWorkflowStore(root).terminal_inventory(task_id=task_id)

    def test_incomplete_e2b_source_is_rejected_before_workflow_creation(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = Path(temp_dir)
            root = workspace / "runs"
            task_id = "method-material-incomplete"
            source_ids = _approved_appraisal(root, task_id=task_id)
            source = _workflow(
                root,
                FakePMCAdapter(id_record={"requested-id": PMID, "pmid": PMID}),
            ).materialize(
                task_id=task_id,
                appraisal_workflow_id=source_ids[0],
                appraisal_id=source_ids[1],
            )["full_text_method_manifest"]

            with self.assertRaisesRegex(
                MethodMaterialError,
                "Only a complete E2b batch",
            ):
                _material_workflow(
                    root,
                    workspace / "cache",
                ).materialize(
                    task_id=task_id,
                    full_text_workflow_id=str(source["workflow_id"]),
                    full_text_materialization_id=str(source["materialization_id"]),
                )
            self.assertEqual(
                list((root / task_id / "workflows").glob("method_material_*")),
                [],
            )

    def test_source_tampering_is_rejected_before_download(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = Path(temp_dir)
            root = workspace / "runs"
            task_id = "method-material-tamper"
            source = _complete_full_text(root, task_id)
            manifest_path = (
                root
                / task_id
                / "workflows"
                / str(source["workflow_id"])
                / "final"
                / str(source["materialization_id"])
                / "full_text_method_manifest.json"
            )
            manifest_path.write_bytes(manifest_path.read_bytes() + b"\n")
            downloader = FakeDownloader()

            with self.assertRaises(EvidenceArtifactIntegrityError):
                _material_workflow(
                    root,
                    workspace / "cache",
                    downloader=downloader,
                ).materialize(
                    task_id=task_id,
                    full_text_workflow_id=str(source["workflow_id"]),
                    full_text_materialization_id=str(source["materialization_id"]),
                )
            self.assertEqual(downloader.calls, 0)

    def test_recovery_after_resolution_event_does_not_redownload(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = Path(temp_dir)
            root = workspace / "runs"
            task_id = "method-material-recovery"
            source = _complete_full_text(root, task_id)
            downloader = FakeDownloader()
            first = _material_workflow(
                root,
                workspace / "cache",
                downloader=downloader,
            )
            with (
                patch.object(
                    first._store,
                    "persist_manifest",
                    side_effect=RuntimeError("simulated interruption"),
                ),
                self.assertRaisesRegex(
                    RuntimeError,
                    "simulated interruption",
                ),
            ):
                first.materialize(
                    task_id=task_id,
                    full_text_workflow_id=str(source["workflow_id"]),
                    full_text_materialization_id=str(source["materialization_id"]),
                )

            later_same_day = datetime(2026, 7, 29, 23, 59, tzinfo=UTC)
            recovered = _material_workflow(
                root,
                workspace / "cache",
                downloader=downloader,
                clock=lambda: later_same_day,
            ).materialize(
                task_id=task_id,
                full_text_workflow_id=str(source["workflow_id"]),
                full_text_materialization_id=str(source["materialization_id"]),
            )
            self.assertEqual(recovered["status"], "COMPLETE")
            self.assertEqual(downloader.calls, 1)
            self.assertEqual(
                recovered["method_material_manifest"]["resolved_at_utc"],
                FIXED_TIME.isoformat(),
            )

    def test_misbehaving_downloader_media_type_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = Path(temp_dir)
            root = workspace / "runs"
            task_id = "method-material-media"
            source = _complete_full_text(root, task_id)
            with self.assertRaisesRegex(MethodMaterialError, "allowed PDF"):
                _material_workflow(
                    root,
                    workspace / "cache",
                    downloader=FakeDownloader(response_media_type="text/html"),
                ).materialize(
                    task_id=task_id,
                    full_text_workflow_id=str(source["workflow_id"]),
                    full_text_materialization_id=str(source["materialization_id"]),
                )


class PDFMethodMaterialInspectorTests(unittest.TestCase):
    def test_valid_pdf_binds_all_required_markers(self) -> None:
        markers = ("Marker Alpha", "Marker Beta", "Marker Gamma")
        inspection = PDFMethodMaterialInspector().inspect(
            _minimal_pdf(" ".join(markers)),
            max_pages=2,
            required_markers=markers,
        )
        self.assertEqual(inspection.page_count, 1)
        self.assertGreater(inspection.extracted_character_count, 0)
        self.assertTrue(inspection.required_markers_verified)

    def test_invalid_magic_javascript_page_limit_and_marker_fail_closed(
        self,
    ) -> None:
        inspector = PDFMethodMaterialInspector()
        valid = _minimal_pdf("Marker Alpha Marker Beta Marker Gamma")
        cases = (
            (b"not-a-pdf", 2, ("Marker",), "signature"),
            (valid + b"/JavaScript", 2, ("Marker",), "JavaScript"),
            (valid, 0, ("Marker",), "page count"),
            (valid, 2, ("Missing",), "marker"),
        )
        for content, max_pages, markers, message in cases:
            with (
                self.subTest(message=message),
                self.assertRaisesRegex(
                    MethodMaterialError,
                    message,
                ),
            ):
                inspector.inspect(
                    content,
                    max_pages=max_pages,
                    required_markers=markers,
                )


class HTTPMethodMaterialDownloadClientTests(unittest.TestCase):
    def setUp(self) -> None:
        self.binding = MethodMaterialCatalog().binding(
            "pca.method.robins_e_2024",
            "0.1.0",
        )

    def test_redirect_outside_allowlist_and_wrong_media_fail_closed(
        self,
    ) -> None:
        responses = (
            httpx.Response(
                302,
                headers={"location": "https://evil.example/material.pdf"},
            ),
            httpx.Response(
                200,
                headers={"content-type": "text/html"},
                content=b"<html>not a PDF</html>",
            ),
        )
        for response in responses:
            with self.subTest(status=response.status_code):
                client = httpx.Client(
                    transport=httpx.MockTransport(lambda request, response=response: response)
                )
                downloader = HTTPMethodMaterialDownloadClient(
                    client=client,
                    sleeper=lambda seconds: None,
                )
                with self.assertRaises(MethodMaterialError):
                    downloader.download(self.binding)

    def test_stream_size_limit_is_enforced(self) -> None:
        content = b"x" * (int(self.binding.max_bytes or 0) + 1)
        client = httpx.Client(
            transport=httpx.MockTransport(
                lambda request: httpx.Response(
                    200,
                    headers={"content-type": "application/pdf"},
                    content=content,
                )
            )
        )
        downloader = HTTPMethodMaterialDownloadClient(
            client=client,
            sleeper=lambda seconds: None,
        )
        with self.assertRaisesRegex(MethodMaterialError, "size exceeds"):
            downloader.download(self.binding)

    def test_retry_is_bounded_and_counted(self) -> None:
        calls = 0
        sleeps: list[float] = []

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            if calls == 1:
                return httpx.Response(
                    503,
                    headers={"retry-after": "0"},
                )
            return httpx.Response(
                200,
                headers={"content-type": "application/pdf"},
                content=FAKE_PDF,
            )

        downloader = HTTPMethodMaterialDownloadClient(
            client=httpx.Client(transport=httpx.MockTransport(handler)),
            sleeper=sleeps.append,
        )
        downloaded = downloader.download(self.binding)
        self.assertEqual(downloaded.content, FAKE_PDF)
        self.assertEqual(downloaded.request_attempts, 2)
        self.assertEqual((calls, sleeps), (2, [0.0]))


class MethodMaterialCatalogAndCacheTests(unittest.TestCase):
    def test_catalog_covers_seven_methods_and_only_robins_e_is_verified(
        self,
    ) -> None:
        catalog = MethodMaterialCatalog()
        snapshot = catalog.snapshot_payload(snapshotted_at_utc=FIXED_TIME.isoformat())
        bindings = snapshot["source_file"]["payload"]["bindings"]
        self.assertEqual(len(bindings), 7)
        self.assertEqual(
            [item["method_id"] for item in bindings if item["status"] == "RUNTIME_FETCH_VERIFIED"],
            ["pca.method.robins_e_2024"],
        )
        schema = json.loads(
            (PROJECT_ROOT / "schemas/method_material_catalog_snapshot.schema.json").read_text()
        )
        jsonschema.validate(snapshot, schema)

    def test_duplicate_catalog_binding_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            payload = json.loads(locate_default_method_material_catalog().read_text())
            payload["bindings"].append(dict(payload["bindings"][-1]))
            path = Path(temp_dir) / "catalog.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(
                MethodMaterialError,
                "non-unique elements",
            ):
                MethodMaterialCatalog(path)

    def test_cache_is_content_addressed_private_and_reusable(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            cache = MethodMaterialCache(root)
            first = cache.persist(
                method_id="pca.method.robins_e_2024",
                method_version="0.1.0",
                content=FAKE_PDF,
            )
            second = cache.persist(
                method_id="pca.method.robins_e_2024",
                method_version="0.1.0",
                content=FAKE_PDF,
            )
            self.assertEqual(first, second)
            self.assertFalse(Path(first).is_absolute())
            target = root / first
            self.assertEqual(target.read_bytes(), FAKE_PDF)
            self.assertEqual(target.stat().st_mode & 0o777, 0o600)


if __name__ == "__main__":
    unittest.main()
