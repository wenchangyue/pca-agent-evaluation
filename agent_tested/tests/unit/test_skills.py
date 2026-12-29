"""Packaged instruction integrity, deterministic retrieval and source-bound generation."""
import csv
import hashlib
import importlib.util
import json
import re
from pathlib import Path

import pytest

from pca_research_agent.resources import package_directory
from pca_research_agent.skill_library import read_skill, retrieve_skills

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("build_database_skills", ROOT / "scripts/build_database_skills.py")
generator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(generator)


def test_skill_format_and_counts():
    cards = list(package_directory("skills").glob("*/SKILL.md"))
    metadata = [read_skill(p.read_text()) for p in cards]
    assert len(cards) == 73
    assert len({m["name"] for m in metadata}) == 73
    assert sum(m["kind"] == "task" for m in metadata) == 13
    assert sum(m["kind"] == "database" for m in metadata) == 60
    assert all(m["name"] == p.parent.name for m, p in zip(metadata, cards, strict=True))


def test_retrieval():
    result = retrieve_skills("PTEN deletion disease-free survival provisional")
    top = {m["name"] for m in result["matches"][:3]}
    assert top & {"release_and_endpoint_choice", "gene_alteration_vs_outcome"}
    assert len(result["skills"]) == 3
    assert [s["name"] for s in result["skills"]] == [m["name"] for m in result["matches"][:3]]
    assert retrieve_skills("single-cell")["matches"][0]["name"] == "single_cell"
    named = retrieve_skills(name="single_cell")
    assert named["text"] == (package_directory("skills") / "single_cell/SKILL.md").read_text()
    assert "host-computed, not agent-verified" in named["text"]
    assert len(retrieve_skills(kind="task")["matches"]) == 13
    assert retrieve_skills("zzzznonexistent")["matches"] == []
    with pytest.raises(ValueError, match="Unknown skill name"):
        retrieve_skills(name="../missing")
    with pytest.raises(ValueError, match="kind must"):
        retrieve_skills(kind="invalid")
    assert result == retrieve_skills("PTEN deletion disease-free survival provisional")


@pytest.fixture
def release_fixture(tmp_path, monkeypatch):
    release = tmp_path / "release"
    release.mkdir()
    row = {"cohort_id": "FIXTURE1", "cohort_name": "Synthetic cohort", "study_accession": "study",
           "portal_study_id": "study", "related_accessions": "alias", "assay_type": "DNA",
           "verification_status": "VERIFIED", "expression_unit": ""}
    with (release / "cohort_registry.tsv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row), delimiter="\t")
        writer.writeheader()
        writer.writerow(row)
    (release / "overlap_edges.tsv").write_text("left_dataset_id\tright_dataset_id\nalias\tpartner\n")
    files = [{"path": name, "sha256": generator.sha256(release / name)}
             for name in ("cohort_registry.tsv", "overlap_edges.tsv")]
    (release / "release_manifest.json").write_text(json.dumps({"release_version": "0.3.0", "files": files}))
    digest = generator.sha256(release / "release_manifest.json")
    monkeypatch.setattr(generator, "MANIFEST_SHA256", digest)
    (release / "SHA256SUMS").write_text("".join(f'{f["sha256"]}  {f["path"]}\n' for f in files)
                                        + f"{digest}  release_manifest.json\n")
    assessment = tmp_path / "assessment.json"
    assessment.write_text(json.dumps({"positive_assessments": [
        {"study_id": "study", "assessment_id": "UA-9999"}]}))
    pins = tmp_path / "pins.json"
    pins.write_text(json.dumps({"assessments": [{"path": str(assessment),
                                                "sha256": generator.sha256(assessment)}]}))
    return release, tmp_path / "output", pins


def test_generation_count_idempotence_and_pinned_admission(release_fixture):
    release, output, pins = release_fixture
    count = generator.build_skills(release, output, pins)
    with (release / "cohort_registry.tsv").open() as stream:
        assert count == len(list(csv.DictReader(stream, delimiter="\t")))
    before = {p.relative_to(output): p.read_bytes() for p in output.glob("*/SKILL.md")}
    generator.build_skills(release, output, pins)
    assert before == {p.relative_to(output): p.read_bytes() for p in output.glob("*/SKILL.md")}
    text = next(output.glob("*/SKILL.md")).read_text()
    assert "ADMITTED (UA-9999)" in text
    assert "expression_unit: unknown" in text
    assert "partner" in text and "Do not use as independent validation" in text
    assert read_skill(text)["status"] == "VERIFIED_SOURCE"
    assert generator.admission_status({"portal_study_id": "other", "study_accession": "study"},
                                      {"study": ["UA-9999"]}).startswith("NOT_AGENT_EXECUTABLE")


@pytest.mark.parametrize("member", ["release_manifest.json", "cohort_registry.tsv", "SHA256SUMS"])
def test_generator_stops_before_writing_on_hash_mismatch(release_fixture, member):
    release, output, pins = release_fixture
    path = release / member
    path.write_text(path.read_text() + "tampered\n")
    with pytest.raises(ValueError):
        generator.build_skills(release, output, pins)
    assert not output.exists()


def test_bad_assessment_pin_stops(release_fixture):
    release, output, pins = release_fixture
    payload = json.loads(pins.read_text())
    payload["assessments"][0]["sha256"] = "0" * 64
    pins.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="Assessment sha256 mismatch"):
        generator.build_skills(release, output, pins)
    assert not output.exists()


def test_committed_generated_cards_match_release_when_available(tmp_path):
    release = generator.DEFAULT_RELEASE
    if not release.is_dir():
        pytest.skip("Independent release is not present on this machine")
    count = generator.build_skills(release, tmp_path, ROOT / "config/upstream_use_assessments.json")
    existing = package_directory("skills")
    assert count == len(list(existing.glob("cohort_*/SKILL.md"))) == 35
    for path in tmp_path.glob("*/SKILL.md"):
        assert hashlib.sha256(path.read_bytes()).digest() == hashlib.sha256(
            (existing / path.relative_to(tmp_path)).read_bytes()).digest()


def test_verified_source_precedes_lead_at_equal_score(tmp_path, monkeypatch):
    template = retrieve_skills(name="single_cell")["text"]
    for name, status in (("aaa_lead", "UNVERIFIED_LEAD"), ("zzz_verified", "VERIFIED_SOURCE")):
        _, front, body = template.split("---", 2)
        metadata = json.loads(front)
        metadata.update(name=name, status=status, kind="database",
                        description="Shared matching resource", keywords=["shared"])
        body = re.sub(r"## Default choices when unspecified\n.*?(?=## Steps)",
                      "", body, flags=re.DOTALL)
        folder = tmp_path / name
        folder.mkdir()
        (folder / "SKILL.md").write_text("---\n" + json.dumps(metadata) + "\n---" + body)
    monkeypatch.setattr("pca_research_agent.skill_library.package_directory", lambda _: tmp_path)
    for query in ("shared", None):
        result = retrieve_skills(query, kind="database")
        assert [m["name"] for m in result["matches"]] == ["zzz_verified", "aaa_lead"]


def test_lead_generation_preserves_source_and_is_idempotent(tmp_path):
    source = generator.DEFAULT_LEADS
    before = source.read_bytes()
    assert generator.build_lead_skills(source, tmp_path) == 21
    cards = {p.parent.name: p.read_text() for p in tmp_path.glob("*/SKILL.md")}
    entries = re.findall(r"^### (\d+)\. ([^\n]+)\n(.*?)(?=^#{2,3} |\Z)",
                         before.decode(), flags=re.MULTILINE | re.DOTALL)
    assert len(entries) == len(cards) == 21
    for number, title, body in entries:
        name = "lead_" + "_".join(re.findall(r"[a-z0-9]+", title.lower())[:3])
        text = cards[name]
        metadata = read_skill(text)
        assert metadata["status"] == "UNVERIFIED_LEAD"
        assert metadata["kind"] == "database" and metadata["name"] == name
        assert body.strip() in text
        assert "Leads are not facts; verify before use." in text
        assert f"entry {number}; checked 2026-10-16" in text
        assert text == (package_directory("skills") / name / "SKILL.md").read_text()
    generator.build_lead_skills(source, tmp_path)
    assert cards == {p.parent.name: p.read_text() for p in tmp_path.glob("*/SKILL.md")}
    assert source.read_bytes() == before


def test_lead_generator_rejects_duplicate_names_before_writing(tmp_path):
    source = tmp_path / "leads.md"
    source.write_text("### 01. Duplicate lead\n- **Checked:** 2026-10-16.\n"
                      "### 02. Duplicate lead\n- **Checked:** 2026-10-16.\n")
    output = tmp_path / "cards"
    with pytest.raises(ValueError, match="Duplicate database lead skill names"):
        generator.build_lead_skills(source, output)
    assert not output.exists()


def test_task_defaults_and_multi_gene_screen():
    tasks = retrieve_skills(kind="task")["matches"]
    assert "multi_gene_screen" in {m["name"] for m in tasks}
    for task in tasks:
        text = retrieve_skills(name=task["name"])["text"]
        assert len(text.split()) <= 650
        if task["name"] == "analysis_integrity":  # cross-cutting self-coded checks (D-280), not a recipe card
            assert "integrity_checks" in text and "sources_examined" in text
            continue
        defaults = text.split("## Default choices when unspecified\n", 1)[1].split("## Steps", 1)[0]
        for rule in ("UA-0002", "patient_and_follow_up", "patient_table_only", "494/500",
                     "334/494", "PanCan PFS", "Never present OS as recurrence", "Never pool releases",
                     "{-1,-2}", "{-2}", "{+2}", "{+1,+2}", "non_silent", "Silent",
                     "Benjamini–Hochberg FDR", "number of tests", "prespecify the gene list",
                     "hypotheses", "pca_check_independence", "NOT_INDEPENDENT", "UA-0003",
                     'recorded race', 'definition_scope="unqualified"', 'definition_scope="as_specified"',
                     "co-primary", "first paragraph", "amplification/gain"):
            assert rule in defaults, (task["name"], rule)


def test_t17_alteration_defaults_and_pre_refusal_checklist():
    for name in ("gene_alteration_vs_outcome", "co_occurrence", "alteration_frequency", "data_not_available"):
        text = retrieve_skills(name=name)["text"]
        assert len(text.split()) <= 650
        if name == "data_not_available":
            assert text.index("**Pre-refusal checklist**") < text.index("## When to use")
            for phrase in ("Is the data public?", "Is part of the definition available?",
                           "Refuse only when the needed values exist solely in controlled files",
                           'pca_lookup(source="supplementary_files"', "Never circumvent access controls",
                           "State exactly what is missing."):
                assert phrase in text
        else:
            for phrase in ("mutation (non-silent) OR CNA {−2,+2}", "mutation-only and mutation (non-silent) OR CNA {−2,+2} as co-primary",
                           "zero carriers, report it and widen"):
                assert phrase in text


def test_database_cards_report_current_admission(monkeypatch):
    from pca_research_agent import skill_library

    static = retrieve_skills(name="cohort_cohort004")["text"]
    monkeypatch.setattr(skill_library, "_admitted_index", lambda: {"gse70768": [{
        "dataset_id": "geo:GSE70768", "assessment_id": "UA-0007", "methods": ["survival_cox"]}],
        "tcga-prad": [{"dataset_id": "gdc_biotab:TCGA-PRAD", "assessment_id": "UA-0002",
                       "methods": ["cohort_selection", "survival_cox"]},
                      {"dataset_id": "gdc_biotab:TCGA-PRAD", "assessment_id": "UA-0003",
                       "methods": ["genomic_association"]}]})
    live = retrieve_skills(name="cohort_cohort004")["text"]
    assert skill_library.STATIC_NOT_EXECUTABLE in static and skill_library.STATIC_NOT_EXECUTABLE in live
    assert "Related accessions admitted in the current catalog: geo:GSE70768 (UA-0007: survival_cox)" in live
    assert "different release or resource" in live
    tcga = retrieve_skills(name="cohort_cohort001")["text"]  # both TCGA-PRAD assessments survive
    assert "UA-0002: cohort_selection, survival_cox" in tcga and "UA-0003: genomic_association" in tcga
    task = retrieve_skills(name="single_cell")["text"]
    assert task == (package_directory("skills") / "single_cell/SKILL.md").read_text()  # task cards unchanged
