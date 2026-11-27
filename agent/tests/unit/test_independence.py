"""Offline release relations, exact units and portable deterministic generation."""
import importlib.util
import sys
from pathlib import Path

import pytest

from pca_research_agent.independence import CAVEAT, check_independence

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
spec = importlib.util.spec_from_file_location('build_independence_snapshot',
                                            ROOT / 'scripts/build_independence_snapshot.py')
generator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(generator)
sys.path.pop(0)


def test_independence_exact_sample_records():
    result = check_independence(['prad_p1000', 'prad_tcga'])
    assert result['verdict'] == 'NOT_INDEPENDENT'
    edge = result['pairs'][0]
    assert edge['shared_sample_records_n'] == '457'
    assert edge['shared_patients_n'] == 'NA_NOT_ESTABLISHED'
    assert edge['decision'] == 'REJECT_FOR_THIS_USE'
    assert edge['required_action'] and edge['evidence_source_url'] and edge['checked_at']


@pytest.mark.parametrize('pair', [
    ['cbioportal:prad_tcga', 'cbioportal:prad_tcga_pan_can_atlas_2018'],
    ['gdc_biotab:TCGA-PRAD', 'prad_tcga'],
    ['COHORT019', 'prad_tcga_pan_can_atlas_2018'],
    ['prad_tcga', 'cbioportal:prad_tcga'],
])
def test_independence_aliases(pair):
    assert check_independence(pair)['verdict'] == 'NOT_INDEPENDENT'


def test_independence_unknown_and_no_edge():
    result = check_independence(['unknown-id', 'prad_tcga'])
    assert result['datasets'][0]['status'] == 'UNKNOWN_TO_RELEASE'
    assert result['pairs'][0]['verdict'] == 'UNKNOWN_TO_RELEASE'
    assert result['verdict'] == 'UNKNOWN_TO_RELEASE'  # never "no recorded overlap" when unchecked
    assert result['caveat'] == CAVEAT
    result = check_independence(['GSE210358', 'prad_tcga'])
    assert result['verdict'] == 'NO_RECORDED_OVERLAP'
    assert result['pairs'][0]['caveat'] == CAVEAT


def test_independence_snapshot_idempotence(tmp_path):
    if not generator.DEFAULT_RELEASE.is_dir():
        pytest.skip('Independent source release absent')
    output = tmp_path / 'snapshot.json'
    generator.build_snapshot(generator.DEFAULT_RELEASE, output)
    before = output.read_bytes()
    assert before == generator.DEFAULT_OUTPUT.read_bytes()
    generator.build_snapshot(generator.DEFAULT_RELEASE, output)
    assert output.read_bytes() == before
    assert output.with_suffix('.sha256').read_bytes() == (
        generator.DEFAULT_OUTPUT.with_suffix('.sha256').read_bytes())


def test_independence_sha_mismatch_stops(tmp_path):
    release = tmp_path / 'release'
    release.mkdir()
    (release / 'release_manifest.json').write_text('{}')
    output = tmp_path / 'snapshot.json'
    with pytest.raises(ValueError, match='sha256 mismatch'):
        generator.build_snapshot(release, output)
    assert not output.exists()


def test_independence_namespace_prefix_resolves():
    # v9 Q02: "geo:GSE70768" was unknown and the overall verdict read NO_RECORDED_OVERLAP.
    result = check_independence(['geo:GSE70768', 'GEO:GSE70770'])
    assert [d['status'] for d in result['datasets']] == ['KNOWN_TO_RELEASE', 'KNOWN_TO_RELEASE']
    assert result['verdict'] == 'NOT_INDEPENDENT'
