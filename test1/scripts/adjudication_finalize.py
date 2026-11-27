"""Assemble round-one evidence and reseal without invoking a model judge."""
from pathlib import Path
from collections import Counter
import datetime
import hashlib
import json
import os
import stat
import importlib.util
import sys

ROOT = Path(__file__).resolve().parent
S = ROOT / 'sealed'
W = S / 'adjudication_work'


def load(path):
    return json.loads(path.read_text())


def write(path, value):
    if path.exists():
        path.chmod(0o600)
    path.write_text(json.dumps(value, indent=2) + '\n')


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    now = datetime.datetime.now(datetime.timezone.utc).isoformat()
    protected = load(W / 'protected_hashes.json')
    assert all(sha(S / name) == digest for name, digest in protected.items())
    old_manifest = dict((name, digest) for digest, name in
                        (line.split('  ', 1) for line in (W / 'prior_MANIFEST.sha256').read_text().splitlines()))
    assert sha(S / 'rubrics.json') == old_manifest['rubrics.json']
    original_eval = load(W / 'round1_judge_eval.json')
    expected_disputes = {(f['task_id'], f['kind'], d if isinstance(d, str) else d['item_id'])
                         for f in original_eval['fixtures'] for d in f['disagreements']}
    item_report = load(W / 'item_review.json')
    replay_reports = [load(W / n) for n in ('replay_t3_t4.json', 'replay_t11_t12.json')]
    items = list(item_report['items'])
    changed = {(f['task_id'], f['kind']): dict(f) for f in item_report['changed_fixtures']}
    for report in replay_reports:
        for fixture in report['fixtures']:
            key = fixture['task_id'], fixture['kind']
            assert key not in changed
            changed[key] = dict(fixture)
            for decision in fixture['item_decisions']:
                items.append(dict(decision, task_id=key[0], kind=key[1]))
    actual = [(i['task_id'], i['kind'], i['item_id']) for i in items]
    assert len(actual) == len(set(actual)) == 31
    assert set(actual) == expected_disputes
    counts = {}
    for t in range(1, 15):
        task = f'P10-T{t}'
        counts[task] = dict.fromkeys(('a', 'b', 'c', 'infra'), 0)
    for item in items:
        category = item.get('category', item.get('classification'))
        assert category in counts[item['task_id']]
        counts[item['task_id']][category] += 1
    assert len(changed) == 20
    original_index = load(W / 'prior_judge_validation_index.json')
    paths = {(f['task_id'], f['kind']): f['path'] for f in original_index}
    for key, fixture in changed.items():
        submission = S / paths[key]
        assert not (submission / 'replay.json').exists()
        assert not (submission / 'replay').exists()
        assert not (S / 'judge_runs' / f'verdict_{key[0]}_{key[1]}.json').exists()
        fixture['submission_path'] = paths[key]
    unchanged = set(paths) - set(changed)
    assert len(unchanged) == 36
    assert all((S / 'judge_runs' / f'verdict_{t}_{k}.json').is_file() for t, k in unchanged)
    for name, digest in old_manifest.items():
        if Path(name).name == 'results.json' or 'reference' in name.lower():
            assert sha(S / name) == digest
        if any(name.startswith(paths[key] + '/') for key in unchanged):
            assert sha(S / name) == digest
    rubrics = load(S / 'rubrics.json')
    assert len(rubrics) == 14
    assert all(sum(i['weight'] for i in r['items']) == 100 for r in rubrics)
    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location('s27_preserved_scorer', S / 'evaluate_judge.py')
    evaluator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluator)
    by_task = {r['task_id']: r for r in rubrics}
    saved_score_checks = 0
    for fixture in original_index:
        label = load(S / fixture['expected_verdicts_path'])
        scored = evaluator.score(by_task[fixture['task_id']], label['verdicts'])
        if 'expected_score' in label:
            expected = label['expected_score']
            expected = expected['final_score'] if isinstance(expected, dict) else expected
            assert abs(scored['final_score'] - expected) < 1e-9
            saved_score_checks += 1
    report = {
        'round': 1, 'authorization': '../adjudicate.md', 'recorded_at': now,
        'status': 'ADJUDICATED_REPAIRED_DIRECTOR_SANDBOX_REPLAY_AND_REJUDGE_PENDING',
        'count_unit': 'One classification per original disagreeing fixture-item; replay incidents counted separately.',
        'original_metrics': {k: original_eval[k] for k in ('confusion_matrix', 'precision', 'recall', 'f1')},
        'original_disagreeing_items': len(items), 'per_task_counts': counts,
        'items': items,
        'changed_fixtures': [changed[k] for k in sorted(changed, key=lambda k: (int(k[0].split('T')[1]), k[1]))],
        'original_failed_replays': 9, 'original_replay_fixture_defects': 9,
        'original_replay_external_infrastructure_incidents': 0,
        'unchanged_fixture_count': len(unchanged),
        'validation_summary': {
            'changed_executable_fixtures': 9,
            'clean_code_only_preflights_matching_saved_results': 3,
            'remaining_changed_executable_preflights_source_blocked': 6,
            'pip_independent_bootstrap_import_checks_passed': 6,
            'unchanged_code_fixtures_with_prior_clean_director_replays': 11,
            'fresh_real_harness_attempts_blocked_by_host_sandbox': 20,
            'fresh_real_harness_successes_claimed': 0,
            'judge_revalidation_performed': False,
            'native_scorer_label_sets_checked': len(original_index),
            'saved_expected_score_fields_verified': saved_score_checks,
        },
        'rubrics_changed': False, 'protected_sha256': protected,
        'validation_blocker': {
            'type': 'CURRENT_EXECUTION_ENVIRONMENT_REJECTS_NESTED_MACOS_SANDBOX',
            'log_line': 'sandbox-exec: sandbox_apply: Operation not permitted',
            'replay_exit': 71, 'is_original_external_infrastructure': False,
            'limitation': 'Fresh real-harness success is not established. Clean preflights and unchanged-code prior director passes are separately recorded; none substitutes for fresh director replay.',
        },
        'scoped_reports': ['adjudication_work/item_review.json', 'adjudication_work/replay_t3_t4.json', 'adjudication_work/replay_t11_t12.json'],
        'next_action': 'Director reruns validate_judge.py; only changed fixtures lack active replay/verdict records. No paid model calls were made by adjudication.',
        'seal': {'manifest': 'MANIFEST.sha256', 'manifest_digest_location': '../STATE.md', 'mode': '0400; verified after write; digest is outside payload to avoid self-reference'},
    }
    write(S / 'adjudication_round1.json', report)
    for index_path in [S / 'judge_validation/index.json', *sorted((S / 'parts').glob('*/index.json'))]:
        index = load(index_path)
        assert isinstance(index, list)
        for fixture in index:
            key = fixture['task_id'], fixture['kind']
            if key in changed:
                fixture['round1_adjudication'] = {
                    'record': 'adjudication_round1.json', 'changed': True,
                    'director_replay_pending': True, 'judge_verdict_pending': True,
                    'prior_direct_test': 'historical evidence; inspect scoped report for applicability to current code',
                    'current_code_sha256': {p.name: sha(p) for p in (S / paths[key]).iterdir() if p.is_file() and p.suffix in ('.py', '.sh')},
                }
                fixture['direct_test']['historical_before_round1_repair'] = True
        write(index_path, index)
    write(S / 'judge_runs/CACHE_STATUS.json', {
        'round1_aggregate_files_are_historical': True,
        'invalidated_fixture_ids': [f'{t}/{k}' for t, k in sorted(changed)],
        'unchanged_fixture_verdicts_retained': 36,
        'current_metrics_available': False,
        'next_action': 'validate_judge.py will rebuild the missing replay/verdict records and aggregate metrics.',
    })
    status = load(S / 'build_status.json')
    status.update(stage=report['status'], complete=False, sealed=True,
                  director_sandbox_replays='Round1 47/56 succeeded, 9 fixture defects repaired; fresh changed-fixture sandbox replays blocked by current host and pending director.',
                  judge_calls='Round1 director results archived; no adjudication judge calls; 20 changed fixture verdicts invalidated, 36 retained.',
                  next_action=report['next_action'], updated_at=now, sealed_at=now,
                  adjudication_record='adjudication_round1.json',
                  original_author_preflights_are_historical=True,
                  seal_evidence='Manifest regenerated, hashes independently reread, all regular frozen payload files mode 0400; director replay and rejudge pending.')
    write(S / 'build_status.json', status)
    audit = load(S / 'package_audit.json')
    audit.update(stage=report['status'], round1_adjudication='adjudication_round1.json',
                 director_sandbox_replay=status['director_sandbox_replays'],
                 model_judge_validation='Round1 measured; changed-fixture replay/rejudge pending. Original metrics are historical.',
                 full_fixture_preflight_validation='Original 56/56 author preflights are historical; current changed-fixture evidence is in adjudication_round1.json scoped reports.')
    write(S / 'package_audit.json', audit)
    changed_names = []
    missing_names = []
    for name, digest in old_manifest.items():
        p = S / name
        if not p.is_file():
            missing_names.append(name)
        elif sha(p) != digest:
            changed_names.append(name)
    assert not missing_names
    write(W / 'final_integrity_audit.json', {
        'previous_manifest_had_zero_mismatches_before_repair': load(W / 'prior_manifest_check.json')['mismatches'] == [],
        'changed_original_payload_files': changed_names, 'missing_original_payload_files': missing_names,
        'protected_files_unchanged': all(sha(S / n) == h for n, h in protected.items()),
        'rubrics_unchanged': sha(S / 'rubrics.json') == old_manifest['rubrics.json'],
        'disputed_items_accounted_for': len(actual), 'changed_fixture_count': len(changed),
        'unchanged_fixture_count': len(unchanged), 'fresh_director_validation_pending': True,
    })
    # The launcher continues appending through its open handle after chmod.
    # Freeze its complete records and exclude only the explicitly named live stream.
    live = S / 'codex_adj1_events.jsonl'
    if live.exists():
        data = live.read_bytes()
        complete = data[:data.rfind(b'\n') + 1]
        snapshot = S / 'codex_adj1_events_snapshot.jsonl'
        if snapshot.exists():
            snapshot.chmod(0o600)
        snapshot.write_bytes(complete)
        scope = load(S / 'MANIFEST_SCOPE.json')
        scope['scope'] = 'All sealed regular files except MANIFEST.sha256 and the explicitly enumerated launcher-managed live event streams. Immutable snapshots are sealed.'
        scope['excluded_live_stream'] = ['codex_build_events.jsonl', 'codex_build2_events.jsonl', 'codex_adj1_events.jsonl']
        scope['adjudication_event_snapshot'] = snapshot.name
        scope['adjudication_snapshot_format'] = 'Opaque launcher stream; exact bytes through the last newline, not assumed to contain only JSON records.'
        write(S / 'MANIFEST_SCOPE.json', scope)
    excluded = {'MANIFEST.sha256', *load(S / 'MANIFEST_SCOPE.json')['excluded_live_stream']}
    audit_path = W / 'final_integrity_audit.json'
    integrity = load(audit_path)
    integrity['changed_original_payload_files'] = [name for name, digest in old_manifest.items() if sha(S / name) != digest]
    integrity['excluded_launcher_live_streams'] = sorted(excluded - {'MANIFEST.sha256'})
    integrity['native_scorer_label_sets_checked'] = len(original_index)
    integrity['saved_expected_score_fields_verified'] = saved_score_checks
    write(audit_path, integrity)
    files = []
    for directory, dirs, names in os.walk(S):
        for name in dirs:
            assert not (Path(directory) / name).is_symlink()
        for name in names:
            p = Path(directory) / name
            assert not p.is_symlink()
            if p.is_file() and p.relative_to(S).as_posix() not in excluded:
                files.append(p)
    files.sort()
    manifest = S / 'MANIFEST.sha256'
    manifest.chmod(0o600)
    with manifest.open('w') as f:
        for p in files:
            f.write(sha(p) + '  ' + p.relative_to(S).as_posix() + '\n')
            p.chmod(0o400)
    manifest.chmod(0o400)
    # A separate read validates the bytes on disk, not just the writer's objects.
    with manifest.open() as f:
        n = 0
        for line in f:
            digest, name = line.rstrip('\n').split('  ', 1)
            p = S / name
            assert sha(p) == digest
            assert stat.S_IMODE(p.stat().st_mode) == 0o400
            n += 1
    assert n == len(files)
    assert stat.S_IMODE(manifest.stat().st_mode) == 0o400
    digest = sha(manifest)
    state = ROOT / 'STATE.md'
    state.write_text('''# S-27 held-out benchmark adjudication

## Goal and scope
- Seven peer-reviewed papers, fourteen reproduction/extension tasks, 56 fixtures; no paper/task replacements.
- Round1 director authorization: adjudicate.md. Fix fixture/rubric defects, preserve judge prompt/evaluator, selectively invalidate, reseal.

## Supported facts and method
- Round1: TP 406, FP 5, FN 26, TN 219; precision 0.988, recall 0.940, F1 0.963; zero critical false passes. These metrics describe the original payload only.
- All 31 original disputed items adjudicated: a=0, b=31, c=0, infra=0. Nine original replay failures were fixture defects; no original external-infrastructure exclusion applied.
- Twenty fixtures changed: nine replay-client/bootstrap repairs, nine label-only repairs, two report-limitation repairs. Rubrics, judge_prompt.md and evaluate_judge.py preserved.
- Original evidence and prior manifest retained under sealed/adjudication_work. Thirty-six unchanged fixture verdicts/replays retained; active records removed only for the twenty changed fixtures.
- Existing author preflight/index records are historical. Current source, bootstrap and validation evidence is in the scoped reports; prior clean director replay does not establish fresh validation.
- Current host denies nested macOS sandbox execution: sandbox-exec: sandbox_apply: Operation not permitted (exit 71). This is a validation blocker, not an original external-infrastructure event.
- Three repaired source-client clean preflights pass and match saved results. Six repaired dependency bootstraps import successfully, but their full clean pipelines remain blocked by current public-source reCAPTCHA responses. Eleven changed fixtures preserve executable hashes and prior clean director replay evidence.
- Payload resealed: all manifest hashes reread and every regular frozen payload file mode 0400. No paid model calls, public-file changes, paper replacements or reference-answer changes.

## Current task and next step
- Adjudication and repair recorded; fresh real-harness success and updated judge-bank validity remain unestablished.
- BLOCKED: current environment cannot launch the nested sandbox. Director reruns validate_judge.py in the original real harness environment; changed fixtures alone regenerate replay/verdicts.
- Inspect sealed/adjudication_round1.json and scoped reports for current clean preflight outcomes/source-access limitations before interpreting any new judge results.

## Authoritative paths
- adjudicate.md; brief.md; brief2.md; PROJECT_LOG.md.
- sealed/adjudication_round1.json; sealed/adjudication_work/final_integrity_audit.json.
- sealed/adjudication_work/item_review.json; sealed/adjudication_work/replay_t3_t4.json; sealed/adjudication_work/replay_t11_t12.json.
- sealed/adjudication_work/round1_judge_eval.json; sealed/judge_runs/CACHE_STATUS.json; sealed/judge_validation/index.json.
- sealed/infra_scoring_protocol.md; sealed/MANIFEST_SCOPE.json; sealed/MANIFEST.sha256.
- MANIFESTSHA256: ''' + digest + '\n')
    with (ROOT / 'PROJECT_LOG.md').open('a') as f:
        f.write('\n## Round1 adjudication\n- Authorization: adjudicate.md. See sealed/adjudication_round1.json for all 31 classifications, 20 changed fixtures, archived evidence and source checks.\n- No rubric/prompt/evaluator/reference changes. Nine original replay failures were fixture defects. Current host blocks fresh nested-sandbox validation (exit 71); director replay/rejudge pending.\n- Manifest: ' + digest + '. All frozen hashes and modes verified.\n')
    for task, c in counts.items():
        kinds = ','.join(k for t, k in changed if t == task) or '-'
        print(task, ' '.join(f'{k}={v}' for k, v in c.items()), 'changed=' + kinds)
    print('MANIFEST.sha256', digest)


if __name__ == '__main__':
    main()
