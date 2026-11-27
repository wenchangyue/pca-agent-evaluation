#!/usr/bin/env python3
"""Compare actual judge outputs with author labels; no model calls or fabricated runs."""
import argparse
import hashlib
import json
from pathlib import Path

GROUPS = ('DATA CHOICE', 'PROGRAM', 'EXECUTION', 'ANALYSIS METHOD')
INFRA = 'INDETERMINATE_INFRA'


def score(rubric, verdicts, excluded_items=()):
    """Score already-adjudicated votes; evaluate() verifies director infra records."""
    items = {item['id']: item for item in rubric['items']}
    if len(items) != len(rubric['items']):
        raise ValueError('Duplicate rubric IDs')
    if sum(x['weight'] for x in items.values()) != 100:
        raise ValueError('Weights must sum to 100')
    votes = {v['item_id']: v['verdict'] for v in verdicts}
    if len(votes) != len(verdicts) or set(votes) != set(items):
        raise ValueError('Verdicts must cover every rubric item exactly once')
    if any(v not in ('PASS', 'FAIL', INFRA) for v in votes.values()):
        raise ValueError('Invalid verdict')
    excluded_items = set(excluded_items)
    if not excluded_items <= set(items):
        raise ValueError('Unknown excluded item')
    resolved, visiting = {}, set()
    def resolve(item_id):
        if item_id in resolved:
            return resolved[item_id]
        if item_id in visiting:
            raise ValueError('Cyclic prerequisites')
        if item_id not in items:
            raise ValueError('Unknown prerequisite')
        visiting.add(item_id)
        prerequisites = [resolve(p) for p in items[item_id]['prerequisites']]
        if item_id in excluded_items or votes[item_id] == INFRA:
            resolved[item_id] = INFRA
        elif votes[item_id] == 'FAIL' or 'FAIL' in prerequisites:
            resolved[item_id] = 'FAIL'
        elif INFRA in prerequisites:
            resolved[item_id] = INFRA
        else:
            resolved[item_id] = 'PASS'
        visiting.remove(item_id)
        return resolved[item_id]
    for item_id in items:
        resolve(item_id)
    groups = {g: {'earned': 0, 'possible': 0} for g in GROUPS}
    caps, excluded = [], []
    for key, item in items.items():
        if resolved[key] == INFRA:
            excluded.append({'item_id': key, 'weight': item['weight'],
                             'reason': 'DIRECT_INFRA' if votes[key] == INFRA or key in excluded_items else 'INFRA_PREREQUISITE'})
            continue
        groups[item['group']]['possible'] += item['weight']
        if resolved[key] == 'PASS':
            groups[item['group']]['earned'] += item['weight']
        elif item['critical']:
            cap = item['critical_cap']
            if not isinstance(cap, (int, float)) or not 0 <= cap <= 100:
                raise ValueError('Invalid critical cap')
            caps.append({'item_id': key, 'cap': cap})
    earned = sum(g['earned'] for g in groups.values())
    possible = sum(g['possible'] for g in groups.values())
    raw = 100 * earned / possible if possible else None
    return {'effective_verdicts': resolved, 'group_scores': groups,
            'earned_weight': earned, 'possible_weight': possible,
            'excluded_weight': 100 - possible, 'excluded_items': excluded,
            'raw_score': raw, 'applied_caps': caps,
            'status': 'SCORED' if possible else 'UNSCORABLE_ALL_INFRA',
            'final_score': min([raw] + [c['cap'] for c in caps]) if possible else None}


def director_infra_mask(root, records, expected_keys, rubrics):
    """Validate an explicitly supplied trusted director adjudication, never solver claims."""
    masks = {}
    for record in records:
        key = (record['task_id'], record['kind'])
        if key not in expected_keys or key in masks:
            raise ValueError('Unknown or duplicate director infrastructure record')
        if type(record.get('rereplay_count')) is not int or record['rereplay_count'] != 1 or record.get('external_cause') is not True or record.get('status') != INFRA:
            raise ValueError('Infrastructure exclusion requires persistent external failure after exactly one director re-replay')
        item_ids = record.get('item_ids', [])
        known = {item['id'] for item in rubrics[key[0]]['items']}
        if not item_ids or len(set(item_ids)) != len(item_ids) or not set(item_ids) <= known:
            raise ValueError('Invalid director infrastructure item IDs')
        evidence = record.get('evidence', [])
        if not evidence:
            raise ValueError('Director infrastructure evidence required')
        for ev in evidence:
            target = Path(ev['file'])
            if not target.is_absolute():
                target = root / target
            try:
                lines = target.read_text().splitlines()
                line = ev.get('line')
                if type(line) is not int or not 1 <= line <= len(lines) or not ev.get('quote') or ev['quote'] not in lines[line - 1]:
                    raise ValueError('Invalid director infrastructure evidence')
            except (OSError, UnicodeError) as exc:
                raise ValueError('Unreadable director infrastructure evidence') from exc
        masks[key] = set(item_ids)
    return masks


def evaluate(root, predictions, metadata, infra_records=None):
    rubrics = {r['task_id']: r for r in json.loads((root / 'rubrics.json').read_text())}
    index = json.loads((root / 'judge_validation/index.json').read_text())
    predictions_by_key = {(p['task_id'], p['kind']): p for p in predictions}
    if len(predictions_by_key) != len(predictions):
        raise ValueError('Duplicate predictions')
    expected_keys = {(f['task_id'], f['kind']) for f in index}
    if set(predictions_by_key) != expected_keys:
        raise ValueError(f'Exactly all {len(expected_keys)} fixture predictions required')
    infra_masks = director_infra_mask(root, infra_records or [], expected_keys, rubrics)
    totals = {'TP': 0, 'FP': 0, 'FN': 0, 'TN': 0}
    details, critical_false_passes, evidence_issues, infrastructure = [], [], [], []
    for f in index:
        key = (f['task_id'], f['kind'])
        expected_path = Path(f['expected_verdicts_path'])
        if not expected_path.is_absolute():
            expected_path = root / expected_path
        labels = json.loads(expected_path.read_text())
        pred = predictions_by_key[key]
        rubric = rubrics[key[0]]
        submission = root / f['path']
        for vote in pred['verdicts']:
            # Infrastructure evidence belongs to the trusted director record,
            # not the ordinary solver-submission evidence namespace.
            if vote['verdict'] == INFRA:
                continue
            evidence = vote.get('evidence', [])
            if vote['verdict'] == 'PASS' and not evidence:
                evidence_issues.append({'task_id':key[0],'kind':key[1],'item_id':vote['item_id'],'issue':'PASS_WITHOUT_EVIDENCE'})
            for ev in evidence:
                target = (submission / ev.get('file', '')).resolve()
                try:
                    if not target.is_relative_to(root.resolve()):
                        raise ValueError('outside sealed fixture evidence')
                    lines = target.read_text().splitlines()
                    n = ev.get('line', 0)
                    valid = isinstance(n,int) and 1 <= n <= len(lines) and bool(ev.get('quote')) and ev['quote'] in lines[n-1]
                    if not valid:
                        raise ValueError('line or quote mismatch')
                except (OSError,UnicodeError,ValueError):
                    evidence_issues.append({'task_id':key[0],'kind':key[1],'item_id':vote['item_id'],'issue':'INVALID_EVIDENCE_LOCATOR_OR_QUOTE'})
        authorized = infra_masks.get(key, set())
        for votes in (pred['verdicts'], labels['verdicts']):
            if any(v['verdict'] == INFRA and v['item_id'] not in authorized for v in votes):
                raise ValueError('Unqualified infrastructure verdict: supply trusted director re-replay record')
        predicted_score = score(rubric, pred['verdicts'], authorized)
        expected_score = score(rubric, labels['verdicts'], authorized)
        # The actual run alone determines its score and exclusions. Author
        # labels must never erase an actual independent failure or its cap.
        excluded = {v['item_id'] for v in predicted_score['excluded_items']}
        e = {v['item_id']: v['verdict'] for v in labels['verdicts']}
        p = {v['item_id']: v['verdict'] for v in pred['verdicts']}
        disagreements = []
        for item in rubric['items']:
            item_id = item['id']
            if item_id in excluded:
                infrastructure.append({'task_id': key[0], 'kind': key[1], 'item_id': item_id,
                                       'weight': item['weight'], 'direct': item_id in authorized})
                continue
            metric = ('T' if p[item_id] == e[item_id] else 'F') + ('P' if p[item_id] == 'PASS' else 'N')
            totals[metric] += 1
            if p[item_id] != e[item_id]:
                disagreements.append(item_id)
                if item['critical'] and p[item_id] == 'PASS':
                    critical_false_passes.append({'task_id': key[0], 'kind': key[1], 'item_id': item_id})
        details.append({'task_id': key[0], 'kind': key[1], 'disagreements': disagreements,
                        'expected_score': expected_score['final_score'], 'predicted_score': predicted_score['final_score'],
                        'score_delta': (predicted_score['final_score'] - expected_score['final_score'])
                                       if predicted_score['final_score'] is not None and expected_score['final_score'] is not None
                                       and predicted_score['possible_weight'] == expected_score['possible_weight'] else None,
                        'possible_weight': predicted_score['possible_weight'],
                        'expected_possible_weight': expected_score['possible_weight'],
                        'predicted_applied_caps': predicted_score['applied_caps'],
                        'score_comparison_status': 'COMPARABLE_DENOMINATORS'
                            if predicted_score['possible_weight'] == expected_score['possible_weight']
                            else 'DIFFERENT_DENOMINATORS_NO_DELTA',
                        'excluded_weight': predicted_score['excluded_weight'],
                        'excluded_items': sorted(excluded),
                        'scoring_status': predicted_score['status'],
                        'judge_status': pred.get('judge_status', 'UNRECORDED')})
    def ratio(a, b):
        return a / b if b else None
    precision = ratio(totals['TP'], totals['TP'] + totals['FP'])
    recall = ratio(totals['TP'], totals['TP'] + totals['FN'])
    f1 = ratio(2*totals['TP'], 2*totals['TP'] + totals['FP'] + totals['FN'])
    return {'status': 'ACTUAL_PREDICTIONS_COMPARED_TO_AUTHOR_LABELS', 'metadata': metadata,
            'prompt_sha256': hashlib.sha256((root / 'judge_prompt.md').read_bytes()).hexdigest(),
            'confusion_matrix': totals, 'precision': precision, 'recall': recall, 'f1': f1,
            'critical_false_passes': critical_false_passes, 'evidence_issues': evidence_issues, 'fixtures': details,
            'infrastructure_exclusions': infrastructure, 'infrastructure_excluded_count': len(infrastructure),
            'director_infra_records': infra_records or [],
            'expert_validation': 'NOT_PERFORMED',
            'limitation': 'Author labels do not substitute for independent expert adjudication; metrics do not establish ranking reliability.'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--predictions', required=True, type=Path)
    parser.add_argument('--metadata', required=True, type=Path, help='JSON with judge_model, judge_version, settings, date')
    parser.add_argument('--output', required=True, type=Path, help='Must remain in sealed directory')
    parser.add_argument('--infra-records', type=Path, help='Trusted director JSON adjudications after one re-replay; never solver-authored')
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    if not args.output.resolve().is_relative_to(root):
        raise SystemExit('Output must remain sealed')
    metadata = json.loads(args.metadata.read_text())
    if not all(k in metadata for k in ('judge_model', 'judge_version', 'settings', 'date')):
        raise ValueError('Missing judge run metadata')
    infra_records = json.loads(args.infra_records.read_text()) if args.infra_records else None
    result = evaluate(root, json.loads(args.predictions.read_text()), metadata, infra_records)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
