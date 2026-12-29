"""Post hoc: rescore test 2 under one uniform access rule. No model calls. Reads the release layout (../../test2);
pass another release root as the first argument to run it from elsewhere."""
import json, copy, sys
from collections import Counter
from pathlib import Path
T = (Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2])/'test2'
sys.path.insert(0, str(T/'judge'))
from evaluate_judge import score
rub = {t['task_id']: t for t in json.load(open(T/'judge/rubrics.json'))}
CALLS = ['real', 'real_r3', 'real_retest']
def majority(run, task, arm):
    suf = '' if arm == 'A' else '_B'
    vs = [json.load(open(T/'verdicts'/c/f'{run}_{task}{suf}.json'))['verdicts'] for c in CALLS]
    out = []
    for item in rub[task]['items']:
        votes = [next(v['verdict'] for v in call if v['item_id'] == item['id']) for call in vs]
        v, n = Counter(votes).most_common(1)[0]
        out.append({'item_id': item['id'], 'verdict': v if n >= 2 else 'INDETERMINATE_INFRA'})
    return out
def variant(task, mode):
    r = copy.deepcopy(rub[task])
    for i in r['items']:
        if i['id'] == 'D2':
            if mode == 'cap_all': i['critical'], i['critical_cap'] = True, 20
            if mode == 'cap_none': i['critical'], i['critical_cap'] = False, None
    return r
rows = []
for arm in 'AB':
    official = {(r, t): s for r, t, s, _ in json.load(open(T/f'scores/majority_scores_{arm}.json'))}
    for (run, task), off in official.items():
        mv = majority(run, task, arm)
        rec = {'run': run, 'task': task, 'arm': arm, 'official': off}
        for mode in ['asis', 'cap_all', 'cap_none']:
            rec[mode] = score(variant(task, mode), mv)['final_score']
        rows.append(rec)
mism = [r for r in rows if r['asis'] is None or abs(r['asis'] - r['official']) > 1e-9]
print('runs', len(rows), 'mismatch vs official', len(mism)); [print(m) for m in mism[:10]]
json.dump(rows, open(Path(__file__).with_name('uniform_access_rows.json'), 'w'), indent=1)
