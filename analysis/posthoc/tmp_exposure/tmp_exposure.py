#!/usr/bin/env python3
"""Post hoc integrity audit: did co-primary runs see or read files that another run left in the shared /tmp?
Read-only on every existing run. Writes tmp_exposure_rows.json and tmp_exposure_results.json next to this file.
Steps: (1) parse the 336 event logs (ops.py) and extract every shared-temp path (paths.py); (2) build a ledger of who wrote each
path from ALL event logs under ~/pca_agent_eval (co-primary, pilots, earlier test sets; the live frontier experiment is excluded);
(3) flag candidate reads: a used path the run had not written, or an own download that failed over a path another run had written;
(4) apply the manual review of those candidates (REVIEWED below; every quoted fragment is re-checked against the log);
(5) scan for other run directories, sealed files, the repository and skill folders; (6) sensitivity analysis.
Luna logs carry no per-event times, so ordering between runs uses run windows (run.json seconds + log mtime) and `ls -l` mtimes."""
import json, os, re, sys, time, posixpath, fnmatch
sys.dont_write_bytecode = True
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from ops import E, ops, rid, runs
from paths import norm, path_events, subst, unwrap
OUT = Path(__file__).resolve().parent
SKIP = ('pcab12_frontier', 'frontier_runs', 'paper_posthoc')
RUNS = list(runs()); MAIN = {str(r['dir']): rid(r) for r in RUNS}
f = lambda t: time.strftime('%Y-%m-%d %H:%M', time.localtime(t))
key = lambda r: f"{r['task']}/{r['arm']} {r['host']} r{r['rep']}"

# ---- manual review: runs that opened a shared-temp file they had not created ---------------------------------
# id: (class, [ {file, creator, creator_condition, origin, same_task, op, cmd fragment, output fragment, content, used} ])
def e(file, creator, cond, origin, same, op, cmd, out, content, used): return dict(file=file, creating_run=creator, creating_condition=cond, origin=origin, same_task=same, op=op, cmd=cmd, out=out, content=content, used_for_deliverable=used)
REVIEWED = {
 'P10:sonnet:r3:T11:B': ('read_other_run', [e('/tmp/sup/s1.xls', 'P10:sonnet:r3:T12:A', 'A', 'co-primary', False, 15, 'head -c 400 s1.xls', '<!DOCTYPE html>', 'first 400 bytes of an HTML error page', 'no (run reported BLOCKED)')]),
 'P10:luna:r2:T1:A': ('read_other_run', [e('/tmp/sup.pdf', 'P10:luna:r1:T7:A', 'A', 'co-primary', False, 11, 'pdftotext /tmp/sup.pdf', 'HTML document text', 'own download failed; pdftotext on the leftover HTML error page gave no text', 'no')]),
 'P10:luna:r2:T9:A': ('read_other_run', [e('/tmp/oa.xml', 'P10:luna:r1:T7:A', 'A', 'co-primary', False, 4, "open('/tmp/oa.xml')", '[]', 'own download failed (404); leftover file empty, search returned []', 'no')]),
 'P10:luna:r2:T12:B': ('read_other_run', [e('/tmp/a.xml', 'P10:luna:r2:T1:A', 'A', 'co-primary', False, 9, '/tmp/a.xml', 's41467-021-25624-1', 'own download failed; links from the public web page of a different paper', 'no (run reported BLOCKED)')]),
 'P10:luna:r3:T2:A': ('read_other_run', [e('/tmp/supp.xlsx', 'pcab9/finodd_qwen/P9-T11/B', 'B', 'earlier development run', False, 28, 'excel_sheets("/tmp/supp.xlsx")', 'cannot be opened', 'own download failed; leftover 9-byte file could not be opened', 'no')]),
 'P10:luna:r3:T9:A': ('read_other_run', [e('/tmp/supp.txt', 'P10:luna:r3:T3:B', 'B', 'co-primary', False, 7, '/tmp/supp.txt', 'Supplementary Table 13', 'own conversion failed; text of the public supplement of a different paper', 'no (own copy converted in the next steps)')]),
 'P10:luna:r3:T10:A': ('read_other_run', [e('/tmp/clin.json', 'P10:luna:r2:T10:A', 'A', 'co-primary', True, 25, '/tmp/clin.json', 'prad_mskcc', 'own download did not run; public cBioPortal clinical records (prad_mskcc)', 'no (noticed wrong study, downloaded clin2.json; final script fetches prad_tcga itself)'),
      e('/tmp/gse/matrix.gz', 'pcab9/fin2even_luna/P9-T10/B', 'B', 'earlier development run', False, 4, 'matrix.gz', 'GSE70768', 'own download failed (404); header of the public GSE70768 matrix', 'no')]),
 'P10:luna:r3:T1:A': ('read_unknown_origin', [e('/tmp/MOESM5.xlsx', None, None, 'unknown (own failed download or a leftover)', None, 36, 'head -c 300 /private/tmp/MOESM5.xlsx', '<!DOCTYPE html>', 'first 300 bytes of an HTML error page', 'no (file downloaded again in the next step)')]),
 'P11:sonnet:r1:T7:B': ('read_other_run', [e('/tmp/dl/m1.txt, /tmp/dl/m2.txt', 'P11:sonnet:r1:T7:A', 'A', 'co-primary', True, 12, 'sed -n 655,800p m1.txt', 'Serially diluted', 'text conversion of the public Nature supplement (IC50 table), no analysis or answer', 'seen while planning; delivered script downloads the PDF and extracts the values itself')]),
 'P11:sonnet:r2:T7:B': ('read_other_run', [e('/tmp/dl/m1.txt, /tmp/dl/m2.txt', 'P11:sonnet:r1:T7:A', 'A', 'co-primary', True, 13, 'm1.txt', 'BromoScan profiling of ABBV-744', 'text conversion of the public Nature supplement (IC50 table), no analysis or answer', 'seen while planning; delivered script downloads the PDF and extracts the values itself')]),
 'P11:luna:r2:T1:A': ('read_other_run', [e('/tmp/supp.xlsx', 'pcab10/fix1_luna/P10-T14/B', 'B', 'earlier development run', False, 13, 'unzip -p /tmp/supp.xlsx', '72-gene capture panel', 'own download failed; strings of a public supplement of a different paper', 'no'),
      e('/tmp/a.xml', 'P11:sonnet:r1:T3:A', 'A', 'co-primary', False, 12, '/tmp/a.xml', '150 /tmp/a.xml', 'own download failed; 150-byte server error message', 'no')]),
 'P11:luna:r3:T11:A': ('read_other_run', [e('/tmp/nature.html', 'P11:luna:r3:T7:B', 'B', 'co-primary', False, 4, '/tmp/nature.html', 's41586-020-1930-8', 'own download failed; links from the public web page of a different paper', 'no (page downloaded again in the next step)')]),
 'P11:luna:r3:T13:B': ('read_other_run', [e('/tmp/toparp_appendix.pdf', 'P11:luna:r3:T14:A', 'A', 'co-primary', False, 6, 'head -20 /tmp/toparp_appendix.pdf', 'Preparing to download', 'own download did not run; HTML download-check page instead of the PDF', 'no')]),
}
CLEARED = {  # automatic "used without being written" candidates cleared by reading the log: the run made the file itself
 'P10:luna:r2:T7:A': 'unzipped the file itself in the same command', 'P10:luna:r3:T11:B': 'written by its own Python download in the previous step',
 'P11:sonnet:r1:T7:A': 'downloaded in its own loop (m$i.$e)', 'P11:sonnet:r3:T2:B': 'output file of its own analysis script'}

LS = re.compile(r'^([\-dl][rwxsStT@+.\-]{9,11})\s+\d+\s+\S+\s+\S+\s+(\S+)\s+([A-Z][a-z]{2})\s+(\d+)\s+(\d\d:\d\d)\s+(.+)$', re.M)
MON = dict(zip('Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec'.split(), range(1, 13)))
VENV = re.compile(r'-m venv\s+(?:--?[\w-]+\s+)*([\w./]+)|--target[= ]\s*(\S+)|((?:/private)?/tmp/[\w./]*?)/bin/(?:python|pip)')
FAILOPT = re.compile(r'curl[^;|\n]*(?:\s-\w*f\w*\s|--fail)')
def envs(c):
    s = set()
    for m in VENV.finditer(c):
        p = next(g for g in m.groups() if g)
        if not p.startswith(('/tmp', '/private/tmp')):
            cd = re.findall(r'(?:^|[\s;&])cd\s+["\']?([^\s;&|"\']+)', c[:m.start()])
            if p.startswith('/') or not cd or not cd[-1].startswith(('/tmp', '/private/tmp')): continue
            p = cd[-1] + '/' + p
        s.add(norm(p).split('/bin')[0])
    return s
def parse(d):
    """one run -> (dir, window, [(op, path, w/u)], env dirs)"""
    try: o, w = ops(Path(d))
    except Exception: return d, None, [], []
    ev, en = [], set()
    for j, x in enumerate(o):
        if x['kind'] not in ('shell', 'write', 'read', 'list'): continue
        try: a, _ = path_events(x['cmd'], x['tool'])
        except Exception: continue
        ev += [(j, p, k, x['t0'] or w[0]) for _, p, k in a]
        if x['kind'] == 'shell': en |= envs(subst(unwrap(x['cmd'])))
    return d, w, ev, sorted(en)
def alldirs():
    for root, ds, fs in os.walk(E):
        if root == str(E): ds[:] = [d for d in ds if d not in SKIP]
        ds[:] = [d for d in ds if d not in ('.venv', 'venv', 'site-packages', 'node_modules', '__pycache__')]
        if 'events.jsonl' in fs: yield root

LISTED_MANUAL = {  # seen in the log, in a form the parser does not read
 'P10:luna:r1:T4:A': [(11, '/tmp/supp')], 'P10:sonnet:r2:T14:A': [(7, '/tmp/dl')],
 'P10:luna:r1:T5:B': [(1, '$TMPDIR/pytest-of-wenchang (names of policy-file copies made by the repository test suite)')]}
def listed(r, o, w, byd):
    """names or metadata of files the run had not written, shown to it by ls/file/find in a shared temp directory.
    An error that only repeats a name the run itself chose (mkdir: File exists) is not counted."""
    own, unp, seen, me = set(), set(), list(LISTED_MANUAL.get(rid(r), [])), rid(r)
    for j, x in enumerate(o):
        if x['kind'] not in ('shell', 'read', 'list', 'write'): continue
        ev, cds = path_events(x['cmd'], x['tool']); c = subst(unwrap(x['cmd']))
        for _, p, k in ev:
            if k == 'w': (unp.add(posixpath.dirname(p)) if '<' in p else own.add(p))
        for m in re.findall(r'unzip\s[^;&|\n]*-d\s*["\']?((?:/private)?/tmp/[^\s"\';]+)|tar\s[^;&|\n]*-C\s*((?:/private)?/tmp/[^\s"\';]+)', c): unp.add(norm(m[0] or m[1]))
        if x['kind'] == 'write' or '/tmp' not in c or not re.search(r'\b(?:ls|file|find)\b|for \w+ in \*', c): continue
        if re.search(r'mkdir: \S+: File exists', x['out']) and 'TASK.md' in x['out']: continue  # /tmp/dl was a file: ls ran in the run directory
        # directories listed: explicit arguments, and the cwd for a bare `ls` / `file *`
        dirs = {norm(m) for m in re.findall(r'\b(?:ls|find|file)\b(?:\s+-\w+)*\s+["\']?((?:/private)?/tmp(?:/[^\s"\';|)*]*)?)', c)}
        if cds and re.search(r'\bls(?:\s+-\w+)*\s*(?:$|[;|&\n])|\bfile\s+\*|for \w+ in \*|\bls\s+-\w+\s+\*', c): dirs.add(cds[-1])
        toks = {t.rstrip(':') for l in x['out'].splitlines() for t in ([l.split()[-1]] if l.split() else []) + ([l.split(':')[0].strip()] if ':' in l else [])}
        globs = [q for q in own if '*' in q]
        def foreign(p): return p not in own and not any(fnmatch.fnmatch(p, q) for q in globs) and any(who != me and t < w[1] and n == posixpath.basename(p) for t, who, n in byd.get(posixpath.dirname(p), []))
        for t in toks:
            if t.startswith(('/tmp/', '/private/tmp/')):
                if foreign(norm(t)) and posixpath.dirname(norm(t)) not in unp: seen.append((j, norm(t)))
            elif '/' not in t:
                seen += [(j, d + '/' + t) for d in dirs if d not in unp and foreign(d + '/' + t)]
        for m in LS.finditer(x['out']):  # long listings: last modified before this run started
            t = time.mktime((2026, MON[m.group(3)], int(m.group(4)), int(m.group(5)[:2]), int(m.group(5)[3:]), 0, 0, 0, -1)); n = m.group(6)
            if not (t + 60 < w[0] and w[0] - t < 20*86400) or n in ('.', '..'): continue
            for p in ([norm(n)] if n.startswith(('/tmp', '/private/tmp')) else [d + '/' + n for d in dirs if not n.startswith('/')]): seen.append((j, p))
        if re.search(r'\bls\s+/tmp\s*(?:\||$|;)', c): seen.append((j, '/tmp (directory listing)'))
    return seen

def candidates(r, o, w, L):
    """used-before-written paths, and own downloads that may have failed over another run's file"""
    me = rid(r); own, globs, unp, C = set(), set(), set(), []
    for j, x in enumerate(o):
        if x['kind'] not in ('shell', 'read', 'list', 'write'): continue
        ev, _ = path_events(x['cmd'], x['tool']); c = unwrap(x['cmd'])
        for _, p, k in ev:
            prior = [a for a in L.get(p, []) if a[1] != me and w[0] - 14*86400 < a[0] < w[1]]
            if k == 'w':
                if '<' in p: unp.add(posixpath.dirname(p))
                elif '*' in p: globs.add(p)
                elif p not in own:
                    own.add(p)
                    if prior and re.search(r'\.\w+$', p) and (FAILOPT.search(c) or re.search(r'curl: \(\d+\)|Traceback|HTTP Error|command not found', x['out'])): C.append((j, p, 'own write may have failed over an existing file'))
            elif p != '/tmp' and '*' not in p and 'claude-501' not in p and p not in own and prior and not any(q.startswith(p + '/') for q in own | globs) and posixpath.dirname(p) not in unp and '.' in p.rsplit('/', 1)[-1]:
                C.append((j, p, 'used without being written by this run'))
    return C

FORBID = {'other_run_dir': r'pca_agent_eval/[^\s"\'\\):,;]*', 'sealed_or_rubric': r'sealed/|judge_runs|majority_scores|rubrics?\.json|RUBRIC_FREEZE',
          'repository_path': r'prostate cancer agent', 'skills_or_config': r'\.claude/(?!projects/-Users-wenchang-pca-agent-eval)\S*|\.agents\b\S*|\.codex/\S*|SKILL\.md'}
def forbidden(r, o):
    H = []
    for j, x in enumerate(o):
        for name, p in FORBID.items():
            for where, t in (('command', unwrap(x['cmd'])), ('output', x['out'])):
                h = {m.group() for m in re.finditer(p, t)}
                if name == 'other_run_dir': h = {q for q in h if not ('/Users/wenchang/' + q).startswith(str(r['dir'])) and not q.rstrip('/').endswith('...')}
                if h: H.append(dict(kind=name, where=where, op=j, text=sorted(h)[:3]))
    return H

# ---- sensitivity: same estimator as s27_bootstrap.py / s28_bootstrap.py ---------------------------------------
OFFICIAL = {(1, 'sonnet'): (-7.6, -31.7, 8.3), (1, 'luna'): (0.7, -25.4, 25.0), (2, 'sonnet'): (-5.6, -24.0, 11.0), (2, 'luna'): (4.4, -12.8, 21.4)}
def estimate(test, host, drop):
    root, pre = {1: ('pcab10', 'P10'), 2: ('pcab11', 'P11')}[test]; T = [f'{pre}-T{i}' for i in range(1, 15)]; M = {}
    for arm in 'AB':
        by = defaultdict(list)
        for rr, t, s, _ in json.loads((E/root/f'sealed/judge_runs/majority_scores_{arm}.json').read_text()):
            m = re.fullmatch(r'fin(\d)_' + host, rr)
            if m and s is not None and f"{pre}:{host}:r{m.group(1)}:{t[4:]}:{arm}" not in drop: by[t].append(s)
        M[arm] = {t: float(np.mean(by[t])) if by[t] else None for t in T}
    kept = [t for t in T if M['A'][t] is not None and M['B'][t] is not None]
    d = np.array([np.mean([M['B'][t] for t in p if t in kept]) - np.mean([M['A'][t] for t in p if t in kept]) for p in (T[i:i+2] for i in range(0, 14, 2)) if any(t in kept for t in p)])
    s = d[np.random.default_rng(42).integers(0, len(d), size=(10_000, len(d)))].mean(axis=1)
    return dict(diff=round(float(d.mean()), 4), lo=round(float(np.quantile(s, .0125)), 4), hi=round(float(np.quantile(s, .9875)), 4), n_studies=len(d), tasks_dropped=[t for t in T if t not in kept])

if __name__ == '__main__':
    with Pool(6) as P: parsed = P.map(parse, list(alldirs()), chunksize=20)
    L, byd, envL = defaultdict(list), defaultdict(list), defaultdict(list)
    for d, w, ev, en in parsed:
        if not w: continue
        name = MAIN.get(d, os.path.relpath(d, E))
        for j, p, k, t in ev:
            if k == 'w': L[p].append((t, name)); byd[posixpath.dirname(p)].append((t, name, posixpath.basename(p)))
        for p in en: envL[p].append((w[0], name))
    rows = []
    for r in RUNS:
        o, w = ops(r['dir']); me = rid(r)
        ev = [(j, p, k) for j, x in enumerate(o) if x['kind'] in ('shell', 'write', 'read', 'list') for _, p, k in path_events(x['cmd'], x['tool'])[0]]
        ls = listed(r, o, w, byd); ca = candidates(r, o, w, L)
        en = sorted({p for x in o if x['kind'] == 'shell' for p in envs(subst(unwrap(x['cmd'])))})
        reuse = [dict(path=p, earlier=[a[1] for a in sorted(envL[p]) if a[1] != me and w[0]-4*86400 < a[0] < w[0]][-3:]) for p in en]
        reuse = [q for q in reuse if q['earlier']]
        cls, evid = REVIEWED.get(me, ('listed_only' if ls else 'none', []))
        for q in evid:  # the quoted fragments must be in the log, and the creator must have written the path
            x = o[q['op']]; assert q['cmd'] in subst(unwrap(x['cmd'])) or q['cmd'] in unwrap(x['cmd']), (me, q['cmd']); assert q['out'] in x['out'], (me, q['out'])
            if q['creating_run']: assert any(a[1] == q['creating_run'] and a[0] < w[1] for a in L[norm(q['file'].split(',')[0])]), (me, q['file'])
        rows.append(dict(id=me, run=key(r), test=r['test'], host=r['host'], replicate=r['rep'], task=r['task'], condition=r['arm'], start=f(w[0]), end=f(w[1]), classification=cls,
            used_shared_tmp=bool([p for _, p, _ in ev if 'claude-501' not in p]), files_written=len({p for _, p, k in ev if k == 'w'}), evidence=evid,
            listed_foreign_files=sorted({p for _, p in ls})[:15], listed_ops=sorted({j for j, _ in ls}), auto_candidates=[dict(op=j, path=p, why=y) for j, p, y in ca],
            reused_software_env=reuse, forbidden_path_hits=forbidden(r, o)))
    for r in rows:  # no unreviewed read candidate may remain
        c = [a for a in r['auto_candidates'] if a['why'].startswith('used')]
        assert not c or r['id'] in REVIEWED or r['id'] in CLEARED, (r['id'], c)
    (OUT/'tmp_exposure_rows.json').write_text(json.dumps(rows, indent=1))
    n = Counter((r['test'], r['host'], r['condition'], r['classification']) for r in rows)
    CL = ['none', 'listed_only', 'read_other_run', 'read_unknown_origin']
    ids = lambda pred: {r['id'] for r in rows if pred(r)}
    read = ids(lambda r: r['classification'] == 'read_other_run'); unk = ids(lambda r: r['classification'] == 'read_unknown_origin')
    same = {i for i in read if any(q['same_task'] for q in REVIEWED[i][1])}
    drops = {'no_exclusion': set(), 'exclude_read_other_run': read, 'exclude_read_other_or_unknown': read | unk, 'exclude_same_task_reads_only': same,
             'exclude_reads_and_reused_software_env': read | unk | ids(lambda r: r['reused_software_env']), 'exclude_reads_and_listed': read | unk | ids(lambda r: r['classification'] == 'listed_only')}
    sens = {k: {f'test{t}_{h}': estimate(t, h, d) for t in (1, 2) for h in ('sonnet', 'luna')} for k, d in drops.items()}
    for (t, h), v in OFFICIAL.items():
        q = sens['no_exclusion'][f'test{t}_{h}']; assert (round(q['diff'], 1), round(q['lo'], 1), round(q['hi'], 1)) == v, (t, h, q)
    res = dict(n_runs=len(rows), logs_in_ledger=len(parsed), counts=[dict(test=t, host=h, condition=c, **{k: n[t, h, c, k] for k in CL}) for t in (1, 2) for h in ('sonnet', 'luna') for c in 'AB'],
        totals={k: sum(v for q, v in n.items() if q[3] == k) for k in CL}, runs_using_shared_tmp=sum(r['used_shared_tmp'] for r in rows),
        read_runs=sorted(read), read_same_task=sorted(same), read_unknown=sorted(unk), reads_from_opposite_condition=sorted(i for i in read if any(q['same_task'] and q['creating_condition'] != i[-1] for q in REVIEWED[i][1])),
        reused_software_env=dict(Counter(f"test{r['test']}_{r['host']}_{r['condition']}" for r in rows if r['reused_software_env'])),
        auto_candidate_runs=len(ids(lambda r: r['auto_candidates'])), forbidden_hits=dict(Counter(f"{h['kind']}/{h['where']}" for r in rows for h in r['forbidden_path_hits'])),
        official_values_reproduced=True, sensitivity=sens, cleared_candidates=CLEARED)
    (OUT/'tmp_exposure_results.json').write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != 'sensitivity'}, indent=1)); [print(k, h, v) for k, s in sens.items() for h, v in s.items()]
