"""Normalise one run's events.jsonl into an ordered list of executed operations."""
import json, os, re
from pathlib import Path
from datetime import datetime
E = Path.home()/'pca_agent_eval'
TESTS = {1: ('pcab10', 'P10'), 2: ('pcab11', 'P11')}
def runs():
    for t, (root, pre) in TESTS.items():
        for host in ('sonnet', 'luna'):
            for rep in (1, 2, 3):
                for k in range(1, 15):
                    for arm in 'AB':
                        yield dict(test=t, host=host, rep=rep, task=f'{pre}-T{k}', arm=arm, dir=E/root/f'fin{rep}_{host}'/f'{pre}-T{k}'/arm)
def rid(r): return f"{r['task'][:3]}:{r['host']}:r{r['rep']}:{r['task'][4:]}:{r['arm']}"
def ts(s): return datetime.fromisoformat(s.replace('Z', '+00:00')).timestamp()
def txt(c):
    if isinstance(c, str): return c
    if isinstance(c, list): return '\n'.join(x.get('text', '') if isinstance(x, dict) else str(x) for x in c)
    return json.dumps(c) if c is not None else ''
def ops(d):
    """-> list of dict(i, kind, tool, cmd, out, t0, t1); kind in shell/write/read/mcp/web"""
    p = d/'events.jsonl'; res = []; pend = {}
    st = os.stat(p); sec = json.load(open(d/'run.json'))['seconds'] if (d/'run.json').exists() else None
    win = (st.st_mtime-(sec or 0), st.st_mtime)
    for i, l in enumerate(open(p, errors='replace')):
        try: o = json.loads(l)
        except ValueError: continue
        t = o.get('type')
        if t == 'assistant':
            for c in o['message']['content']:
                if c.get('type') == 'tool_use':
                    x = dict(i=i, tool=c['name'], inp=c['input'], out='', t0=ts(o['timestamp']) if 'timestamp' in o else None, t1=None)
                    n = c['name']; I = c['input']
                    x['kind'] = {'Bash': 'shell', 'Write': 'write', 'Edit': 'write', 'Read': 'read', 'Glob': 'list', 'Grep': 'read'}.get(n, 'mcp' if n.startswith('mcp') else 'web' if n.startswith('Web') else 'other')
                    x['cmd'] = I.get('command', '') if n == 'Bash' else json.dumps(I)
                    pend[c['id']] = x; res.append(x)
        elif t == 'user' and isinstance(o['message']['content'], list):
            for c in o['message']['content']:
                if c.get('type') == 'tool_result' and c['tool_use_id'] in pend:
                    x = pend[c['tool_use_id']]; x['out'] = txt(c.get('content')); x['t1'] = ts(o['timestamp']) if 'timestamp' in o else None; x['err'] = c.get('is_error')
        elif t in ('item.completed', 'item.started'):
            it = o['item']; k = it['type']
            if k not in ('command_execution', 'mcp_tool_call', 'web_search', 'file_change'): continue
            if it['id'] in pend: x = pend[it['id']]
            else: x = pend[it['id']] = dict(i=i, t0=None, t1=None, out=''); res.append(x)
            x['kind'] = {'command_execution': 'shell', 'mcp_tool_call': 'mcp', 'web_search': 'web', 'file_change': 'write'}[k]
            x['tool'] = k; x['inp'] = it
            if k == 'command_execution':
                x['cmd'] = it.get('command', ''); x['out'] = it.get('aggregated_output') or ''; x['err'] = it.get('exit_code')
            elif k == 'file_change': x['cmd'] = json.dumps(it.get('changes'))
            elif k == 'mcp_tool_call': x['cmd'] = json.dumps(it.get('arguments')); x['out'] = json.dumps(it.get('result'))
            else: x['cmd'] = json.dumps({a: b for a, b in it.items() if a not in ('id', 'type')})
    return res, win
