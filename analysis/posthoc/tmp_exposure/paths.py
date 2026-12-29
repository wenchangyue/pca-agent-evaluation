"""Shared-temp path events: for each operation, which /tmp paths it writes and which it uses otherwise."""
import re, posixpath
SH = re.compile(r'^/bin/(?:zsh|bash) -l?c (.*)$', re.S)
TMP = r'(?:/private)?/tmp(?![\w.\-])|(?:/private)?/var/tmp(?![\w.\-])'
PATH = re.compile(r'(?<![\w.\-/~}])(?:' + TMP + r')(?:/(?:\{[^{}\s]*\}|\$\{\w+\}|[^\s"\'`;,|<>()\[\]\\&=])*)?')
CREATE_CTX = re.compile(r'(?:>>?\s*|&>\s*|-o\s*|-O\s*|--output[= ]\s*|--output-dir[= ]\s*|-P\s*|-D\s*|-d\s+|-C\s+|\btee\s+(?:-a\s+)?|\bmkdir\s+(?:-p\s+)?(?:[^\s;&|]+\s+)*|\btouch\s+|\bclone\s+[^;&|\n]*\s|destfile\s*=\s*|exdir\s*=\s*)["\']?$')
def unwrap(c):
    m = SH.match(c)
    if not m: return c
    s = m.group(1).strip()
    if s[:1] == '"' and s[-1:] == '"': s = re.sub(r'\\(["$`\\])', r'\1', s[1:-1])
    elif s[:1] == "'" and s[-1:] == "'": s = s[1:-1].replace("'\\''", "'")
    return s.replace('\'"\'"\'', "'")
def subst(c):
    """resolve NAME=/tmp/... shell and python/R string variables"""
    for _ in range(3):
        for n, v in re.findall(r'(?:^|[\s;(&])(?:export\s+)?(\w+)=["\']?((?:' + TMP + r')[^\s"\';)]*)', c):
            c = re.sub(r'\$\{' + n + r'\}|\$' + n + r'\b', lambda m: v, c)
            c = re.sub(r"\{" + n + r"\}", lambda m: v, c)
    for n, v in re.findall(r'\b(\w+)\s*(?:=|<-)\s*(?:Path\()?["\']((?:' + TMP + r')[^"\']*)["\']', c):
        c = re.sub(r'\b' + n + r'\s*(?:\+|/)\s*(f?)["\']/?', lambda m: '"' + v.rstrip('/') + '/', c)
        c = re.sub(r'(?:os\.path\.join|file\.path)\(\s*' + n + r'\s*,\s*f?["\']', lambda m: '("' + v.rstrip('/') + '/', c)
        c = re.sub(r'(?<=[(,\s])' + n + r'(?=\s*[,)])', lambda m: '"' + v + '"', c)
    return c
def norm(p):
    p = re.sub(r'^/private', '', p); p = re.sub(r'\$\{[^}]*\}|\{[^}]*\}|\$\w+|%s|%d', '*', p)
    p = p.rstrip('.:*') if p.endswith((':', '.')) else p
    return posixpath.normpath(p)
def loopvals(c):
    """literal lists of shell `for v in a b c; do` loops"""
    L = {}
    for v, lst in re.findall(r'\bfor\s+(\w+)\s+in\s+([^;\n]*?)\s*(?:;|\n)\s*do\b', c):
        vals = [t.strip('"\'') for t in lst.split()]
        if vals and not any(re.search(r'[$*`(]', t) for t in vals): L.setdefault(v, []).extend(vals)
    return L
def expand(p, L):
    out = [p]
    for v, vals in L.items():
        if re.search(r'\$\{' + v + r'\}|\$' + v + r'(?!\w)', p):
            out = [re.sub(r'\$\{' + v + r'\}|\$' + v + r'(?!\w)', lambda m: x, q) for q in out for x in vals]
    return out
def iswrite(c, a, b):
    pre, post = c[max(0, a-220):a], c[b:b+120]
    line = pre.rsplit('\n', 1)[-1]
    if CREATE_CTX.search(pre): return True
    if re.search(r'open\(\s*f?["\']$', pre) and re.match(r'["\']\s*,\s*(?:mode=)?["\'][wax]', post): return True
    if re.search(r'(?:urlretrieve|download\.file|download_file|curl_download|copyfile|copy2?|move|rename|replace)\((?:[^()]|\([^()]*\))*,\s*(?:destfile\s*=\s*)?f?["\']$', pre): return True
    if re.search(r'(?:to_csv|to_json|to_parquet|to_excel|to_pickle|savefig|extractall|np\.save\w*|makedirs|mkdir|dir\.create|pdf|png|sink|mkdtemp)\(\s*(?:path=)?f?["\']$', pre): return True
    if re.search(r'(?:write\w*(?:\.\w+)?|fwrite|saveRDS|ggsave|save|unzip|untar|dump)\([^\n]*,\s*(?:file\s*=\s*|con\s*=\s*|path\s*=\s*)?f?["\']$', pre): return True
    if re.match(r'["\']\)?\)?\.(?:write_\w+|mkdir|open\(["\'][wax])', post): return True
    if re.search(r'(?:^|[;&|\s])(?:cp|mv|ln|ditto|rsync|pdftotext|install|split)\s+[^;&|\n]*\s["\']?$', line) and re.match(r'["\']?\s*(?:$|[;&|\n)>2])', post): return True
    return False
def path_events(cmd, tool):
    """-> [(pos, path, 'w'|'u')], cds into tmp"""
    if tool == 'Write': 
        import json; p = json.loads(cmd).get('file_path', ''); return ([(0, norm(p), 'w')] if PATH.match(p) else []), []
    if tool in ('Read', 'Edit', 'Glob', 'Grep'):
        return [(m.start(), norm(m.group()), 'u') for m in PATH.finditer(cmd)], []
    if tool == 'file_change':
        import json; return [(0, norm(x['path']), 'w' if x.get('kind') in ('add', {'type': 'add'}) else 'u') for x in json.loads(cmd) or [] if PATH.match(x['path'])], []
    c = subst(unwrap(cmd)); ev = []; cds = []; L = loopvals(c)
    for m in PATH.finditer(c):
        for q in expand(m.group(), L): ev.append((m.start(), norm(q), 'w' if iswrite(c, m.start(), m.end()) else 'u'))
    # relative names after `cd /tmp/...`
    for m in re.finditer(r'(?:^|[\s;&(])cd\s+["\']?((?:' + TMP + r')[^\s"\';&|)]*)', c):
        d = norm(m.group(1)); cds.append(d); tail = c[m.end():]
        nx = re.search(r'(?:^|[\s;&(])cd\s+', tail); tail = tail[:nx.start()] if nx else tail
        for w in re.finditer(r'(?<![\w./:\-*$}=])(?!https?:)((?:[\w*]|\$\{?\w)[\w.\-*${}]*(?:/[\w.\-*${}]+)*\.(?:txt|json|csv|tsv|gz|zip|pdf|xml|xlsx?|html?|py|R|r|sh|rds|RData|md|tab|bed|soft|tar|tgz|log|docx?|png|bib|out|dat|maf|seg|tbl|js))\b(?!\()', tail):
            off = m.end()+w.start(); k = 'w' if iswrite(c, off, off+len(w.group(1))) else 'u'
            for q in expand(w.group(1), L): ev.append((off, norm(d+'/'+q), k))
        # `curl -O URL` saves the URL's basename in the cwd
        for w in re.finditer(r'curl\s[^;|\n]*?-\w*O\b[^;|\n]*', tail):
            for u in re.findall(r'(?:https?|ftp)://[^\s"\'>]+|\$\w+/[^\s"\'>]+', w.group()):
                for q in expand(u, L): ev.append((m.end()+w.start(), norm(d+'/'+q.rsplit('/', 1)[-1]), 'w'))
        # archives unpacked in the cwd: names unknown, recorded as a directory wildcard
        if re.search(r'\bunzip\s(?![^;&|\n]*(?:-l|-p|-Z|-d)\b)|\btar\s+-?\w*x', tail): ev.append((m.end(), d+'/<unpacked>', 'w'))
    return sorted(ev), cds
