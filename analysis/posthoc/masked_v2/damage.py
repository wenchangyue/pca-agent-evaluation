"""For each run: build the official bundle; apply the original rule and v2; compare whether each program file still parses."""
import ast, importlib.util, json, re, subprocess, sys, tempfile, shutil, collections
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
R=Path("DEVELOPMENT_REPOSITORY"); sys.path.insert(0,str(R/"scripts/eval"))
spec=importlib.util.spec_from_file_location("pb",R/"scripts/eval/process_bench.py"); pb=importlib.util.module_from_spec(spec); spec.loader.exec_module(pb)
import redact, redact_v2
E=Path.home()/"pca_agent_eval"
HERE=re.compile(r"(?:python3?|\S*/python3?)\b[^\n]*<<-?\s*['\"]?(\w+)['\"]?[^\n]*\n(.*?)\n\s*\1\b",re.S); RH=re.compile(r"(?:Rscript|R)\b[^\n]*<<-?\s*['\"]?(\w+)['\"]?[^\n]*\n(.*?)\n\s*\1\b",re.S)
def rok(txt):
    with tempfile.NamedTemporaryFile("w",suffix=".R",delete=False) as f: f.write(txt)
    try: return subprocess.run(["Rscript","--vanilla","-e",f'invisible(parse("{f.name}",keep.source=FALSE))'],capture_output=True).returncode==0
    finally: Path(f.name).unlink()
def pyok(t):
    try: ast.parse(t); return True
    except Exception: return False
def ok(suffix,t):
    s=suffix.lower()
    if s==".py": return pyok(t)
    if s==".r": return rok(t)
    if s==".sh":
        return subprocess.run(["bash","-n"],input=t,text=True,capture_output=True).returncode==0 and all(pyok(m.group(2)) for m in HERE.finditer(t)) and all(rok(m.group(2)) for m in RH.finditer(t))
    if s==".ipynb":
        try: json.loads(t); return True
        except Exception: return False
    return True
def defs(t):  # assigned names, to find definitions the rule deleted
    return set(re.findall(r"^\s*([A-Za-z_.][\w.]*)\s*(?:=|<-)(?!=)",t,re.M))
def one(job):
    root,run,t,arm=job; d=E/root/run/t/arm
    with tempfile.TemporaryDirectory(prefix="dmg-") as tmp:
        b=Path(tmp)/"s"; pb.bundle(d,b); out=[]
        for f in b.rglob("*"):
            if f.is_file() and f.suffix in redact_v2.CODE:
                o=f.read_text(errors="replace"); v1=redact.redact_text(o); v2=redact_v2.redact_code(o)
                if v1==o and v2==o: continue
                out.append(dict(file=str(f.relative_to(b)),v1_changed=v1!=o,v2_changed=v2!=o,lines_lost=o.count("\n")-v1.count("\n"),
                    parse0=ok(f.suffix,o),parse1=ok(f.suffix,v1),parse2=ok(f.suffix,v2),defs_lost=sorted(defs(o)-defs(v1)),
                    residual=sorted({m.group(0).lower() for m in redact.BROAD.finditer(v2)})))
        return dict(root=root,run=run,task=t,arm=arm,files=out)
jobs=[(root,f"fin{i}_{h}",f"P11-T{t}",a) for root,hs in (("pcab11",("sonnet","luna")),("pcab12_frontier",("opus56","astra63"))) for i in(1,2,3) for h in hs for t in range(1,15) for a in "AB" if (E/root/f"fin{i}_{h}/P11-T{t}/{a}/run.json").exists()]
with ThreadPoolExecutor(6) as p: rows=list(p.map(one,jobs))
json.dump(rows,open("damage.json","w"),indent=1)
c=collections.defaultdict(collections.Counter)
for r in rows:
    k=(r["run"].split("_")[1],r["arm"]); c[k]["runs"]+=1
    F=r["files"]; c[k]["code changed by v1"]+=any(f["v1_changed"] for f in F); c[k]["v1 breaks parse"]+=any(f["parse0"] and not f["parse1"] for f in F)
    c[k]["v1 loses a definition"]+=any(f["defs_lost"] for f in F); c[k]["v1 either"]+=any((f["parse0"] and not f["parse1"]) or f["defs_lost"] for f in F)
    c[k]["v2 breaks parse"]+=any(f["parse0"] and not f["parse2"] for f in F); c[k]["v2 changed"]+=any(f["v2_changed"] for f in F)
for k,v in sorted(c.items()): print(k,dict(v))

