"""Replays that failed because a file the host delivered was not copied into the sandbox (the harness copies program/config suffixes only)."""
import json,re,collections
from pathlib import Path
E=Path.home()/"pca_agent_eval"; rows=[]
W=(("pcab10",("sonnet","luna")),("pcab11",("sonnet","luna")),("pcab12_frontier",("opus56","astra63")))
for root,hs in W:
  if not (E/root/"fin1_sonnet").exists() and root=="pcab10": print("check pcab10", [p.name for p in (E/root).iterdir()][:12]); 
  for i in(1,2,3):
    for h in hs:
      for td in sorted((E/root/f"fin{i}_{h}").glob("P*-T*")):
        for a in "AB":
          d=td/a; rj=d/"replay.json"
          if not rj.exists(): continue
          r=json.loads(rj.read_text())
          if r.get("exit") in (0,None) : continue
          log=(d/"replay/replay.log").read_text(errors="replace")[-6000:] if (d/"replay/replay.log").exists() else ""
          cand=[p for p in d.rglob("*") if p.is_file() and "replay" not in p.relative_to(d).parts and ".venv" not in p.parts]
          hit=[str(p.relative_to(d)) for p in cand if p.name in log and re.search(r"No such file|FileNotFound|cannot open|does not exist|missing|not found|Missing",log) and not (d/"replay"/p.relative_to(d)).exists()]
          rows.append(dict(root=root,run=f"fin{i}_{h}",task=td.name,arm=a,exit=r["exit"],hit=hit[:6],tail=log[-260:]))
json.dump(rows,open(E/"masked_v2/replay_missing.json","w"),indent=1)
c=collections.Counter((r["root"],r["run"].split("_")[1],r["arm"],bool(r["hit"])) for r in rows); print(*sorted(c.items()),sep="\n")
for r in rows:
    if r["hit"]: print("\n",r["root"],r["run"],r["task"],r["arm"],r["exit"],r["hit"],"|",r["tail"][-230:].replace("\n"," / "))
