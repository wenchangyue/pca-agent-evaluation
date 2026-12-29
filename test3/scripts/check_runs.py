"""Classify all 168 planned runs: finished, timeout, infrastructure failure, zero agent calls, possible exposure (D-292)."""
import json,re,collections
from pathlib import Path
RR=Path.home()/"pca_agent_eval/frontier_runs"; H={"opus56":"claude","astra63":"codex"}
WEB=re.compile(r"pca-agent-evaluation|prostate-cancer-research-agent(?!/lib|/bin)|Evaluating a Prostate Cancer Research Agent",re.I)
LOC=re.compile(r"pca_agent_eval/(?:pcab\w+|baselines|release|benchmarks|paper_posthoc|scores)|/sealed/|rubrics?\.json|judge_prompt|/prostate cancer agent/|frontier_runs/(fin\d_\w+?)/(P11-T\d+)/([AB])")
rows=[];
for r in (1,2,3):
  for h,k in H.items():
    for t in range(1,15):
      for a in "AB":
        d=RR/f"fin{r}_{h}/P11-T{t}/{a}"; rj=d/"run.json"; j=json.loads(rj.read_text()) if rj.exists() else {}
        row=dict(run=f"fin{r}_{h}",task=f"P11-T{t}",arm=a,exit=j.get("exit"),seconds=j.get("seconds"),timeout=j.get("timed_out"),calls=j.get("mcp_tool_calls"),cli=j.get("cli_version"),search=j.get("web_search_events"),infra=[],hits=[],subagents=0)
        if j.get("seconds") is None: row["infra"].append("not finished")
        elif j["exit"]!=0 and not j["timed_out"]: row["infra"].append(f"exit {j['exit']}")
        if (d/"events.jsonl").exists():
          last=None
          for i,l in enumerate((d/"events.jsonl").open(errors="replace")):
            try: e=json.loads(l)
            except ValueError: continue
            if e.get("type")=="system" and e.get("subtype")=="init" and a=="B" and not any(m["name"]=="pca_agent" and m["status"]=="connected" for m in e.get("mcp_servers",[])): row["infra"].append("agent server not connected at start")
            if e.get("type")=="result" and e.get("is_error"): row["infra"].append("result error: "+str(e.get("result"))[:120])
            if e.get("type")=="turn.failed": row["infra"].append("turn failed: "+l[:160])
            if "spawn_agent" in l and (e.get("item") or {}).get("type") in ("collab_tool_call","tool_call"): row["subagents"]+=1
            for m in WEB.finditer(l): row["hits"].append((i,"web",m.group(0)[:60]))
            for m in LOC.finditer(l):
              if m.group(1) and (m.group(1),m.group(2),m.group(3))==(row["run"],row["task"],a): continue
              row["hits"].append((i,"local",m.group(0)[:80]))
        if a=="B" and k=="codex" and "pca_agent" in (d/"stderr.log").read_text(errors="replace") if (d/"stderr.log").exists() else False: row["infra"].append("stderr mentions pca_agent")
        rows.append(row)
(RR.parent/"pcab12_frontier/check_runs.json").write_text(json.dumps(rows,indent=1))
print("planned",len(rows),"finished",sum(r["seconds"] is not None for r in rows),"timeouts",sum(bool(r["timeout"]) for r in rows))
for r in rows:
  if r["infra"] and r["seconds"] is not None: print("INFRA",r["run"],r["task"],r["arm"],r["infra"][:3])
for r in rows:
  if r["hits"]: print("HIT",r["run"],r["task"],r["arm"],len(r["hits"]),collections.Counter((x[1],x[2]) for x in r["hits"]).most_common(4))
print("zero-call B",[(r["run"],r["task"]) for r in rows if r["arm"]=="B" and r["seconds"] is not None and not r["calls"]])
print("subagent runs",sum(r["subagents"]>0 for r in rows),"| CLI",collections.Counter(r["cli"] for r in rows))
