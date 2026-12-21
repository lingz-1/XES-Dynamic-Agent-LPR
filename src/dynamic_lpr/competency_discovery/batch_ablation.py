"""Run matched maximum-budget qDKT ablations over generated locked student reports.

Example:
python -m dynamic_lpr.competency_discovery.batch_ablation --reports artifacts/competency_discovery/graph_*.json --processed ../processed --kt-root ../kt-experiment --lpr-root ../XES-LPR-reproduce --budget 20 --seeds 42 43 44
"""
import argparse
import glob
import json
import subprocess
import sys
import time
from pathlib import Path

ARMS={
    "kc_catalog":["--policy-mode","kc_catalog","--max-regenerations","0"],
    "static_task":["--max-regenerations","0"],
    "periodic":["--trigger","periodic","--max-regenerations","2"],
    "exhaustion":["--trigger","exhaustion","--max-regenerations","2"],
    "hybrid":["--trigger","hybrid","--max-regenerations","2"],
}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reports",type=Path,nargs="+",required=True)
    p.add_argument("--processed",type=Path,required=True)
    p.add_argument("--kt-root",type=Path,required=True)
    p.add_argument("--lpr-root",type=Path,required=True)
    p.add_argument("--budget",type=int,default=20)
    p.add_argument("--seeds",type=int,nargs="+",default=[42,43,44])
    p.add_argument("--arms",nargs="+",choices=tuple(ARMS),default=list(ARMS))
    p.add_argument("--out-dir",type=Path,default=Path("artifacts/competency_discovery/batch20"))
    p.add_argument("--device",default="cuda")
    p.add_argument("--replan-every",type=int,default=2)
    p.add_argument("--max-calls",type=int,default=12)
    a=p.parse_args()
    a.out_dir.mkdir(parents=True,exist_ok=True)
    summary_path=a.out_dir/"summary.json"
    rows=json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else []
    rows=[row for row in rows if not row.get("error") and row.get("output") and Path(row["output"]).exists()]
    completed={(row["report"],row["arm"],row["seed"]) for row in rows}
    expanded=[]
    for pattern in a.reports:
        expanded.extend(Path(p) for p in sorted(glob.glob(str(pattern))))
    reports=[p for p in dict.fromkeys(expanded) if p.is_file()]
    if not reports:
        p.error("No existing JSON report files found for --reports")
    total=len(reports)*len(a.seeds)*len(a.arms)
    done=len(completed)
    succeeded=len(completed)
    failed=0
    started=time.monotonic()
    def progress(current,arm,seed):
        elapsed=time.monotonic()-started
        width=24
        filled=int(width*done/total) if total else width
        bar="#"*filled+"-"*(width-filled)
        print(f"[{bar}] {done}/{total} ({done/total:.1%}) "
              f"ok={succeeded} failed={failed} elapsed={elapsed:.0f}s "
              f"student={current} arm={arm} seed={seed}",flush=True)
    for report in reports:
        data=json.loads(report.read_text(encoding="utf-8"))
        if not data.get("task_id") or not data.get("evaluation_targets"):
            print("SKIP report without locked task:",report,flush=True)
            continue
        for seed in a.seeds:
            for arm in a.arms:
                if arm!="kc_catalog" and (not data.get("graph",{}).get("tasks") or not data.get("resource_plan",{}).get("candidates")):
                    print("SKIP Agent arm without usable task graph:",report,arm,flush=True)
                    continue
                if (str(report),arm,seed) in completed:
                    continue
                output=a.out_dir/(report.stem+"_"+arm+"_seed"+str(seed)+".json")
                command=[sys.executable,"-m","dynamic_lpr.competency_discovery.regenerate_rollout",
                         "--report",str(report),"--processed",str(a.processed),
                         "--kt-root",str(a.kt_root),"--lpr-root",str(a.lpr_root),
                         "--device",a.device,"--budget",str(a.budget),
                         "--feedback-rule","bernoulli","--seed",str(seed),
                         "--replan-every",str(a.replan_every),
                         "--max-calls",str(a.max_calls),"--out",str(output)]+ARMS[arm]
                print("RUN",report.name,seed,arm,flush=True)
                progress(report.stem,arm,seed)
                proc=subprocess.run(command,text=True,capture_output=True)
                done+=1
                if proc.returncode:
                    failed+=1
                    progress(report.stem,arm,seed)
                    rows.append({"report":str(report),"arm":arm,"seed":seed,
                                 "error":proc.stderr[-3000:] or proc.stdout[-3000:]})
                    print("FAILED",proc.stderr[-500:],flush=True)
                    summary_path.write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding="utf-8")
                    continue
                succeeded+=1
                progress(report.stem,arm,seed)
                result=json.loads(output.read_text(encoding="utf-8"))
                rows.append({"report":str(report),"task_id":result["task_id"],
                             "arm":arm,"seed":seed,"steps":result["steps_executed"],
                             "stop_reason":result["stop_reason"],"max_budget":a.budget,
                             "initial_ep":result["initial_ep"],"final_ep":result["final_ep"],
                             "mean_probability":result["final_target_mean_probability"],
                             "fallback_steps":result["catalog_fallback_steps"],
                             "accepted_regenerations":result["accepted_regenerations"],
                             "output":str(output)})
                if result["steps_executed"]>a.budget:
                    raise RuntimeError("Maximum budget violated: "+str(output))
                summary_path.write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding="utf-8")
    print("Completed",sum("error" not in r for r in rows),"of",total,"runs. Summary:",summary_path)

if __name__=="__main__":
    main()
