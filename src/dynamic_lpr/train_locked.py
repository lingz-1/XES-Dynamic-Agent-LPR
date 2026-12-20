"""Locked KC-goal experiment; validation never updates policy."""
import argparse
import json
import random
import os
from pathlib import Path
import torch
from .adapters import load_xes_graph
from .competency import attach_competencies
from .metadata import load_metadata
from .history import Interaction
from .schema import Goal
from .kt_bridge import load_qdkt, eligible_questions, initialize, snapshot
from .selection import select
from .refresh import AgentRefresh
from .model_policy import ModelPolicy
from .rl_env import GraphEnv
from .train import train

def main():
    p=argparse.ArgumentParser()
    for name in ("processed","kt-root","lpr-root"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--mode",choices=("fixed","dynamic","agent"),default="dynamic")
    p.add_argument("--device",default="cuda")
    p.add_argument("--train-tasks",type=int,default=8)
    p.add_argument("--valid-tasks",type=int,default=3)
    p.add_argument("--updates",type=int,default=1)
    p.add_argument("--episodes",type=int,default=2)
    p.add_argument("--budget",type=int,choices=(10,20),default=10)
    p.add_argument("--candidate-budget",type=int,default=50)
    p.add_argument("--stage-length",type=int,default=3)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--out",type=Path,default=Path("artifacts/ppo/locked"))
    a=p.parse_args()
    if min(a.train_tasks,a.valid_tasks,a.updates,a.episodes)<1:
        p.error("positive task and training counts required")
    root=a.processed/"data"
    g=root/"graph/ability_graph_v2"
    kc=g/"direct_node_relations_v1_4/kc/preprocessed_v1/kc_graph_preprocessed_v1.json"
    comp=g/"lpr_graph_v0.3_queryable"
    index=attach_competencies(load_xes_graph(kc,root/"questions/question_kc.json",root/"questions/items.jsonl"),comp)
    metadata=load_metadata(kc,comp)
    adapter=load_qdkt(a.lpr_root,a.kt_root,a.device)
    from src.environment.task_loader import load_tasks
    folder=a.lpr_root/"artifacts/tasks/v2_qdkt_window"
    tr=load_tasks(a.kt_root,folder,"lpr_train")
    va=load_tasks(a.kt_root,folder,"lpr_valid")
    if {t.student_id for t in tr}&{t.student_id for t in va}:
        raise ValueError("student leakage")
    rng=random.Random(a.seed)
    tr=rng.sample(list(tr),min(len(tr),a.train_tasks))
    va=rng.sample(list(va),min(len(va),a.valid_tasks))
    if not tr or not va: raise ValueError("empty split")
    eligible=eligible_questions(adapter)
    policy=None
    if a.mode=="agent":
        policy=ModelPolicy(os.environ["LPR_API_ENDPOINT"],os.environ["LPR_API_MODEL"],os.environ["LPR_API_KEY"])
    def factory(t):
        if len(t.concepts)!=len(t.questions): raise ValueError("audited concepts missing")
        prefix=tuple(Interaction("Q:"+str(q),tuple("KC:"+str(k) for k in ks),bool(y),i)
                     for i,(q,ks,y) in enumerate(zip(t.questions,t.concepts,t.responses)))
        targets=tuple("KC:"+str(k) for k in t.targets)
        goal=Goal(targets,a.budget)
        _, initial=snapshot(adapter,initialize(adapter,prefix,len(prefix)))
        if any(abs(initial["KC:"+str(k)]-v)>1e-5 for k,v in t.initial_target_proxy):
            raise ValueError("initial proxy differs from audit")
        if sum(initial[k]>=.5 for k in targets)!=t.initial_mastered_count or t.initial_mastered_count==len(targets):
            raise ValueError("initial mastery differs from audit")
        def rule(previous,history,cutoff,kc_state,remaining):
            if a.mode=="fixed" and previous is not None: return previous
            return select(index,goal,history,cutoff,a.candidate_budget,eligible,a.mode,kc_state).graph
        refresh=AgentRefresh(index,goal,policy,policy,metadata,candidate_budget=a.candidate_budget) if policy else rule
        return GraphEnv(index,adapter,goal,prefix,len(prefix),targets,refresh,a.stage_length,a.candidate_budget)
    a.out.mkdir(parents=True,exist_ok=True)
    print(f"Locked tasks: train={len(tr)}, valid={len(va)}",flush=True)
    model,reports=train(factory,tr,a.updates,a.episodes,a.device,seed=a.seed,checkpoint=a.out/"model.pt")
    model.eval()
    rows=[]
    with torch.no_grad():
        for i,t in enumerate(va,1):
            env=factory(t)
            obs=env.reset()
            trace=[]
            while True:
                dist,_=model(torch.as_tensor(obs,dtype=torch.float32,device=a.device).unsqueeze(0))
                obs,_,done,info=env.step(int(dist.probs.argmax(-1).item()))
                trace.append(info)
                if done: break
            rows.append(dict(env.metrics,task_id=t.task_id,student_id=t.student_id,trace=trace))
            print(f"Validation {i}/{len(va)} Ep={env.metrics['ep']}",flush=True)
    if any(r["ep"] is None for r in rows): raise ValueError("invalid locked validation episode")
    report={"mode":a.mode,"budget":a.budget,"seed":a.seed,"train_task_ids":[t.task_id for t in tr],
            "valid_task_ids":[t.task_id for t in va],"training":reports,
            "validation":{"ep":sum(r["ep"] for r in rows)/len(rows),"count":len(rows),"rows":rows}}
    (a.out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    print(json.dumps({"validation_ep":report["validation"]["ep"],"count":len(rows),"report":str(a.out/"report.json")},indent=2))
if __name__=="__main__": main()
