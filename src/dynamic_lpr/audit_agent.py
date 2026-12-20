"""Live graph-agent audit without PPO or simulated learning."""
import argparse
import json
import time
from pathlib import Path
from .adapters import load_xes_graph
from .competency import attach_competencies
from .metadata import load_metadata
from .history import Interaction
from .schema import Goal, Kind
from .kt_bridge import load_qdkt, initialize, snapshot
from .staged_graph import construct_staged
from .api_config import api_policy

def main():
    p=argparse.ArgumentParser()
    for name in ("processed","kt-root","lpr-root"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--target",help="Explicit competency ID; omit to list competencies")
    p.add_argument("--rollout",action="store_true",help="Run sequential simulated task audit")
    p.add_argument("--task-first",action="store_true",help="Audit executable task-conditioned needs")
    p.add_argument("--locked",action="store_true",help="Use original locked KC goals")
    p.add_argument("--students",type=int,default=2)
    p.add_argument("--max-calls",type=int,default=8)
    p.add_argument("--max-nodes",type=int,default=200)
    p.add_argument("--device",default="cuda")
    p.add_argument("--out",type=Path,default=Path("artifacts/agent_audit"))
    p.add_argument("--min-unmastered",type=int,default=1,help="Development audit: minimum initially unmet target KCs")
    a=p.parse_args()
    if a.min_unmastered<1: p.error("--min-unmastered must be positive")
    root=a.processed/"data"
    g=root/"graph/ability_graph_v2"
    kc=g/"direct_node_relations_v1_4/kc/preprocessed_v1/kc_graph_preprocessed_v1.json"
    comp=g/"lpr_graph_v0.3_queryable"
    index=attach_competencies(load_xes_graph(kc,root/"questions/question_kc.json",root/"questions/items.jsonl"),comp)
    metadata=load_metadata(kc,comp)
    if not a.target and not a.locked:
        for n in index.nodes.values():
            if n.kind==Kind.COMPETENCY:
                print(n.id,metadata.get(n.id,{}).get("name",""))
        return
    if (not a.locked and index.nodes[a.target].kind!=Kind.COMPETENCY) or a.students<1:
        p.error("competency target and positive student count required")
    if a.rollout and not a.task_first: p.error("--rollout requires --task-first")
    if a.task_first and not a.locked: p.error("--task-first requires --locked")
    policy=api_policy()
    a.out.mkdir(parents=True,exist_ok=True)
    def save(name,graph,trace):
        from dataclasses import asdict
        payload={"nodes":[dict(asdict(n),metadata=metadata.get(n.id,{})) for n in graph.nodes],
                 "edges":[asdict(e) for e in graph.edges],"evidence":[asdict(o) for o in graph.evidence],"trace":trace}
        (a.out/name).write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding="utf-8")
    if a.locked:
        adapter=load_qdkt(a.lpr_root,a.kt_root,a.device)
        from src.environment.task_loader import load_tasks
        tasks=load_tasks(a.kt_root,a.lpr_root/"artifacts/tasks/v2_qdkt_window","lpr_valid")
        seen=set()
        skipped={"undiagnosable":0,"fully_mastered":0,"below_min_unmastered":0}
        for t in tasks:
            if t.student_id in seen: continue
            goal=Goal(tuple("KC:"+str(k) for k in t.targets),10)
            prefix=tuple(Interaction("Q:"+str(q),tuple("KC:"+str(k) for k in ks),bool(y),i) for i,(q,ks,y) in enumerate(zip(t.questions,t.concepts,t.responses)))
            prob,state=snapshot(adapter,initialize(adapter,prefix,len(prefix)))
            values=[state.get(k) for k in goal.targets]
            import math
            if any(v is None or not math.isfinite(v) for v in values):
                skipped["undiagnosable"]+=1
                continue
            unmet=sum(v<.5 for v in values)
            if unmet==0:
                skipped["fully_mastered"]+=1
                continue
            if unmet<a.min_unmastered:
                skipped["below_min_unmastered"]+=1
                continue
            print(f"Selected {t.task_id}: {unmet}/{len(values)} initially unmet targets",flush=True)
            n=len(seen)+1
            if a.rollout:
                from .task_rollout import rollout
                report=rollout(index,adapter,goal,policy,metadata,prefix,len(prefix),a.max_nodes,a.max_calls)
                report["task_id"]=t.task_id
                (a.out/f"rollout_{n}.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
                seen.add(t.student_id)
                if len(seen)>=a.students: break
                continue
            if a.task_first:
                from dataclasses import asdict
                from .task_agent import construct_tasks, construct_needs, materialize
                from .kt_bridge import eligible_questions
                task_plan,goal_trace=construct_tasks(index,goal,policy,metadata,a.max_calls)
                needs,learner_trace=construct_needs(index,task_plan,policy,prefix,len(prefix),state,eligible_questions(adapter),metadata,a.max_calls,probabilities={"Q:"+str(q):float(prob[0,i]) for q,i in adapter.mapping.items() if q in adapter.eligible})
                graph=materialize(index,task_plan,[],max_nodes=a.max_nodes)
                learner=materialize(index,task_plan,needs,prefix,len(prefix),a.max_nodes)
                save(f"goal_{n}.json",graph,goal_trace)
                save(f"learner_{n}.json",learner,learner_trace)
                payload={"task_id":t.task_id,"tasks":[asdict(x) for x in task_plan],"needs":needs,"kt_proxy":state,
                         "selected_questions":[x.id for x in learner.nodes if x.kind==Kind.QUESTION]}
                (a.out/f"tasks_{n}.json").write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding="utf-8")
                seen.add(t.student_id)
                if len(seen)>=a.students: break
                continue
            graph,trace=construct_staged(index,goal,policy,max_nodes=a.max_nodes,max_calls=a.max_calls,metadata=metadata)
            save(f"goal_{n}.json",graph,trace)
            learner,trace=construct_staged(index,goal,policy,prefix,len(prefix),state,metadata=metadata,phase="learner",base=graph,max_nodes=a.max_nodes,max_calls=a.max_calls)
            save(f"learner_{n}.json",learner,trace)
            seen.add(t.student_id)
            if len(seen)>=a.students: break
        (a.out/"selection_summary.json").write_text(json.dumps({"selected":len(seen),"requested":a.students,"skipped_scanned_windows":skipped,"min_unmastered":a.min_unmastered,"threshold":.5},indent=2),encoding="utf-8")
        print(f"Saved {len(seen)} locked task graph pairs to {a.out}; skipped scanned windows: {skipped}")
        return
    goal=Goal((a.target,),10)
    graph,trace=construct_staged(index,goal,policy,max_nodes=a.max_nodes,max_calls=a.max_calls,metadata=metadata)
    save("goal.json",graph,trace)
    adapter=load_qdkt(a.lpr_root,a.kt_root,a.device)
    from src.environment.task_loader import load_tasks
    tasks=load_tasks(a.kt_root,a.lpr_root/"artifacts/tasks/v2_qdkt_window","lpr_valid")
    # Select distinct students with observed supporting KC evidence, not by outcome.
    supporting={e.source for e in index.incoming[a.target] if index.nodes[e.source].kind==Kind.KC}
    seen=set()
    for t in tasks:
        if t.student_id in seen: continue
        prefix=tuple(Interaction("Q:"+str(q),tuple("KC:"+str(k) for k in ks),bool(y),i)
                     for i,(q,ks,y) in enumerate(zip(t.questions,t.concepts,t.responses)))
        if not any(supporting.intersection(o.kcs) for o in prefix): continue
        _,state=snapshot(adapter,initialize(adapter,prefix,len(prefix)))
        learner,trace=construct_staged(index,goal,policy,prefix,len(prefix),state,metadata=metadata,
                                phase="learner",base=graph,max_nodes=a.max_nodes,max_calls=a.max_calls)
        seen.add(t.student_id)
        save(f"learner_{len(seen)}.json",learner,trace)
        if len(seen)>=a.students: break
    print(f"Saved goal and {len(seen)} learner graphs to {a.out}")
if __name__=="__main__": main()
