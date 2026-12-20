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
from .graph_agent import construct
from .agent_rollout import seed_graph
from .api_config import api_policy

def main():
    p=argparse.ArgumentParser()
    for name in ("processed","kt-root","lpr-root"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--target",help="Explicit competency ID; omit to list competencies")
    p.add_argument("--students",type=int,default=2)
    p.add_argument("--max-calls",type=int,default=8)
    p.add_argument("--max-nodes",type=int,default=200)
    p.add_argument("--device",default="cuda")
    p.add_argument("--out",type=Path,default=Path("artifacts/agent_audit"))
    a=p.parse_args()
    root=a.processed/"data"
    g=root/"graph/ability_graph_v2"
    kc=g/"direct_node_relations_v1_4/kc/preprocessed_v1/kc_graph_preprocessed_v1.json"
    comp=g/"lpr_graph_v0.3_queryable"
    index=attach_competencies(load_xes_graph(kc,root/"questions/question_kc.json",root/"questions/items.jsonl"),comp)
    metadata=load_metadata(kc,comp)
    if not a.target:
        for n in index.nodes.values():
            if n.kind==Kind.COMPETENCY:
                print(n.id,metadata.get(n.id,{}).get("name",""))
        return
    if index.nodes[a.target].kind!=Kind.COMPETENCY or a.students<1:
        p.error("competency target and positive student count required")
    policy=api_policy()
    def live(ctx):
        start=time.perf_counter()
        print(ctx["phase"],"round",ctx["round"],"requesting API...",flush=True)
        command=policy(ctx)
        print(ctx["phase"],"round",ctx["round"],[c["op"] for c in command.get("commands",[command])],f"{time.perf_counter()-start:.2f}s",flush=True)
        return command
    a.out.mkdir(parents=True,exist_ok=True)
    def save(name,graph,trace):
        from dataclasses import asdict
        payload={"nodes":[dict(asdict(n),metadata=metadata.get(n.id,{})) for n in graph.nodes],
                 "edges":[asdict(e) for e in graph.edges],"evidence":[asdict(o) for o in graph.evidence],"trace":trace}
        (a.out/name).write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding="utf-8")
    goal=Goal((a.target,),10)
    graph,trace=construct(index,goal,live,max_nodes=a.max_nodes,max_calls=a.max_calls,metadata=metadata)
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
        learner,trace=construct(index,goal,live,prefix,len(prefix),state,a.max_nodes,a.max_calls,
                                phase="learner",seed=seed_graph(graph,goal),metadata=metadata)
        seen.add(t.student_id)
        save(f"learner_{len(seen)}.json",learner,trace)
        if len(seen)>=a.students: break
    print(f"Saved goal and {len(seen)} learner graphs to {a.out}")
if __name__=="__main__": main()
