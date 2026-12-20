"""Development-only XES training entry point; explicit synthetic goal."""
import argparse
import json
import os
from pathlib import Path
from .adapters import load_xes_graph
from .competency import attach_competencies
from .metadata import load_metadata
from .history import histories
from .schema import Goal, Kind, Relation
from .kt_bridge import load_qdkt, eligible_questions
from .selection import select
from .refresh import AgentRefresh
from .model_policy import ModelPolicy
from .rl_env import GraphEnv
from .train import train

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--processed", type=Path, required=True)
    p.add_argument("--kt-root", required=True)
    p.add_argument("--lpr-root", required=True)
    p.add_argument("--target", required=True, help="Explicit synthetic KC: or A: goal")
    p.add_argument("--mode", choices=["fixed","dynamic","agent"], default="dynamic")
    p.add_argument("--device", default="cuda")
    p.add_argument("--students", type=int, default=8)
    p.add_argument("--updates", type=int, default=1)
    p.add_argument("--episodes", type=int, default=2)
    p.add_argument("--budget", type=int, default=10)
    p.add_argument("--stage-length", type=int, default=3)
    p.add_argument("--candidate-budget", type=int, default=50)
    p.add_argument("--checkpoint", default="artifacts/ppo/dev.pt")
    args = p.parse_args()
    if args.students < 1:
        p.error("students must be positive")
    root = args.processed / "data"
    graph_root = root / "graph/ability_graph_v2"
    kc_path = graph_root / "direct_node_relations_v1_4/kc/preprocessed_v1/kc_graph_preprocessed_v1.json"
    comp = graph_root / "lpr_graph_v0.3_queryable"
    index = attach_competencies(load_xes_graph(kc_path,root/"questions/question_kc.json",
                                               root/"questions/items.jsonl"),comp)
    metadata = load_metadata(kc_path,comp)
    adapter = load_qdkt(args.lpr_root,args.kt_root,args.device)
    eligible = eligible_questions(adapter)
    goal = Goal((args.target,),args.budget)
    kind = index.nodes[args.target].kind
    targets = (args.target,) if kind == Kind.KC else tuple(sorted({
        e.source for e in index.incoming[args.target] if e.relation == Relation.SUPPORTS
        and index.nodes[e.source].kind == Kind.KC}))
    targets = tuple(k for k in targets if adapter.probes.get(k.removeprefix("KC:")))
    if not targets:
        raise ValueError("No frozen diagnostic targets")
    tasks = []
    for uid, records in histories(args.kt_root,"lpr_train"):
        if len(records)>=200 and len({k for o in records[:200] for k in o.kcs})>=20:
            tasks.append((uid,records[:120]))
            if len(tasks)>=args.students:
                break
    refresh = None
    if args.mode == "agent":
        policy = ModelPolicy(os.environ["LPR_API_ENDPOINT"],os.environ["LPR_API_MODEL"],
                             os.environ["LPR_API_KEY"])
        refresh = AgentRefresh(index,goal,policy,policy,metadata,
                               candidate_budget=args.candidate_budget)
    def factory(task):
        _, prefix = task
        def rule(previous, history, cutoff, kc, remaining):
            return select(index,goal,history,cutoff,args.candidate_budget,
                          eligible,args.mode,kc).graph
        return GraphEnv(index,adapter,goal,prefix,len(prefix),targets,
                        refresh if refresh is not None else rule,
                        args.stage_length,args.candidate_budget)
    _, reports = train(factory,tasks,args.updates,args.episodes,args.device,
                       checkpoint=args.checkpoint)
    print(json.dumps({"mode":args.mode,"synthetic_goal":args.target,
                      "students":len(tasks),"reports":reports,
                      "cache_hits":refresh.hits if refresh else None,
                      "cache_misses":refresh.misses if refresh else None},indent=2))

if __name__ == "__main__":
    main()
