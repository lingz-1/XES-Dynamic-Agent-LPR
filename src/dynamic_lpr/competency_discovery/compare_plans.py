"""Offline, leakage-aware diagnostic comparison of KC and task organization.

No KT rollout or educational effectiveness is claimed. Input is a discovery report.
Run: python -m dynamic_lpr.competency_discovery.compare_plans --report artifacts/competency_discovery/graph_1.json
"""
import argparse
import json
from pathlib import Path


def compare(report, budget=8):
    if budget < 1:
        raise ValueError("budget must be positive")
    graph=report["graph"]
    state=report.get("initial_target_kt") or {}
    targets=set(report.get("all_unmastered_targets") or report.get("targets") or [])
    tasks=graph.get("tasks",[])
    plan=report.get("resource_plan",{})
    question_kcs={}
    task_for_question={}
    for row in plan.get("candidates",[]):
        for item in row.get("resources",[]):
            q=str(item["question_id"])
            question_kcs.setdefault(q,set()).update(item.get("matched_kcs",[]))
            task_for_question.setdefault(q,[]).append(row["task_id"])
    def gap(k):
        v=state.get(k)
        return 1-float(v) if isinstance(v,(int,float)) and 0<=v<=1 else 0.5
    # Identical candidate universe and static learner state across all comparisons.
    universe=sorted(question_kcs)
    def score(q):
        ks=question_kcs[q]&targets
        return sum(gap(k) for k in ks)/len(ks) if ks else 0.0
    kc_only=sorted(universe,key=lambda q:(-score(q),q))[:budget]
    # Round-robin tasks avoids consuming the budget on a single cognitive task.
    queues={t["id"]:sorted((q for q in universe if t["id"] in task_for_question[q]),
                            key=lambda q:(-score(q),q)) for t in tasks}
    def round_robin(order):
        local_queues={k:list(v) for k,v in queues.items()}
        result=[]
        while len(result)<budget:
            progressed=False
            for task_id in order:
                queue=local_queues[task_id]
                while queue and queue[0] in result:
                    queue.pop(0)
                if queue and len(result)<budget:
                    result.append(queue.pop(0))
                    progressed=True
            if not progressed:
                break
        return result
    ids=[t["id"] for t in tasks]
    grouped=round_robin(ids)
    # Hypothesized edges are never treated as verified dependencies.
    # Diagnostic topological order only; do not present as an executable curriculum.
    edges=graph.get("hypothesized_supports",[])
    successors={i:set() for i in ids}
    indegree={i:0 for i in ids}
    for edge in edges:
        a,b=edge.get("source"),edge.get("target")
        if a in successors and b in successors and b not in successors[a] and a!=b:
            successors[a].add(b)
            indegree[b]+=1
    ready=sorted(i for i in ids if indegree[i]==0)
    order=[]
    while ready:
        node=ready.pop(0)
        order.append(node)
        for child in sorted(successors[node]):
            indegree[child]-=1
            if indegree[child]==0:
                ready.append(child)
                ready.sort()
    acyclic=len(order)==len(ids)
    def task_blocks(order):
        # Complete each prerequisite task block before advancing.
        result=[]
        for task_id in order:
            for q in queues[task_id]:
                if q not in result and len(result)<budget:
                    result.append(q)
        return result
    structured=task_blocks(order) if acyclic else None
    def describe(seq):
        if seq is None:
            return None
        return {"questions":seq,"task_ids":[task_for_question[q] for q in seq],
                "covered_target_kcs":sorted(set().union(*(question_kcs[q]&targets for q in seq)) if seq else set()),
                "mean_initial_KT_gap":round(sum(score(q) for q in seq)/len(seq),6) if seq else None}
    return {"status":"offline_decision_diagnostic_only",
            "budget":budget,"candidate_universe_size":len(universe),
            "candidate_universe_source":"discovery construction evidence only",
            "kc_only":describe(kc_only),
            "task_grouped":describe(grouped),
            "task_structured_hypothesis_only":describe(structured),
            "hypothesized_task_order":order if acyclic else None,
            "cycle_detected":not acyclic,
            "task_fit_verified":False,"dependencies_verified":False,
            "learning_effect_evaluated":False,
            "limitations":["Candidate pool is conditioned on the discovered task graph, so this is not a fair independent KC-only benchmark.",
                           "Task membership comes from the graph constructor, not independently verified task-question fit.",
                           "Task ordering uses unverified SUPPORTS hypotheses for diagnosis only.",
                           "Initial KT gap is not a simulated or observed learning gain."]}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report",type=Path,required=True)
    parser.add_argument("--budget",type=int,default=8)
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    result=compare(json.loads(args.report.read_text(encoding="utf-8")),args.budget)
    out=args.out or args.report.with_name(args.report.stem+"_comparison.json")
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({"status":result["status"],"output":str(out),"candidate_universe_size":result["candidate_universe_size"]},ensure_ascii=False))


if __name__=="__main__":
    main()
