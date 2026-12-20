"""Receding-horizon task selection with externally supplied KT feedback.

This module does not fabricate simulator responses or Ep. Replay real/KT feedback
snapshots through --feedback; future qDKT rollout must supply the same interface.
"""
import argparse
import json
from pathlib import Path


def plan(report, feedback, budget=10, replan_every=2, mode="dynamic_task", fixed_prefix=(), allowed_questions=None):
    if budget<1 or replan_every<1:
        raise ValueError("budgets must be positive")
    if mode not in ("kc_only","static_task","dynamic_task","dynamic_no_relations"):
        raise ValueError("unknown mode")
    graph=report["graph"]
    tasks={t["id"]:t for t in graph.get("tasks",[])}
    rows=report["resource_plan"]["candidates"]
    options=[]
    for row in rows:
        for item in row["resources"]:
            options.append({"question_id":str(item["question_id"]),"task_id":row["task_id"],
                            "kcs":set(item["matched_kcs"])})
    if allowed_questions is not None:
        allowed_questions=set(map(str,allowed_questions))
        options=[o for o in options if o["question_id"] in allowed_questions]
    if len(set(fixed_prefix))!=len(fixed_prefix):
        raise ValueError("fixed_prefix contains repeated questions")
    targets=set(report.get("evaluation_targets") or report.get("targets") or [])
    initial=dict(report.get("initial_target_kt") or {})
    edges=graph.get("hypothesized_supports",[])
    prerequisites={t:set() for t in tasks}
    for edge in edges:
        if edge.get("target") in tasks and edge.get("source") in tasks:
            prerequisites[edge["target"]].add(edge["source"])
    used=set()
    completed=set()
    trace=[]
    state=initial.copy()
    feedback=feedback or []
    def score(item, current, covered):
        ks=item["kcs"]&targets
        gaps=[1-float(current[k]) for k in ks if k in current and isinstance(current[k],(int,float)) and 0<=current[k]<=1]
        gap=sum(gaps)/len(gaps) if gaps else 0.5
        novelty=len(ks-covered)
        return gap+0.12*novelty
    frozen_order=None
    for step in range(budget):
        if step and step<=len(feedback):
            update=feedback[step-1]
            if not isinstance(update,dict):
                raise ValueError("feedback entries must be KC->probability objects")
            for k,v in update.items():
                if k not in targets or not isinstance(v,(int,float)) or not 0<=v<=1:
                    raise ValueError("invalid feedback KC or probability: "+str(k))
            state.update(update)
        available=[o for o in options if o["question_id"] not in used]
        if not available:
            break
        covered=set().union(*(o["kcs"] for o in options if o["question_id"] in used)) if used else set()
        if mode=="kc_only":
            ordered=sorted(available,key=lambda o:(-score(o,state,covered),o["question_id"]))
        else:
            # Dependency is a soft preference, not a mandatory prerequisite.
            def task_score(o):
                bonus=0.0
                if mode=="dynamic_task":
                    prereq=prerequisites.get(o["task_id"],set())
                    bonus=0.08*len(prereq&completed)-0.04*len(prereq-completed)
                task_novelty=0.06 if o["task_id"] not in completed else 0.0
                return score(o,state if mode.startswith("dynamic") else initial,covered)+bonus+task_novelty
            ordered=sorted(available,key=lambda o:(-task_score(o),o["question_id"]))
            if mode=="static_task":
                if frozen_order is None:
                    frozen_order=[o["question_id"] for o in ordered]
                ordered=sorted(available,key=lambda o:frozen_order.index(o["question_id"]))
        if step<len(fixed_prefix):
            matches=[o for o in available if o["question_id"]==str(fixed_prefix[step])]
            if not matches:
                raise ValueError("fixed_prefix question unavailable at step "+str(step))
            chosen=matches[0]
        else:
            chosen=ordered[0]
        used.add(chosen["question_id"])
        if not any(o["task_id"]==chosen["task_id"] and o["question_id"] not in used for o in options):
            completed.add(chosen["task_id"])
        trace.append({"step":step+1,"question_id":chosen["question_id"],
                      "task_id":chosen["task_id"],"matched_kcs":sorted(chosen["kcs"]),
                      "state_source":"feedback" if step and step<=len(feedback) else "initial_or_last_known",
                      "replan_boundary":step%replan_every==0,
                      "subgraph_regenerated":False,"fixed_history":step<len(fixed_prefix)})
    return {"status":"feedback_replay_not_KT_rollout","mode":mode,
            "evaluation_targets":sorted(targets),"budget":budget,
            "steps":trace,"final_state_if_provided":state,
            "ep":None,"simulated_feedback":False,
            "regeneration_supported":False,
            "limitations":["Feedback must be supplied externally after each action; this does not execute qDKT.",
                           "No task subgraph regeneration is performed; replan_boundary only marks opportunities.",
                           "Task fit and SUPPORTS edges are unverified.",
                           "Candidate pool is construction evidence, not an independent KC-only universe.",
                           "No learning gain or Ep can be inferred from question selection."]}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report",type=Path,required=True)
    p.add_argument("--feedback",type=Path,help="JSON array of post-action KC probability snapshots")
    p.add_argument("--budget",type=int,default=10)
    p.add_argument("--replan-every",type=int,default=2)
    p.add_argument("--out",type=Path)
    a=p.parse_args()
    report=json.loads(a.report.read_text(encoding="utf-8"))
    feedback=json.loads(a.feedback.read_text(encoding="utf-8")) if a.feedback else []
    result={mode:plan(report,feedback,a.budget,a.replan_every,mode)
            for mode in ("kc_only","static_task","dynamic_task","dynamic_no_relations")}
    out=a.out or a.report.with_name(a.report.stem+"_dynamic_replay.json")
    out.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({"output":str(out),"feedback_steps":len(feedback),"ep_available":False},ensure_ascii=False))


if __name__=="__main__":
    main()
