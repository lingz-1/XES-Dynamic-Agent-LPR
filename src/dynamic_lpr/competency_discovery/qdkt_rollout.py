"""Frozen qDKT rollout for cognitive-task discovery reports.

Same locked student history, target set, candidate pool and deterministic feedback
for each policy. This is a simulator proxy, not an observed learning outcome.
"""
import argparse
import json
from pathlib import Path
from .dynamic_replay import plan
from ..kt_bridge import load_qdkt, initialize, snapshot
from .task_history import task_prefix


def run(report, adapter, task, budget=10, replan_every=2, feedback_rule="threshold", question_kcs=None):
    if feedback_rule!="threshold":
        raise ValueError("Only deterministic threshold feedback is implemented")
    if budget<1 or replan_every<1:
        raise ValueError("budgets must be positive")
    if str(task.task_id)!=str(report.get("task_id")):
        raise ValueError("Task ID does not match discovery report")
    targets=list(report["evaluation_targets"])
    if not targets:
        raise ValueError("No locked evaluation targets")
    prefix=task_prefix(task,question_kcs)
    eligible={str(q) for q in adapter.eligible}
    mapping={str(q):i for q,i in adapter.mapping.items()}
    candidates={str(item["question_id"]) for row in report["resource_plan"]["candidates"]
                for item in row["resources"]}
    excluded=sorted((candidates-eligible) | (candidates-set(mapping)))
    modes=("kc_only","static_task","dynamic_task","dynamic_no_relations")
    results={}
    for mode in modes:
        state=initialize(adapter,prefix,len(prefix))
        _,initial=snapshot(adapter,state)
        missing=[k for k in targets if k not in initial]
        if missing:
            raise ValueError("Missing initial diagnostic targets: "+str(missing))
        feedback=[]
        history=[]
        used=set()
        for step in range(budget):
            # Replay only the feedback that this policy actually produced.
            proposal=plan(report,feedback,budget=step+1,replan_every=replan_every,mode=mode,
                          fixed_prefix=tuple(h["question_id"] for h in history),
                          allowed_questions=eligible & set(mapping))
            steps=proposal["steps"]
            if len(steps)<=step:
                break
            action=steps[step]
            q=action["question_id"]
            if q not in eligible or q not in mapping:
                raise ValueError("Selected question is not eligible: "+q)
            if q in used:
                raise ValueError("Repeated question: "+q)
            used.add(q)
            probs,_=snapshot(adapter,state)
            probability=float(probs[0,mapping[q]])
            response=int(probability>=0.5)
            state=adapter.advance(state,q,response)
            _,updated=snapshot(adapter,state)
            feedback.append({k:float(updated[k]) for k in targets})
            history.append({"step":step+1,"question_id":q,
                            "task_id":action["task_id"],
                            "predicted_correct_probability":probability,
                            "simulated_response":response,
                            "target_state_after":feedback[-1],
                            "replan_boundary":action["replan_boundary"],
                            "subgraph_regenerated":False})
        _,final=snapshot(adapter,state)
        def ep(values):
            return sum(float(values[k])>=0.5 for k in targets)/len(targets)
        results[mode]={"initial_ep":ep(initial),"final_ep":ep(final),
                       "delta_ep":ep(final)-ep(initial),
                       "steps_executed":len(history),"history":history,
                       "final_target_state":{k:float(final[k]) for k in targets}}
    return {"status":"qdkt_simulated_rollout",
            "task_id":str(task.task_id),"evaluation_targets":targets,
            "budget":budget,"feedback_rule":feedback_rule,
            "replan_every":replan_every,"excluded_ineligible_candidates":excluded,
            "results":results,
            "limitations":["Ep is thresholded frozen-qDKT diagnostic mastery, not actual student learning.",
                           "Deterministic >=0.5 response can amplify simulated gains.",
                           "All policies use discovery-conditioned question candidates, not an independent KC-only retrieval baseline.",
                           "Subgraph regeneration is not implemented; replan uses updated KT state only.",
                           "Task fit and dependencies are unverified."]}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report",type=Path,required=True)
    p.add_argument("--processed",type=Path,required=True)
    p.add_argument("--kt-root",type=Path,required=True)
    p.add_argument("--lpr-root",type=Path,required=True)
    p.add_argument("--device",default="cuda")
    p.add_argument("--budget",type=int,default=10)
    p.add_argument("--replan-every",type=int,default=2)
    p.add_argument("--out",type=Path)
    a=p.parse_args()
    report=json.loads(a.report.read_text(encoding="utf-8"))
    adapter=load_qdkt(a.lpr_root,a.kt_root,a.device)
    from src.environment.task_loader import load_tasks
    tasks=load_tasks(a.kt_root,a.lpr_root/"artifacts/tasks/v2_qdkt_window","lpr_valid")
    matches=[t for t in tasks if str(t.task_id)==str(report.get("task_id"))]
    if len(matches)!=1:
        raise ValueError("Expected exactly one matching locked LPR task")
    question_kcs=json.loads((a.processed/"data/questions/question_kc.json").read_text(encoding="utf-8-sig"))
    result=run(report,adapter,matches[0],a.budget,a.replan_every,question_kcs=question_kcs)
    out=a.out or a.report.with_name(a.report.stem+"_qdkt_rollout.json")
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({"output":str(out),"status":result["status"],
                      "final_ep":{k:v["final_ep"] for k,v in result["results"].items()}},ensure_ascii=False))


if __name__=="__main__":
    main()
