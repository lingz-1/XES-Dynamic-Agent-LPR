"""Optional online Agent re-discovery during qDKT rollout.

At a fixed interval, build a NEW local task graph from the CURRENT frozen qDKT
diagnosis, then continue planning from the new candidate pool. Old actions are
never replayed, and evaluation targets never change. This is expensive and
experimental; discovery model reviews are not independent educational evidence.
"""
import argparse
import json
import random
from pathlib import Path
from .experiment import (Workspace, run as discover, merge_local_graphs,
                         build_task_resource_plan, partition_focus_targets, load)
from .dynamic_replay import plan
from ..kt_bridge import load_qdkt, initialize, snapshot
from .task_history import task_prefix
from .kc_baseline import kc_catalog_report
from ..api_config import api_policy


def regenerate(graph, mapping, items, state, original, policy,
               max_calls=12, max_questions=30, max_focus_kcs=6,
               focus_threshold=0.7, excluded_questions=()):
    # Local focus may change, but the locked evaluation targets do not.
    active=[k for k in original if k in state and state[k]<focus_threshold]
    if not active:
        return None,{"reason":"all_original_targets_above_threshold"}
    groups,_=partition_focus_targets(graph,active,max_focus_kcs,1)
    if not groups:
        return None,{"reason":"no_focus_group"}
    ws=Workspace(graph,mapping,items,groups[0],max_questions)
    # Exclude practiced questions from evidence search, not merely from final selection.
    excluded=set(map(str,excluded_questions))
    for kc in ws.by_kc:
        ws.by_kc[kc]=[q for q in ws.by_kc[kc] if q not in excluded]
    result=discover(ws,policy,max_calls)
    merged=merge_local_graphs([result],active)
    if not merged["tasks"]:
        return None,{"reason":"no_grounded_tasks","validation_errors":result.get("validation_errors",[])}
    resource_plan=build_task_resource_plan(merged,mapping,state)
    if not resource_plan["unique_questions"]:
        return None,{"reason":"no_new_usable_resources","focus":groups[0]}
    return {"graph":merged,"resource_plan":resource_plan,
            "evaluation_targets":list(original),
            "initial_target_kt":dict(state)},{"reason":"new_grounded_graph","focus":groups[0],
            "tasks":len(merged["tasks"]),"questions":resource_plan["unique_questions"],
            "construction_ids":result.get("construction_ids",[]),
            "validation_errors":result.get("validation_errors",[])}


def rollout(report,adapter,task,kc_graph,mapping,items,policy,
            budget=10,replan_every=2,max_regenerations=2,max_calls=12,
            max_questions=30,max_focus_kcs=6,focus_threshold=0.7,
            feedback_rule="threshold",seed=42,trigger="periodic",
            policy_mode="dynamic_task",kc_per_target=20):
    if policy_mode not in ("dynamic_task","kc_catalog"):
        raise ValueError("Unknown policy mode")
    if trigger not in ("periodic","exhaustion","hybrid"):
        raise ValueError("Unknown regeneration trigger")
    if feedback_rule not in ("threshold","bernoulli"):
        raise ValueError("Unknown feedback rule")
    if not 0.5<=focus_threshold<=1.0:
        raise ValueError("focus_threshold must be in [0.5,1.0]")
    rng=random.Random(seed)
    if budget<1 or replan_every<1 or max_regenerations<0:
        raise ValueError("Invalid budgets")
    if str(task.task_id)!=str(report["task_id"]):
        raise ValueError("Locked task mismatch")
    targets=list(report["evaluation_targets"])
    prefix=task_prefix(task,mapping)
    state=initialize(adapter,prefix,len(prefix))
    _,initial=snapshot(adapter,state)
    if any(k not in initial for k in targets):
        raise ValueError("Missing diagnostic target")
    eligible={str(q) for q in adapter.eligible}&{str(q) for q in adapter.mapping}
    catalog=kc_catalog_report(mapping,targets,eligible,initial,kc_per_target)
    current=(catalog if policy_mode=="kc_catalog" else report)
    if "resource_plan" not in current:
        graph_data=current.get("graph")
        if not isinstance(graph_data,dict) or "tasks" not in graph_data:
            raise ValueError("Report lacks resource_plan and graph.tasks; regenerate a complete report")
        current={**current,"resource_plan":build_task_resource_plan(graph_data,mapping,initial)}
    used=set()
    history=[]
    events=[]
    epoch_actions=[]
    epoch_feedback=[]
    generations=0
    attempted=0
    fallback_steps=0
    stop_reason="budget_reached"
    for step in range(budget):
        # Stop before any further Agent/API work once every locked goal reaches Ep threshold.
        _,now_state=snapshot(adapter,state)
        if all(float(now_state[k])>=0.5 for k in targets):
            stop_reason="all_targets_mastered"
            break
        if "resource_plan" not in current:
            raise ValueError(f"Missing resource_plan at step {step+1} for task {task.task_id}")
        remaining={str(item["question_id"]) for row in current["resource_plan"]["candidates"]
                   for item in row["resources"]} & (eligible-used)
        periodic=step>0 and step%replan_every==0
        exhausted=step>0 and not remaining
        should_regenerate=(trigger=="periodic" and periodic or
                           trigger=="exhaustion" and exhausted or
                           trigger=="hybrid" and (periodic or exhausted))
        if policy_mode=="dynamic_task" and should_regenerate and attempted<max_regenerations:
            _,now=snapshot(adapter,state)
            attempted+=1
            updated,event=regenerate(kc_graph,mapping,items,now,targets,policy,
                                      max_calls,max_questions,max_focus_kcs,
                                      focus_threshold,used)
            event["after_step"]=step
            event["trigger"]="exhaustion" if exhausted else "periodic"
            if updated is not None:
                current=updated
                epoch_actions=[]
                epoch_feedback=[]
                generations+=1
                event["accepted"]=True
            else:
                event["accepted"]=False
            events.append(event)
        # Each epoch has a separate action history, so old actions need not be
        # present in a newly generated graph.
        proposal=plan(current,epoch_feedback,budget=len(epoch_actions)+1,
                      replan_every=replan_every,mode=("kc_only" if policy_mode=="kc_catalog" else "dynamic_task"),
                      fixed_prefix=epoch_actions,
                      allowed_questions=(eligible-used)|set(epoch_actions))
        # The planner's prefix must stay eligible within its own epoch.
        # Previously executed epoch actions are allowed ONLY as locked prefix.
        # Re-evaluate with the current epoch's candidate set below.
        if len(proposal["steps"])<=len(epoch_actions):
            # Preserve a fixed-length budget without silently ending an arm at
            # eight steps. The fallback is shared by all arms and disclosed.
            catalog_proposal=plan(catalog,[],budget=1,mode="kc_only",
                                  allowed_questions=eligible-used)
            if not catalog_proposal["steps"]:
                raise RuntimeError("Insufficient eligible catalog questions for fixed budget")
            action=catalog_proposal["steps"][0]
            is_fallback=True
            fallback_steps+=1
        else:
            action=proposal["steps"][-1]
            is_fallback=False
        q=action["question_id"]
        if q in used:
            raise ValueError("Repeated action "+q)
        p,_=snapshot(adapter,state)
        prob=float(p[0,adapter.mapping[q]])
        response=int(prob>=0.5) if feedback_rule=="threshold" else int(rng.random()<prob)
        state=adapter.advance(state,q,response)
        _,after=snapshot(adapter,state)
        used.add(q)
        after_targets={k:float(after[k]) for k in targets}
        if not is_fallback:
            epoch_actions.append(q)
            epoch_feedback.append(after_targets)
        history.append({"step":step+1,"question_id":q,"task_id":action["task_id"],
                        "generation":generations,"catalog_fallback":is_fallback,
                        "predicted_probability":prob,
                        "simulated_response":response,
                        "target_state_after":after_targets})
    _,final=snapshot(adapter,state)
    def ep(values):
        return sum(float(values[k])>=0.5 for k in targets)/len(targets)
    return {"status":"online_agent_regeneration_qdkt_simulation",
            "task_id":str(task.task_id),"evaluation_targets":targets,
            "initial_ep":ep(initial),"final_ep":ep(final),
            "delta_ep":ep(final)-ep(initial),"steps_executed":len(history),
            "max_budget":budget,"stop_reason":stop_reason,
            "catalog_fallback_steps":fallback_steps,
            "feedback_rule":feedback_rule,"seed":seed,"trigger":trigger,
            "policy_mode":policy_mode,"candidate_source":current.get("candidate_source","agent_task_evidence"),
            "focus_threshold":focus_threshold,"attempted_regenerations":attempted,
            "initial_target_mean_probability":sum(initial[k] for k in targets)/len(targets),
            "final_target_mean_probability":sum(final[k] for k in targets)/len(targets),
            "history":history,"regeneration_events":events,
            "accepted_regenerations":generations,
            "limitations":["Simulated responses, not observed learning.",
                           "Agent regenerations use text-only question evidence.",
                           "No independent cognitive task validation.",
                           "Candidate pools vary by policy; this is a full-catalog KC retrieval control, not a matched-candidate structural ablation."]}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("report","processed","kt-root","lpr-root"):
        p.add_argument("--"+arg,type=Path,required=True)
    p.add_argument("--device",default="cuda")
    p.add_argument("--budget",type=int,default=10)
    p.add_argument("--replan-every",type=int,default=2)
    p.add_argument("--max-regenerations",type=int,default=2)
    p.add_argument("--max-calls",type=int,default=12)
    p.add_argument("--max-questions",type=int,default=30)
    p.add_argument("--max-focus-kcs",type=int,default=6)
    p.add_argument("--focus-threshold",type=float,default=0.7)
    p.add_argument("--feedback-rule",choices=("threshold","bernoulli"),default="threshold")
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--trigger",choices=("periodic","exhaustion","hybrid"),default="periodic")
    p.add_argument("--policy-mode",choices=("dynamic_task","kc_catalog"),default="dynamic_task")
    p.add_argument("--kc-per-target",type=int,default=20)
    p.add_argument("--out",type=Path)
    a=p.parse_args()
    report=json.loads(a.report.read_text(encoding="utf-8"))
    root=a.processed/"data"
    kc=root/"graph/ability_graph_v2/direct_node_relations_v1_4/kc/preprocessed_v1/kc_graph_preprocessed_v1.json"
    graph=load(kc)
    mapping=load(root/"questions/question_kc.json")
    items={}
    with (root/"questions/items.jsonl").open(encoding="utf-8-sig") as f:
        for line in f:
            row=json.loads(line)
            items[str(row["question_id"])]=row
    adapter=load_qdkt(a.lpr_root,a.kt_root,a.device)
    from src.environment.task_loader import load_tasks
    tasks=load_tasks(a.kt_root,a.lpr_root/"artifacts/tasks/v2_qdkt_window","lpr_valid")
    matches=[t for t in tasks if str(t.task_id)==str(report["task_id"])]
    if len(matches)!=1:
        raise ValueError("Expected exactly one locked task")
    result=rollout(report,adapter,matches[0],graph,mapping,items,api_policy(),
                   a.budget,a.replan_every,a.max_regenerations,a.max_calls,
                   a.max_questions,a.max_focus_kcs,a.focus_threshold,
                   a.feedback_rule,a.seed,a.trigger,a.policy_mode,a.kc_per_target)
    out=a.out or a.report.with_name(a.report.stem+"_regenerated_rollout.json")
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({"output":str(out),"final_ep":result["final_ep"],
                      "regenerations":result["accepted_regenerations"]},ensure_ascii=False))


if __name__=="__main__":
    main()
