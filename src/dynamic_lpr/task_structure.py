"""Decision-layer tasks, not new domain facts or measured competencies."""
from dataclasses import dataclass
from .schema import Relation
from .needs import profile

@dataclass(frozen=True)
class LearningTask:
    id: str
    targets: tuple
    competencies: tuple
    purpose: str

def goal_tasks(index, targets, raw):
    targets=set(targets)
    covered=set()
    tasks=[]
    for i,t in enumerate(raw):
        ks=set(t["targets"])
        cs=set(t.get("competencies",[]))
        if not ks or not ks<=targets:
            raise ValueError("Invalid task targets: "+str(sorted(ks-targets)))
        for c in cs:
            if not any(e.relation==Relation.SUPPORTS and e.source in ks and e.target==c for e in index.incoming[c]) and c not in ks:
                raise ValueError("Unsupported competency "+c+" for "+str(sorted(ks)))
        covered.update(ks)
        tasks.append(LearningTask("T"+str(i+1),tuple(sorted(ks)),tuple(sorted(cs)),str(t.get("purpose",""))))
    if covered!=targets:
        raise ValueError("Uncovered targets: "+str(sorted(targets-covered)))
    return tuple(tasks)

def task_evidence(index,task,history,cutoff,kt):
    return {k:profile(index,k,history,cutoff,kt) for k in task.targets+task.competencies}

def activate(index,tasks,raw,history,cutoff,kt,eligible):
    """Validate structured needs and derive actions by intersection, never union."""
    by_id={t.id:t for t in tasks}
    eligible=set(eligible)
    result=[]
    for n in raw:
        t=by_id[n["task_id"]]
        kind=n["kind"]
        anchors=set(n["anchors"])
        priority=n["priority"]
        if type(priority) is not int or not 1<=priority<=3 or not anchors:
            raise ValueError("Invalid need priority or anchors")
        if kind=="knowledge_support":
            allowed=set(t.targets)|{e.source for k in t.targets for e in index.incoming[k] if e.relation==Relation.PREREQUISITE_OF}
            if not anchors<=allowed: raise ValueError(f"Task {t.id}: invalid knowledge anchors {sorted(anchors-allowed)}; allowed {sorted(allowed)}")
            qs={e.source for k in anchors for e in index.incoming[k] if e.relation==Relation.ASSESSES}
        elif kind in ("cognitive_practice","diagnosis"):
            if not anchors<=set(t.competencies): raise ValueError(f"Task {t.id}: invalid cognitive anchors {sorted(anchors-set(t.competencies))}; allowed {list(t.competencies)}")
            knowledge={e.source for k in t.targets for e in index.incoming[k] if e.relation==Relation.ASSESSES}
            cognitive={e.source for k in anchors for e in index.incoming[k] if e.relation==Relation.REQUIRES}
            qs=knowledge&cognitive
        else: raise ValueError("Unknown need kind")
        evidence={k:profile(index,k,history,cutoff,kt) for k in sorted(anchors)}
        result.append({"task_id":t.id,"kind":kind,"anchors":sorted(anchors),"priority":priority,
                       "evidence":evidence,"candidate_questions":sorted(qs&eligible),
                       "rationale":str(n.get("rationale",""))})
    if not result: raise ValueError("No active learning needs")
    return sorted(result,key=lambda n:-n["priority"])
