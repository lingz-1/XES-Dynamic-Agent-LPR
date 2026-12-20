"""Task-first agent audit; domain graph facts remain immutable."""
from .schema import Kind, Relation
from .subgraph import TaskGraph
from .task_structure import goal_tasks, activate, task_evidence
from .task_evidence import conditioned, rank_resources

def construct_tasks(index,goal,policy,metadata,max_calls=4):
    targets=set(goal.targets)
    if any(index.nodes[k].kind!=Kind.KC for k in targets):
        raise ValueError("Task-first protocol requires KC targets")
    links={k:sorted({e.target for e in index.edges if e.source==k and e.relation==Relation.SUPPORTS}) for k in sorted(targets)}
    ids=targets|{c for cs in links.values() for c in cs}
    context={"targets":sorted(targets),"legal_competencies":links,
             "metadata":{k:metadata.get(k,{}) for k in sorted(ids)}}
    trace=[]
    for _ in range(max_calls):
        raw=policy.request("Return JSON tasks: array of objects targets, competencies, purpose. Cover every target. Each competency must be directly supported by at least one target in its task, not every target. Group complementary knowledge and cognitive requirements when they serve a coherent educational task. Explain each knowledge contribution in purpose; do not claim unsupported relations. Use empty competencies for knowledge-only tasks. Never invent IDs.",context)
        trace.append(raw)
        try:
            tasks=goal_tasks(index,targets,raw["tasks"])
            for t in tasks:
                if any(c not in ids-targets for c in t.competencies):
                    raise ValueError("Unknown competency")
            trace.append({"grounded_tasks":[{"task_id":t.id,"support_links":[[k,c] for k in t.targets for c in t.competencies if c in links[k]]} for t in tasks]})
            return tasks,trace
        except (ValueError,KeyError,TypeError) as exc:
            context["validation_error"]=str(exc)
            context["previous"]=raw
    raise ValueError("Goal task validation failed: "+str(context.get("validation_error")))

def construct_needs(index,tasks,policy,history,cutoff,kt,eligible,metadata,max_calls=4,probabilities=None):
    from dataclasses import asdict
    context={"tasks":[asdict(t) for t in tasks],"evidence":{},"allowed_anchors":{}}
    for t in tasks:
        context["allowed_anchors"][t.id]={"knowledge_support":sorted(set(t.targets)|{e.source for k in t.targets for e in index.incoming[k] if e.relation==Relation.PREREQUISITE_OF}),"cognitive_practice":list(t.competencies),"diagnosis":list(t.competencies)}
    for t in tasks:
        ev=task_evidence(index,t,history,cutoff,kt)
        for k in t.targets:
            for e in index.incoming[k]:
                if e.relation==Relation.PREREQUISITE_OF:
                    from .needs import profile
                    ev[e.source]=profile(index,e.source,history,cutoff,kt)
        context["evidence"][t.id]=ev
        context.setdefault("conditioned_evidence",{})[t.id]=conditioned(index,t,history,cutoff)
    ids={k for ev in context["evidence"].values() for k in ev}
    context["names"]={k:metadata.get(k,{}).get("name",k) for k in ids}
    trace=[]
    for _ in range(max_calls):
        raw=policy.request("Return JSON needs: array of task_id, kind, anchors, priority (integer 1-3, 3 highest), rationale. Kinds: knowledge_support (target or listed prerequisite KC), cognitive_practice (task competency with observed difficulty), diagnosis (task competency with insufficient or conflicting evidence). Do not infer competency mastery. KT is a knowledge proxy. Activate only justified needs; distinguish missing evidence from low performance. At least one need is required. For each need use ONLY allowed_anchors[task_id][kind]. Never use a competency from another task or a KC as a cognitive anchor. If validation_error exists, correct the indicated task or omit that invalid need.",context)
        trace.append(raw)
        try:
            needs=activate(index,tasks,raw["needs"],history,cutoff,kt,eligible)
            if not any(n["candidate_questions"] for n in needs):
                raise ValueError("No eligible resources for active needs")
            for n in needs:
                n["candidate_questions"]=rank_resources(index,n,history,cutoff,probabilities or {})
            return needs,trace
        except (ValueError,KeyError,TypeError) as exc:
            context["validation_error"]=str(exc)
            context["previous"]=raw
    error=ValueError("Learner need validation failed: "+str(context.get("validation_error")))
    error.agent_trace=trace
    raise error

def materialize(index,tasks,needs,history=(),cutoff=0,max_nodes=200,max_questions=50):
    keep={k for t in tasks for k in t.targets+t.competencies}
    keep.update(k for n in needs for k in n["anchors"])
    if len(keep)>=max_nodes: raise ValueError("Task anchors exceed node budget")
    buckets=[list(n["candidate_questions"]) for n in needs]
    chosen=set()
    limit=min(max_questions,max_nodes-len(keep))
    while len(chosen)<limit and any(buckets):
        for bucket in buckets:
            while bucket and bucket[0] in chosen: bucket.pop(0)
            if bucket and len(chosen)<limit: chosen.add(bucket.pop(0))
    keep.update(chosen)
    edges=tuple(e for e in index.edges if e.source in keep and e.target in keep)
    evidence=tuple(o for o in history if o.step<cutoff and (o.question in chosen or set(o.kcs)&keep))
    return TaskGraph(tuple(index.nodes[k] for k in sorted(keep)),edges,evidence)
