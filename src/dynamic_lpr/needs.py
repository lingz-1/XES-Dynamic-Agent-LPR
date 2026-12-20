"""Descriptive evidence for task-conditioned graph construction."""
from .schema import Kind, Relation

def profile(index, node, history, cutoff, kt=None):
    kind = index.nodes[node].kind
    prefix = [o for o in history if o.step < cutoff]
    if kind == Kind.KC:
        records = [o for o in prefix if node in getattr(o, "kcs", ())]
        return {"kind": "knowledge", "count": len(records),
                "errors": sum(not o.correct for o in records),
                "kt_proxy": (kt or {}).get(node)}
    if kind != Kind.COMPETENCY:
        raise ValueError("Expected knowledge or competency node")
    direct = {}
    for e in index.edges:
        if e.relation == Relation.REQUIRES and e.provenance == "direct_task_evidence:supports":
            direct.setdefault(e.source, set()).add(e.target)
    groups = {"exclusive": [], "shared": []}
    for o in prefix:
        targets = direct.get(o.question, set())
        if node in targets:
            groups["exclusive" if len(targets)==1 else "shared"].append(o)
    supports = sorted({e.source for e in index.incoming[node]
                       if e.relation == Relation.SUPPORTS and index.nodes[e.source].kind == Kind.KC})
    return {"kind": "cognitive_task", "groups": {
        k: {"count": len(v), "errors": sum(not o.correct for o in v),
            "distinct_questions": len({o.question for o in v})}
        for k,v in groups.items()}, "supporting_knowledge": supports,
        "interpretation": "Descriptive task evidence; exclusive means exclusive among annotated competencies, not isolated cognitive measurement."}
