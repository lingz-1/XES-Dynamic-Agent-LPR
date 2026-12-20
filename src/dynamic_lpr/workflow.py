"""Task-conditioned retrieval workflow; policies may be replaced by an Agent."""
from dataclasses import dataclass
from .schema import Kind, Relation
from .selection import select

# Relation semantics shared by retrieval and planning.
ROUTES = {
    "knowledge": (Relation.ASSESSES, Relation.PREREQUISITE_OF),
    "competency": (Relation.SUPPORTS, Relation.REQUIRES),
}
@dataclass(frozen=True)
class Query:
    target: str
    route: str

@dataclass(frozen=True)
class Retrieval:
    queries: tuple[Query, ...]
    evidence: tuple
    missing: tuple[Query, ...]
    selection: object

def decompose(index, goal):
    queries = []
    for target in goal.targets:
        kind = index.nodes[target].kind
        if kind == Kind.COMPETENCY:
            queries.append(Query(target, "competency"))
        elif kind == Kind.KC:
            queries.append(Query(target, "knowledge"))
        else:
            raise ValueError("Unsupported learning target")
    return tuple(queries)

def retrieve(index, goal, history, cutoff, budget, eligible, mode="dynamic", kt=None,
             decomposition=decompose):
    queries = tuple(decomposition(index, goal))
    if not queries or {q.target for q in queries} != set(goal.targets):
        raise ValueError("Queries must cover exactly the external targets")
    for q in queries:
        if q.route not in ROUTES or q not in decompose(index, goal):
            raise ValueError("Query violates educational schema")
    selection = select(index, goal, history, cutoff, budget, eligible, mode, kt)
    # Preserve historical evidence from the broader task graph, not just
    # the questions selected for the next action.
    base = index.build(goal, history, cutoff)
    evidence = tuple(o for o in base.evidence if o.step < cutoff)
    missing = tuple(q for q in queries if not any(
        e.target == q.target and e.relation in ROUTES[q.route]
        for e in selection.graph.edges))
    return Retrieval(queries, evidence, missing, selection)
