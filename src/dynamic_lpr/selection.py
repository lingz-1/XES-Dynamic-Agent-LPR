"""Matched-budget candidate selection for controlled graph experiments."""
from collections import defaultdict
from dataclasses import dataclass
from .schema import Kind, Relation
from .subgraph import TaskGraph

@dataclass(frozen=True)
class Selection:
    graph: TaskGraph
    candidates: tuple[str, ...]
    mode: str

def select(index, goal, history, cutoff, budget, eligible, mode="dynamic", kt=None):
    if mode not in ("kc_only", "fixed", "dynamic") or budget < 1:
        raise ValueError("Invalid mode or budget")
    prefix = tuple(o for o in history if o.step < cutoff)
    base = index.build(goal, prefix, cutoff)
    targets = set(goal.targets)
    eligible = set(eligible)
    kcs = {n.id for n in base.nodes if n.kind == Kind.KC}
    tags, direct = defaultdict(set), defaultdict(set)
    for e in base.edges:
        if e.relation == Relation.ASSESSES:
            tags[e.source].add(e.target)
        elif e.relation == Relation.REQUIRES and e.provenance == "direct_task_evidence:supports":
            direct[e.source].add(e.target)
    counts = defaultdict(lambda: [0, 0])
    task_counts = defaultdict(lambda: [0, 0])
    for o in prefix:
        for k in set(o.kcs):
            counts[k][0] += 1
            counts[k][1] += int(not o.correct)
        for c in direct[o.question]:
            task_counts[c][0] += 1
            task_counts[c][1] += int(not o.correct)
    def risk(k):
        n, e = counts[k]
        r = (e + 1) / (n + 2)
        if kt is not None and k in kt:
            p = float(kt[k])
            if not 0 <= p <= 1:
                raise ValueError("Invalid KT probability")
            r = (r + 1 - p) / 2
        return r
    def score(q):
        ks = tags[q] & kcs
        ds = direct[q] & targets
        kr = sum(risk(k) for k in ks) / len(ks) if ks else 0.5
        if mode == "kc_only":
            return kr
        if mode == "fixed":
            return float(bool(ds))
        # Heuristic prototype: direct evidence modifies priority, not mastery.
        cr = sum((task_counts[c][1]+1)/(task_counts[c][0]+2)
                 for c in ds)/len(ds) if ds else 0
        return kr + cr
    pool = {q for q in eligible if tags[q] & kcs or
            (mode != "kc_only" and direct[q] & targets)}
    candidates = tuple(sorted(pool, key=lambda q: (-score(q), q))[:budget])
    keep = targets | set(candidates)
    for q in candidates:
        keep.update(tags[q] & kcs)
    # Candidate prerequisites retained as context, not mandatory constraints.
    changed = True
    while changed:
        old = len(keep)
        for e in base.edges:
            if e.target in keep and e.relation == Relation.PREREQUISITE_OF:
                keep.add(e.source)
        changed = len(keep) != old
    graph = TaskGraph(tuple(n for n in base.nodes if n.id in keep),
                      tuple(e for e in base.edges if e.source in keep and e.target in keep),
                      tuple(o for o in prefix if o.question in keep))
    return Selection(graph, candidates, mode)
