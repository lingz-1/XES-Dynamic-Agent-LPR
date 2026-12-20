"""Student-conditioned prioritization inside a target-related graph."""
from collections import defaultdict
from dataclasses import dataclass
from .schema import Kind, Relation
from .subgraph import TaskGraph

@dataclass(frozen=True)
class DecisionGraph:
    graph: TaskGraph
    priorities: tuple[tuple[str, float], ...]
    active_kcs: tuple[str, ...]

def build_dynamic(index, goal, history, cutoff, max_kcs=10, kt=None):
    if max_kcs < 1:
        raise ValueError("Positive KC budget required")
    prefix = tuple(o for o in history if o.step < cutoff)
    base = index.build(goal, prefix, cutoff)
    counts = defaultdict(lambda: [0, 0])
    for o in prefix:
        for k in set(o.kcs):
            counts[k][0] += 1
            counts[k][1] += int(o.correct)
    priorities = {}
    for n in base.nodes:
        if n.kind != Kind.KC:
            continue
        total, correct = counts[n.id]
        # Smoothed descriptive failure rate; unknown evidence is not zero mastery.
        risk = (total - correct + 1) / (total + 2)
        if kt is not None and n.id in kt:
            p = float(kt[n.id])
            if not 0 <= p <= 1:
                raise ValueError("Invalid KT probability")
            risk = (risk + 1 - p) / 2
        priorities[n.id] = risk
    ranked = sorted(priorities, key=lambda k: (-priorities[k], k))
    mandatory = set(goal.targets) & priorities.keys()
    active = mandatory | set([k for k in ranked if k not in mandatory][:max(0, max_kcs-len(mandatory))])
    keep = set(goal.targets) | active
    for e in base.edges:
        if e.target in active and e.relation == Relation.ASSESSES:
            keep.add(e.source)
    graph = TaskGraph(tuple(n for n in base.nodes if n.id in keep),
                      tuple(e for e in base.edges if e.source in keep and e.target in keep),
                      tuple(o for o in prefix if o.question in keep))
    return DecisionGraph(graph, tuple((k, priorities[k]) for k in ranked), tuple(sorted(active)))
