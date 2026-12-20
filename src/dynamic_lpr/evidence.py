"""Nonexclusive task evidence summaries; not latent mastery estimates."""
from collections import defaultdict
from dataclasses import dataclass
from .schema import Relation

@dataclass(frozen=True)
class Evidence:
    count: int
    errors: int
    shared_count: int
    shared_errors: int

def summarize(index, history, cutoff, targets):
    requirements = defaultdict(set)
    for e in index.edges:
        if e.relation == Relation.REQUIRES and e.provenance == "direct_task_evidence:supports":
            requirements[e.source].add(e.target)
    counts = {c: [0, 0, 0, 0] for c in targets}
    for o in history:
        if o.step >= cutoff:
            continue
        labels = requirements[o.question]
        for c in labels & counts.keys():
            v = counts[c]
            v[0] += 1
            v[1] += int(not o.correct)
            if len(labels) > 1:
                v[2] += 1
                v[3] += int(not o.correct)
    return {c: Evidence(*v) for c, v in counts.items()}
