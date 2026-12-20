"""Descriptive local evidence; no inferred competency mastery."""
from collections import defaultdict
from dataclasses import dataclass
from .schema import Relation

@dataclass(frozen=True)
class EvidenceSummary:
    count: int
    correct: int

    @property
    def accuracy(self):
        return self.correct / self.count if self.count else None

def summarize_kc(index, history, cutoff):
    tags = defaultdict(set)
    for e in index.edges:
        if e.relation == Relation.ASSESSES and e.provenance == "official_question_level_sequence":
            tags[e.source].add(e.target)
    counts = defaultdict(lambda: [0, 0])
    for o in history:
        if o.step >= cutoff:
            continue
        for k in tags[o.question]:
            counts[k][0] += 1
            counts[k][1] += int(o.correct)
    return {k: EvidenceSummary(*v) for k, v in counts.items()}
