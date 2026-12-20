from collections import defaultdict
from dataclasses import dataclass
from .schema import Node, Edge, Relation, Kind, Goal, Observation

@dataclass(frozen=True)
class TaskGraph:
    nodes: tuple[Node, ...]
    edges: tuple[Edge, ...]
    evidence: tuple[Observation, ...]

class GraphIndex:
    def __init__(self, nodes, edges):
        self.nodes = {}
        for n in nodes:
            if n.id in self.nodes:
                raise ValueError("Duplicate node: " + n.id)
            self.nodes[n.id] = n
        self.edges = tuple(edges)
        self.incoming = defaultdict(list)
        for e in self.edges:
            if e.source not in self.nodes or e.target not in self.nodes:
                raise ValueError("Unknown edge endpoint")
            self.incoming[e.target].append(e)

    def build(self, goal: Goal, history=(), cutoff=None):
        # Prototype: target-conditioned closure, not a learned diagnosis.
        keep = set(goal.targets)
        if not keep <= self.nodes.keys():
            raise ValueError("Unknown goal")
        stack = sorted(keep)
        while stack:
            target = stack.pop()
            for e in self.incoming[target]:
                if e.relation in (Relation.PREREQUISITE_OF, Relation.SUPPORTS):
                    if e.source not in keep:
                        keep.add(e.source)
                        stack.append(e.source)
        for target in tuple(keep):
            for e in self.incoming[target]:
                if e.relation in (Relation.ASSESSES, Relation.REQUIRES):
                    if self.nodes[e.source].kind == Kind.QUESTION:
                        keep.add(e.source)
        return TaskGraph(
            tuple(self.nodes[k] for k in sorted(keep)),
            tuple(e for e in self.edges if e.source in keep and e.target in keep),
            tuple(o for o in history if o.question in keep and
                  (cutoff is None or o.step < cutoff)),
        )
