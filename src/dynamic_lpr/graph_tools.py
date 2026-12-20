"""Bounded graph workspace: policy chooses expansions; tools enforce provenance."""
from .schema import Kind, Relation
from .subgraph import TaskGraph
from .needs import profile

class Workspace:
    def __init__(self, index, goal, history=(), cutoff=0, max_nodes=200, metadata=None, kt=None):
        self.index = index
        self.targets = set(goal.targets)
        if not self.targets <= index.nodes.keys() or len(self.targets) > max_nodes:
            raise ValueError("Invalid goal or node budget")
        self.keep = set(self.targets)
        self.history = tuple(o for o in history if o.step < cutoff)
        self.max_nodes = max_nodes
        self.metadata = metadata or {}
        self.kt = kt or {}
        self.cutoff = cutoff

    def neighbors(self, anchor, relation, offset=0, limit=30):
        if anchor not in self.keep or not 1 <= limit <= 100 or offset < 0:
            raise ValueError("Invalid query")
        relation = Relation(relation)
        edges = sorted((e for e in self.index.incoming[anchor] if e.relation == relation),
                       key=lambda e: (e.source, e.provenance))
        return [{"id": e.source, "kind": self.index.nodes[e.source].kind.value,
                 "relation": e.relation.value, "provenance": e.provenance,
                 "metadata": self.metadata.get(e.source, {})}
                for e in edges[offset:offset+limit]]

    def expand(self, anchor, relation, ids):
        if anchor not in self.keep:
            raise ValueError("Anchor not in workspace")
        relation = Relation(relation)
        allowed = {e.source for e in self.index.incoming[anchor] if e.relation == relation}
        ids = set(ids)
        if not ids <= allowed or len(self.keep | ids) > self.max_nodes:
            raise ValueError("Invalid expansion or node budget exceeded")
        self.keep.update(ids)

    def prune(self, ids):
        proposed = self.keep - set(ids)
        if not self.targets <= proposed:
            raise ValueError("Cannot remove goal")
        # Every retained node must remain connected to a goal via incoming edges.
        reachable = set(self.targets)
        stack = list(reachable)
        while stack:
            for e in self.index.incoming[stack.pop()]:
                if e.source in proposed and e.source not in reachable:
                    reachable.add(e.source)
                    stack.append(e.source)
        if reachable != proposed:
            raise ValueError("Pruning disconnects evidence")
        self.keep = proposed

    def describe(self, node):
        if node not in self.keep:
            raise ValueError("Unknown workspace node")
        return {"id": node, "kind": self.index.nodes[node].kind.value,
                "metadata": self.metadata.get(node, {})}

    def evidence(self, node, offset=0, limit=30):
        if node not in self.keep:
            raise ValueError("Unknown workspace node")
        qs = {e.source for e in self.index.incoming[node]
              if e.relation in (Relation.ASSESSES, Relation.REQUIRES)}
        if offset < 0 or not 1 <= limit <= 100:
            raise ValueError("Invalid evidence page")
        records = [o for o in self.history if
                   (node in getattr(o, "kcs", ()) if self.index.nodes[node].kind == Kind.KC
                    else o.question in qs)]
        return {"count": len(records), "errors": sum(not o.correct for o in records),
                "records": [{"question": o.question, "correct": o.correct, "step": o.step}
                            for o in records[offset:offset+limit]]}

    def diagnose(self, node):
        if node not in self.keep:
            raise ValueError("Unknown workspace node")
        return profile(self.index, node, self.history, self.cutoff, self.kt)

    def graph(self):
        return TaskGraph(tuple(self.index.nodes[k] for k in sorted(self.keep)),
                         tuple(e for e in self.index.edges if e.source in self.keep and e.target in self.keep),
                         tuple(o for o in self.history if o.question in self.keep))
