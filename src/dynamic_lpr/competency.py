"""Import direct task evidence separately from KC-level associations."""
import json
from pathlib import Path
from .schema import Node, Edge, Kind, Relation
from .subgraph import GraphIndex

def rows(path):
    with Path(path).open(encoding="utf-8-sig") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)

def attach_competencies(index, directory):
    directory = Path(directory)
    nodes = list(index.nodes.values())
    edges = list(index.edges)
    for n in rows(directory / "graph_nodes_v0.3.jsonl"):
        if n["type"] == "Ability":
            nodes.append(Node(n["id"], Kind.COMPETENCY))
    for e in rows(directory / "graph_edges_full_v0.3.jsonl"):
        relation = e["relation"]
        if relation == "TASK_EVIDENCE_FOR" and e["grade"] in ("high", "medium"):
            edges.append(Edge(e["source"], e["target"], Relation.SUPPORTS,
                              "kc_task_evidence:" + e["grade"]))
        elif relation == "REQUIRES_ABILITY_EVIDENCE":
            if e['judgment'] not in ('supports', 'possible'):
                raise ValueError('Unknown evidence judgment')
            if e['judgment'] == 'supports':
                edges.append(Edge(e['source'], e['target'], Relation.REQUIRES,
                                  'direct_task_evidence:supports'))
    return GraphIndex(nodes, edges)

def direct_evidence(directory):
    # Keep the original judgment and evidence text for later explicit policy.
    for e in rows(Path(directory) / "graph_edges_full_v0.3.jsonl"):
        if e["relation"] == "REQUIRES_ABILITY_EVIDENCE":
            yield e
