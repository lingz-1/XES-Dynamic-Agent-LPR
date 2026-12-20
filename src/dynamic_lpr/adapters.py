"""Read-only adapters for the existing XES graph exports."""
import json
import hashlib
from pathlib import Path
from .schema import Node, Edge, Kind, Relation
from .subgraph import GraphIndex

def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))

def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def load_xes_graph(graph_path, question_kc_path, items_path):
    graph = load(graph_path)
    if graph["schema"] != "kc-merged-preprocessed-v1":
        raise ValueError("Unexpected KC graph schema")
    nodes = [Node(n["id"], Kind.KC) for n in graph["nodes"]]
    edges = [Edge(e["source_id"], e["target_id"], Relation(e["relation"]),
                  str(e.get("status", "candidate_unverified")))
             for e in graph["edges"]]
    mapping = load(question_kc_path)
    sources = {}
    with Path(items_path).open(encoding="utf-8-sig") as f:
        for line in f:
            item = json.loads(line)
            key = str(item["question_id"])
            if key in sources:
                raise ValueError("Duplicate item " + key)
            sources[key] = item["kc_mapping_source"]
    for q, kcs in mapping.items():
        qid = "Q:" + str(q)
        nodes.append(Node(qid, Kind.QUESTION))
        for kc in sorted(set(map(str, kcs))):
            edges.append(Edge(qid, "KC:" + kc, Relation.ASSESSES, sources[str(q)]))
    return GraphIndex(nodes, edges)

def audit(graph_path, question_kc_path, items_path):
    from collections import Counter
    index = load_xes_graph(graph_path, question_kc_path, items_path)
    return {"nodes": dict(Counter(n.kind.value for n in index.nodes.values())),
            "relations": dict(Counter(e.relation.value for e in index.edges)),
            "assessment_sources": dict(Counter(e.provenance for e in index.edges
                                               if e.relation == Relation.ASSESSES)),
            "sha256": {str(p): digest(p) for p in
                       (graph_path, question_kc_path, items_path)}}
