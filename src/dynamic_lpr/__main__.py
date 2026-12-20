import argparse
import json
from pathlib import Path
from .adapters import audit

def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["audit"])
    p.add_argument("--processed", type=Path, default=Path("../processed"))
    p.add_argument("--graph", type=Path)
    args = p.parse_args()
    root = args.processed / "data"
    graph = args.graph or root / "graph/ability_graph_v2/direct_node_relations_v1_4/kc/preprocessed_v1/kc_graph_preprocessed_v1.json"
    print(json.dumps(audit(graph, root / "questions/question_kc.json",
                           root / "questions/items.jsonl"), indent=2))

if __name__ == "__main__":
    main()
