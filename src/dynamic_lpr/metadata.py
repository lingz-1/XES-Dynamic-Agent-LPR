"""Read semantic descriptions without modifying the frozen graph."""
from .competency import rows
from .adapters import load

def load_metadata(kc_path, competency_dir):
    from pathlib import Path
    result = {}
    for n in load(kc_path)["nodes"]:
        result[n["id"]] = {k:n[k] for k in ("name","path") if k in n}
    for n in rows(Path(competency_dir)/"graph_nodes_v0.3.jsonl"):
        if n["type"] == "Ability":
            result[n["id"]] = {k:n[k] for k in ("name","definition","task_requirements",
                "observable_performance","exclusion_boundary") if k in n}
    return result
