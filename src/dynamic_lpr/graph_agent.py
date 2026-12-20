"""Policy-driven graph construction, separated from deterministic baselines."""
from .graph_tools import Workspace

def construct(index, goal, policy, history=(), cutoff=0, kt=None,
              max_nodes=200, max_calls=30, phase="goal", seed=None, metadata=None, task_context=None):
    if phase not in ("goal", "learner") or max_calls < 1:
        raise ValueError("Invalid phase or call budget")
    ws = Workspace(index, goal, history if phase == "learner" else (), cutoff, max_nodes, metadata, kt if phase == "learner" else None)
    if seed is not None:
        # Replay validated expansions rather than accepting arbitrary node IDs.
        for args in seed:
            ws.expand(**args)
    trace = []
    for _ in range(max_calls):
        ctx = {"task_context": task_context or {}, "phase": phase, "targets": sorted(ws.targets),
               "nodes": sorted(ws.keep), "target_metadata": [ws.describe(k) for k in sorted(ws.targets)], "trace": list(trace),
               "kt": {k: v for k, v in (kt or {}).items() if k in ws.keep}
                     if phase == "learner" else {}}
        command = policy(ctx)
        op = command["op"]
        args = command.get("args", {})
        if op == "finish":
            return ws.graph(), trace
        if op not in ("neighbors", "expand", "prune", "evidence", "describe", "diagnose"):
            raise ValueError("Unsupported tool")
        if phase == "goal" and op in ("evidence", "diagnose"):
            raise ValueError("Learner evidence unavailable in goal phase")
        try:
            result = getattr(ws, op)(**args)
        except (ValueError, TypeError, KeyError) as exc:
            result = {"error": str(exc)}
        trace.append({"op": op, "args": args, "result": result})
    raise RuntimeError("Graph policy exhausted call budget without finishing")
