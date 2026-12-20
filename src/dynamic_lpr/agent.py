"""Schema-constrained decision interface with pluggable reasoning policy."""
from dataclasses import dataclass
from .schema import Relation

@dataclass(frozen=True)
class Decision:
    question: str
    activity: str
    evidence: tuple[tuple[str, str, str], ...]
    rationale: str

def context(selection, goal, scores, retrieval=None):
    if set(scores) != set(selection.candidates):
        raise ValueError("Scores must match candidates")
    history = selection.graph.evidence if retrieval is None else retrieval.evidence
    return {"queries": [] if retrieval is None else [{"target": q.target, "route": q.route} for q in retrieval.queries],
            "missing_evidence": [] if retrieval is None else [{"target": q.target, "route": q.route} for q in retrieval.missing],
            "targets": list(goal.targets), "candidates": list(selection.candidates),
            "edges": [{"source": e.source, "target": e.target,
                       "relation": e.relation.value, "provenance": e.provenance}
                      for e in selection.graph.edges],
            "history": [{"question": o.question, "correct": o.correct, "step": o.step}
                        for o in history],
            "proxy_gains": dict(scores),
            "allowed_activity": ["practice"],
            "instruction": "Select one candidate. Cite existing edges only. "
                           "Task evidence is not causal learning gain. "
                           "Candidate prerequisites are not mandatory constraints."}

def validate(decision, selection):
    if decision.question not in selection.candidates:
        raise ValueError("Question outside candidate pool")
    if decision.activity != "practice":
        raise ValueError("Unsupported activity")
    known = {(e.source, e.relation.value, e.target) for e in selection.graph.edges}
    if not decision.evidence or any(tuple(e) not in known for e in decision.evidence):
        raise ValueError("Missing or fabricated evidence")
    if not any(e[0] == decision.question and e[1] in
               (Relation.ASSESSES.value, Relation.REQUIRES.value) for e in decision.evidence):
        raise ValueError("No evidence connecting selected question")
    return decision

def reference_policy(ctx):
    q = min(ctx["candidates"], key=lambda q: (-ctx["proxy_gains"][q], q))
    evidence = tuple((e["source"], e["relation"], e["target"])
                     for e in ctx["edges"] if e["source"] == q and
                     e["relation"] in ("ASSESSES", "REQUIRES"))
    return Decision(q, "practice", evidence, "Highest simulated proxy gain")

def decide(selection, goal, scores, policy=reference_policy, retrieval=None):
    return validate(policy(context(selection, goal, scores, retrieval)), selection)
