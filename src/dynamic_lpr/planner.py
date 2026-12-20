"""Deterministic closed-loop reference planner, not an LLM agent."""
from dataclasses import dataclass
from .selection import select
from .kt_bridge import initialize, snapshot, eligible_questions, gains, raw_id
from .history import Interaction

@dataclass(frozen=True)
class Step:
    question: str
    probability: float
    simulated_response: int
    predicted_gain: float
    candidates: tuple[str, ...]

def rollout(index, adapter, goal, history, cutoff, target_kcs, candidate_budget=50,
            mode="dynamic"):
    if not target_kcs or any(not adapter.probes.get(raw_id(k, "KC:")) for k in target_kcs):
        raise ValueError("Targets require frozen diagnostic probes")
    prefix = [o for o in history if o.step < cutoff]
    state = initialize(adapter, prefix, cutoff)
    eligible = eligible_questions(adapter)
    tags = {}
    from .schema import Relation
    for e in index.edges:
        if e.relation == Relation.ASSESSES:
            tags.setdefault(e.source, set()).add(e.target)
    trace = []
    for step in range(goal.budget):
        p, kc = snapshot(adapter, state)
        selected = select(index, goal, prefix, cutoff+step, candidate_budget,
                          eligible, mode, kc)
        if not selected.candidates:
            break
        scores = gains(adapter, state, p, target_kcs, selected.candidates)
        q = min(scores, key=lambda x: (-scores[x], x))
        raw = raw_id(q, "Q:")
        probability = float(p[0, adapter.mapping[raw]])
        response = int(probability >= .5)
        state = adapter.advance(state, raw, response)
        trace.append(Step(q, probability, response, scores[q], selected.candidates))
        prefix.append(Interaction(q, tuple(sorted(tags.get(q, ()))), bool(response), cutoff+step))
    _, final_kc = snapshot(adapter, state)
    return trace, final_kc
