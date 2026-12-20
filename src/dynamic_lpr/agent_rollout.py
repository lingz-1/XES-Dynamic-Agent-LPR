"""Agent-controlled graph construction and sequential decision loop."""
from dataclasses import dataclass
from .graph_agent import construct
from .selection import Selection
from .schema import Kind, Relation
from .agent import decide
from .kt_bridge import initialize, snapshot, eligible_questions, gains, raw_id
from .history import Interaction

def seed_graph(graph, goal):
    reached = set(goal.targets)
    retained = {n.id for n in graph.nodes}
    seed = []
    while reached != retained:
        before = len(reached)
        for e in graph.edges:
            if e.target in reached and e.source in retained - reached:
                seed.append(dict(anchor=e.target, relation=e.relation.value, ids=[e.source]))
                reached.add(e.source)
        if len(reached) == before:
            raise ValueError("Disconnected graph")
    return seed

@dataclass(frozen=True)
class AgentStep:
    graph: object
    graph_trace: tuple
    decision: object
    candidates: tuple
    probability: float
    simulated_response: int
    proxy_gain: float

def rollout_agent(index, adapter, goal, history, cutoff, target_kcs,
                  goal_policy, learner_policy, decision_policy,
                  metadata=None, max_nodes=200, max_calls=30, candidate_budget=50):
    if candidate_budget < 1 or not target_kcs or any(
        not adapter.probes.get(raw_id(k, "KC:")) for k in target_kcs):
        raise ValueError("Invalid candidate budget or diagnostic targets")
    prefix = [o for o in history if o.step < cutoff]
    state = initialize(adapter, prefix, cutoff)
    eligible = eligible_questions(adapter)
    goal_graph, goal_trace = construct(index, goal, goal_policy,
        max_nodes=max_nodes, max_calls=max_calls, metadata=metadata)
    previous = goal_graph
    tags = {}
    for e in index.edges:
        if e.relation == Relation.ASSESSES:
            tags.setdefault(e.source, set()).add(e.target)
    steps = []
    for t in range(goal.budget):
        p, kc = snapshot(adapter, state)
        graph, trace = construct(index, goal, learner_policy, prefix, cutoff+t, kc,
            max_nodes, max_calls, phase="learner", seed=seed_graph(previous, goal),
            metadata=metadata, task_context={
                "step": t, "remaining_budget": goal.budget-t,
                "candidate_budget": candidate_budget,
                "previous_decisions": [{"question": s.decision.question,
                    "rationale": s.decision.rationale,
                    "simulated_response": s.simulated_response} for s in steps]})
        candidates = tuple(sorted(n.id for n in graph.nodes
            if n.kind == Kind.QUESTION and n.id in eligible and any(
                e.source == n.id and e.relation in (Relation.ASSESSES, Relation.REQUIRES)
                for e in graph.edges)))
        if not candidates:
            raise ValueError("Agent graph contains no eligible resource")
        if len(candidates) > candidate_budget:
            raise ValueError("Agent must prune graph to candidate budget")
        selection = Selection(graph, candidates, "agent")
        scores = gains(adapter, state, p, target_kcs, candidates)
        decision = decide(selection, goal, scores, decision_policy)
        q = decision.question
        raw = raw_id(q, "Q:")
        probability = float(p[0, adapter.mapping[raw]])
        response = int(probability >= .5)
        state = adapter.advance(state, raw, response)
        steps.append(AgentStep(graph, tuple(trace), decision, candidates,
                               probability, response, scores[q]))
        prefix.append(Interaction(q, tuple(sorted(tags.get(q, ()))), bool(response), cutoff+t))
        previous = graph
    _, final_kc = snapshot(adapter, state)
    return goal_graph, goal_trace, steps, final_kc
