"""Goal graph then learner graph, with validated expansion replay."""
from .graph_agent import construct

def build_graphs(index, goal, goal_policy, learner_policy, history, cutoff,
                 kt=None, max_nodes=200, max_calls=30, metadata=None):
    goal_graph, goal_trace = construct(index, goal, goal_policy,
                                      max_nodes=max_nodes,max_calls=max_calls,metadata=metadata)
    # Reconstruct only retained nodes; pruned expansions must not leak.
    retained = {n.id for n in goal_graph.nodes}
    seed = []
    reached = set(goal.targets)
    while reached != retained:
        progress = False
        for e in goal_graph.edges:
            if e.target in reached and e.source in retained-reached:
                seed.append({"anchor":e.target,"relation":e.relation.value,"ids":[e.source]})
                reached.add(e.source)
                progress = True
        if not progress:
            raise ValueError("Disconnected goal graph")
    learner_graph, learner_trace = construct(index, goal, learner_policy, history,
        cutoff, kt, max_nodes, max_calls, phase="learner", seed=seed, metadata=metadata)
    return goal_graph, learner_graph, {"goal":goal_trace,"learner":learner_trace}
