"""Episode-scoped graph refresh; exact-state caching avoids stale evidence."""
from collections import OrderedDict
from .graph_agent import construct
from .agent_rollout import seed_graph

class AgentRefresh:
    def __init__(self, index, goal, goal_policy, learner_policy, metadata=None,
                 max_nodes=200, max_calls=30, candidate_budget=50, cache_size=128):
        if cache_size < 0:
            raise ValueError("Invalid cache size")
        self.index, self.goal = index, goal
        self.policy, self.metadata = learner_policy, metadata
        self.max_nodes, self.max_calls = max_nodes, max_calls
        self.candidate_budget, self.cache_size = candidate_budget, cache_size
        self.cache = OrderedDict()
        self.hits = self.misses = 0
        self.goal_graph, self.goal_trace = construct(index, goal, goal_policy,
            max_nodes=max_nodes, max_calls=max_calls, metadata=metadata)

    def __call__(self, previous, history, cutoff, kc, remaining):
        base = previous if previous is not None else self.goal_graph
        key = (tuple(sorted(n.id for n in base.nodes)),
               tuple((o.question, tuple(getattr(o,"kcs",())), o.correct, o.step)
                     for o in history if o.step < cutoff),
               cutoff, tuple(sorted(kc.items())), remaining)
        if key in self.cache:
            self.hits += 1
            self.cache.move_to_end(key)
            return self.cache[key][0]
        self.misses += 1
        graph, trace = construct(self.index, self.goal, self.policy, history,
            cutoff, kc, self.max_nodes, self.max_calls, phase="learner",
            seed=seed_graph(base,self.goal), metadata=self.metadata,
            task_context={"remaining_budget":remaining,
                          "candidate_budget":self.candidate_budget})
        if self.cache_size:
            self.cache[key] = (graph, trace)
            while len(self.cache)>self.cache_size:
                self.cache.popitem(last=False)
        return graph
