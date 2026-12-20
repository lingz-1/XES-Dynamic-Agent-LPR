"""KT simulation with a supplied graph refresh policy.
No API calls are required inside a stage. Graph refresh is explicit.
"""
from .schema import Kind, Relation
from .kt_bridge import initialize, snapshot, eligible_questions, raw_id
from .rl_features import encode
from .history import Interaction

class GraphEnv:
    def __init__(self, index, adapter, goal, history, cutoff, target_kcs,
                 refresh, stage_length=3, candidate_budget=50):
        if stage_length < 1 or candidate_budget < 1 or not target_kcs:
            raise ValueError("Invalid environment configuration")
        self.index, self.adapter, self.goal = index, adapter, goal
        self.initial = tuple(o for o in history if o.step < cutoff)
        self.cutoff, self.targets = cutoff, tuple(target_kcs)
        self.refresh, self.stage_length = refresh, stage_length
        self.candidate_budget = candidate_budget
        self.eligible = eligible_questions(adapter)
        self.tags = {}
        for e in index.edges:
            if e.relation == Relation.ASSESSES:
                self.tags.setdefault(e.source, set()).add(e.target)

    def reset(self):
        self.history = list(self.initial)
        self.state = initialize(self.adapter, self.history, self.cutoff)
        self.t, self.graph = 0, None
        obs = self.observe()
        self.initial_kc = dict(self.kc)
        self.metrics = {}
        return obs

    def potential(self, kc):
        if any(k not in kc for k in self.targets):
            raise ValueError("Missing frozen target probe")
        return sum(kc[k] for k in self.targets)/len(self.targets)

    def observe(self):
        self.p, self.kc = snapshot(self.adapter, self.state)
        if self.graph is None or self.t % self.stage_length == 0:
            self.graph = self.refresh(self.graph, tuple(self.history),
                                      self.cutoff+self.t, self.kc, self.goal.budget-self.t)
        self.candidates = tuple(sorted(n.id for n in self.graph.nodes
            if n.kind == Kind.QUESTION and n.id in self.eligible and any(
                e.source == n.id and e.relation in (Relation.ASSESSES, Relation.REQUIRES)
                for e in self.graph.edges)))
        if not 0 < len(self.candidates) <= self.candidate_budget:
            raise ValueError("Graph candidate budget violated")
        probs = {q: float(self.p[0,self.adapter.mapping[raw_id(q,"Q:")]])
                 for q in self.candidates}
        return encode(self.graph, self.candidates, self.goal, self.history,
                      self.cutoff+self.t, self.kc, probs, self.goal.budget-self.t)

    def step(self, action):
        if self.t >= self.goal.budget or not 0 <= action < len(self.candidates):
            raise ValueError("Invalid action or terminated episode")
        q = self.candidates[action]
        raw = raw_id(q,"Q:")
        probability = float(self.p[0,self.adapter.mapping[raw]])
        response = int(probability >= .5)
        before = self.potential(self.kc)
        self.state = self.adapter.advance(self.state,raw,response)
        self.history.append(Interaction(q,tuple(sorted(self.tags.get(q,()))),
                                        bool(response),self.cutoff+self.t))
        self.t += 1
        _, after_kc = snapshot(self.adapter,self.state)
        reward = self.potential(after_kc)-before
        from src.evaluation.metrics import evaluate
        self.metrics = evaluate(self.initial_kc, after_kc, self.targets)
        done = self.t == self.goal.budget
        return (None if done else self.observe()), reward, done, {
            "question":q,"simulated_response":response,"probability":probability,
            "proxy_reward":reward}
