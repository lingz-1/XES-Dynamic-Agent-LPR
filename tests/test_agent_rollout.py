import unittest
from dynamic_lpr.schema import Node, Edge, Kind, Relation, Goal
from dynamic_lpr.subgraph import GraphIndex
from dynamic_lpr.history import Interaction
from dynamic_lpr.agent import reference_policy
from dynamic_lpr.agent_rollout import rollout_agent

class P:
    def __getitem__(self, key): return .8

class Adapter:
    eligible = {"1", "2"}
    mapping = {"1": 0, "2": 1}
    probes = {"1": ("1",)}
    def initialize(self, questions, responses): return 0
    def predict(self, state): return P()
    def diagnose(self, p): return {"1": .8}
    def advance(self, state, q, r): return state+1
    def counterfactual_gains(self, state, p, targets, candidates):
        return [.01 for q in candidates]

class RolloutTest(unittest.TestCase):
    def test_graph_controls_candidates(self):
        index = GraphIndex([Node("KC:1", Kind.KC),
            Node("Q:1", Kind.QUESTION), Node("Q:2", Kind.QUESTION")],
            [Edge(q, "KC:1", Relation.ASSESSES, "fixture") for q in ("Q:1","Q:2")])
        goal = Goal(("KC:1",), 2)
        def goal_policy(ctx):
            if "Q:1" not in ctx["nodes"]:
                return {"op":"expand","args":{"anchor":"KC:1","relation":"ASSESSES","ids":["Q:1"]}}
            return {"op":"finish"}
        def learner_policy(ctx):
            return {"op":"finish"}
        _, _, steps, _ = rollout_agent(index, Adapter(), goal,
            [Interaction("Q:2", ("KC:1",), True, 0)], 1, ("KC:1",),
            goal_policy, learner_policy, reference_policy)
        self.assertEqual(len(steps), 2)
        self.assertTrue(all(s.candidates == ("Q:1",) for s in steps))
        self.assertTrue(all(s.decision.question == "Q:1" for s in steps))
