import unittest
from dynamic_lpr.schema import Node, Edge, Kind, Relation, Goal
from dynamic_lpr.subgraph import GraphIndex
from dynamic_lpr.history import Interaction
from dynamic_lpr.planner import rollout

class FakeP:
    def __getitem__(self, key):
        return .8

class FakeAdapter:
    eligible = {"1"}
    mapping = {"1": 0}
    probes = {"1": ("1",)}
    def initialize(self, q, r): return 0
    def predict(self, s): return FakeP()
    def diagnose(self, p): return {"1": .8}
    def counterfactual_gains(self, s, p, targets, candidates): return [.01]*len(candidates)
    def advance(self, s, q, r): return s+1

class TestPlanner(unittest.TestCase):
    def test_rollout(self):
        index = GraphIndex([Node("KC:1", Kind.KC), Node("Q:1", Kind.QUESTION)],
                           [Edge("Q:1", "KC:1", Relation.ASSESSES, "fixture")])
        trace, final = rollout(index, FakeAdapter(), Goal(("KC:1",), 2),
                               [Interaction("Q:1", ("KC:1",), True, 0)], 1, ["KC:1"])
        self.assertEqual(len(trace), 2)
        self.assertEqual(trace[0].simulated_response, 1)
        self.assertEqual(final["KC:1"], .8)
