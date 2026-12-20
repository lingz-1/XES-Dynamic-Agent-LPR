import unittest
from dynamic_lpr.schema import Node, Edge, Kind, Relation, Goal
from dynamic_lpr.subgraph import GraphIndex
from dynamic_lpr.graph_agent import construct
from dynamic_lpr.graph_tools import Workspace

class TestGraphAgent(unittest.TestCase):
    def setUp(self):
        self.index = GraphIndex([Node("A:1", Kind.COMPETENCY), Node("KC:1", Kind.KC)],
            [Edge("KC:1", "A:1", Relation.SUPPORTS, "fixture")])
        self.goal = Goal(("A:1",), 2)
    def test_policy_controls_expansion(self):
        commands = iter([{"op":"neighbors","args":{"anchor":"A:1","relation":"SUPPORTS"}},
            {"op":"expand","args":{"anchor":"A:1","relation":"SUPPORTS","ids":["KC:1"]}},
            {"op":"finish"}])
        graph, trace = construct(self.index, self.goal, lambda _: next(commands))
        self.assertEqual({n.id for n in graph.nodes}, {"A:1","KC:1"})
        self.assertEqual(len(trace), 2)
    def test_fabrication(self):
        ws = Workspace(self.index, self.goal)
        with self.assertRaises(ValueError):
            ws.expand("A:1", "SUPPORTS", ["KC:99"])
