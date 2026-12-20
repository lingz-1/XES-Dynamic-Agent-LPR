import unittest
from dynamic_lpr.agent import Decision, decide, validate
from dynamic_lpr.schema import Node, Edge, Kind, Relation, Goal
from dynamic_lpr.subgraph import TaskGraph
from dynamic_lpr.selection import Selection

class TestAgent(unittest.TestCase):
    def setUp(self):
        self.s = Selection(TaskGraph((Node("Q:1", Kind.QUESTION), Node("KC:1", Kind.KC)),
            (Edge("Q:1", "KC:1", Relation.ASSESSES, "fixture"),), ()), ("Q:1",), "dynamic")
    def test_valid(self):
        self.assertEqual(decide(self.s, Goal(("KC:1",), 1), {"Q:1": .1}).question, "Q:1")
    def test_fabrication(self):
        with self.assertRaises(ValueError):
            validate(Decision("Q:1", "practice", (("Q:1", "ASSESS", "KC:9"),), ""), self.s)
