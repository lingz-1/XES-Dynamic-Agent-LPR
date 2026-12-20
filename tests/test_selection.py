import unittest
from dynamic_lpr.schema import Node, Edge, Kind, Relation, Goal
from dynamic_lpr.subgraph import GraphIndex
from dynamic_lpr.history import Interaction
from dynamic_lpr.selection import select

class TestSelection(unittest.TestCase):
    def test_direct_and_dependency(self):
        nodes = [Node("A:1", Kind.COMPETENCY), Node("KC:1", Kind.KC),
                 Node("KC:2", Kind.KC), Node("Q:1", Kind.QUESTION)]
        edges = [Edge("KC:1", "A:1", Relation.SUPPORTS, "fixture"),
                 Edge("KC:2", "KC:1", Relation.PREREQUISITE_OF, "candidate"),
                 Edge("Q:1", "KC:1", Relation.ASSESSES, "fixture"),
                 Edge("Q:1", "A:1", Relation.REQUIRES, "direct_task_evidence:supports")]
        result = select(GraphIndex(nodes, edges), Goal(("A:1",), 5),
                        [], 0, 1, {"Q:1"})
        self.assertEqual(result.candidates, ("Q:1",))
        self.assertEqual({n.id for n in result.graph.nodes}, {n.id for n in nodes})
