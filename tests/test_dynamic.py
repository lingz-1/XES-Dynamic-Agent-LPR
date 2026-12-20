import unittest
from dynamic_lpr.schema import Node, Edge, Kind, Relation, Goal
from dynamic_lpr.subgraph import GraphIndex
from dynamic_lpr.history import Interaction
from dynamic_lpr.dynamic import build_dynamic

class TestDynamic(unittest.TestCase):
    def test_same_goal_different_students(self):
        nodes = [Node("A:c", Kind.COMPETENCY), Node("KC:1", Kind.KC),
                 Node("KC:2", Kind.KC)]
        edges = [Edge(k, "A:c", Relation.SUPPORTS, "fixture")
                 for k in ("KC:1", "KC:2")]
        index = GraphIndex(nodes, edges)
        def run(a, b):
            h = [Interaction("Q:1", ("KC:1",), a, 0),
                 Interaction("Q:2", ("KC:2",), b, 1)]
            return build_dynamic(index, Goal(("A:c",), 5), h, 2, 1).active_kcs
        self.assertEqual(run(False, True), ("KC:1",))
        self.assertEqual(run(True, False), ("KC:2",))
