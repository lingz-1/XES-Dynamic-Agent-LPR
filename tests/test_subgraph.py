import unittest
from dynamic_lpr.schema import Node, Edge, Kind, Relation, Goal, Observation
from dynamic_lpr.subgraph import GraphIndex

class TestGraph(unittest.TestCase):
    def test_closure_and_evidence(self):
        nodes = [Node("a", Kind.KC), Node("b", Kind.KC),
                 Node("c", Kind.KC), Node("q", Kind.QUESTION)]
        edges = [Edge("a", "b", Relation.PREREQUISITE_OF, "fixture"),
                 Edge("c", "b", Relation.PARENT_OF, "fixture"),
                 Edge("q", "a", Relation.ASSESSES, "fixture")]
        g = GraphIndex(nodes, edges).build(Goal(("b",), 5),
            [Observation("q", True, 1), Observation("q", False, 3)], cutoff=3)
        self.assertEqual({n.id for n in g.nodes}, {"a", "b", "q"})
        self.assertEqual(len(g.evidence), 1)
