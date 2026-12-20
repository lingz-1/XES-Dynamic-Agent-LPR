import unittest
from dynamic_lpr.schema import Node, Edge, Kind, Relation
from dynamic_lpr.subgraph import GraphIndex
from dynamic_lpr.history import Interaction
from dynamic_lpr.evidence import summarize

class TestEvidence(unittest.TestCase):
    def test_shared_evidence_not_exclusive(self):
        nodes = [Node("Q:1", Kind.QUESTION), Node("A:1", Kind.COMPETENCY),
                 Node("A:2", Kind.COMPETENCY)]
        edges = [Edge("Q:1", c, Relation.REQUIRES, "direct_task_evidence:supports")
                 for c in ("A:1", "A:2")]
        index = GraphIndex(nodes, edges)
        h = [Interaction("Q:1", ("KC:1",), False, 0),
             Interaction("Q:1", ("KC:1",), True, 1)]
        result = summarize(index, h, 1, ["A:1", "A:2"])
        for v in result.values():
            self.assertEqual((v.count, v.errors, v.shared_count, v.shared_errors), (1,1,1,1))
