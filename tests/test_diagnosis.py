import unittest
from dynamic_lpr.schema import Node, Edge, Kind, Relation, Observation
from dynamic_lpr.subgraph import GraphIndex
from dynamic_lpr.diagnosis import summarize_kc

class TestDiagnosis(unittest.TestCase):
    def test_cutoff_and_provenance(self):
        nodes = [Node("Q:1", Kind.QUESTION), Node("KC:1", Kind.KC),
                 Node("KC:2", Kind.KC)]
        edges = [Edge("Q:1", "KC:1", Relation.ASSESSES, "official_question_level_sequence"),
                 Edge("Q:1", "KC:2", Relation.ASSESSES, "fallback")]
        result = summarize_kc(GraphIndex(nodes, edges),
            [Observation("Q:1", True, 0), Observation("Q:1", False, 1)], 1)
        self.assertEqual(result["KC:1"].accuracy, 1)
        self.assertNotIn("KC:2", result)
