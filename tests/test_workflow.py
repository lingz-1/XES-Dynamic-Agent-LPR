import unittest
from dynamic_lpr.schema import Node, Edge, Kind, Relation, Goal
from dynamic_lpr.subgraph import GraphIndex
from dynamic_lpr.history import Interaction
from dynamic_lpr.workflow import retrieve, Query

class WorkflowTest(unittest.TestCase):
    def test_history_and_routes(self):
        index = GraphIndex(
            [Node("KC:1", Kind.KC), Node("Q:1", Kind.QUESTION), Node("Q:2", Kind.QUESTION)],
            [Edge(q, "KC:1", Relation.ASSESSES, "official_question_level_sequence")
             for q in ("Q:1", "Q:2")])
        goal = Goal(("KC:1",), 2)
        history = [Interaction("Q:2", ("KC:1",), False, 0)]
        result = retrieve(index, goal, history, 1, 1, {"Q:1"})
        self.assertEqual(result.queries, (Query("KC:1", "knowledge"),))
        self.assertEqual(result.evidence[0].question, "Q:2")
        self.assertEqual(result.selection.candidates, ("Q:1",))
        with self.assertRaises(ValueError):
            retrieve(index, goal, history, 1, 1, {"Q:1"},
                     decomposition=lambda i,g: (Query("KC:1", "competency"),))
