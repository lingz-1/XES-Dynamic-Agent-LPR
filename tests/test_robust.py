import unittest
from dynamic_lpr.robust import rank_actions

class TestRobust(unittest.TestCase):
    def test_disagreement(self):
        gains = [{"a": .03, "b": .01}, {"a": -.01, "b": .01}]
        self.assertEqual(rank_actions(gains, "primary")[0], "a")
        self.assertEqual(rank_actions(gains, "minimum")[0], "b")
    def test_mismatched_pool(self):
        with self.assertRaises(ValueError):
            rank_actions([{"a": 1}, {"b": 1}])
