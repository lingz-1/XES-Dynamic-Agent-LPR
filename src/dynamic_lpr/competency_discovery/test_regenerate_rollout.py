"""Tests for regeneration focus and fallback without an LLM call."""
import unittest
from .regenerate_rollout import regenerate


class RegenerationTests(unittest.TestCase):
    def test_mastered_at_ep_threshold_can_remain_focus(self):
        graph={"nodes":[],"edges":[]}
        # Empty graph deliberately fails if focus proceeds to partition;
        # it proves that 0.6 is not prematurely treated as completed at 0.7.
        with self.assertRaises((ValueError,KeyError,IndexError)):
            regenerate(graph,{}, {},{"KC:1":0.6},["KC:1"],None,
                       focus_threshold=0.7)

    def test_no_regeneration_when_all_above_focus_threshold(self):
        report,event=regenerate({}, {}, {},{"KC:1":0.8},["KC:1"],None,
                                focus_threshold=0.7)
        self.assertIsNone(report)
        self.assertEqual(event["reason"],"all_original_targets_above_threshold")


if __name__=="__main__":
    unittest.main()
