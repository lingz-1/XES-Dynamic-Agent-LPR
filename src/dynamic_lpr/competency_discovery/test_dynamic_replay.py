"""Regression tests for immutable rollout history and candidate eligibility."""
import unittest
from .dynamic_replay import plan


def fixture():
    return {
        "graph":{"tasks":[{"id":"T1"},{"id":"T2"}],
                 "hypothesized_supports":[{"source":"T1","target":"T2"}]},
        "resource_plan":{"candidates":[
            {"task_id":"T1","resources":[{"question_id":"1","matched_kcs":["KC:1"]},
                                         {"question_id":"2","matched_kcs":["KC:1"]}]},
            {"task_id":"T2","resources":[{"question_id":"3","matched_kcs":["KC:2"]}]}]},
        "evaluation_targets":["KC:1","KC:2"],
        "initial_target_kt":{"KC:1":0.2,"KC:2":0.3}}


class TestReplay(unittest.TestCase):
    def test_executed_prefix_is_immutable(self):
        report=fixture()
        first=plan(report,[],budget=1,mode="dynamic_task")["steps"][0]["question_id"]
        updated=[{"KC:1":0.99,"KC:2":0.01}]
        result=plan(report,updated,budget=2,mode="dynamic_task",fixed_prefix=[first])
        self.assertEqual(result["steps"][0]["question_id"],first)
        self.assertNotEqual(result["steps"][1]["question_id"],first)

    def test_eligibility_filter(self):
        result=plan(fixture(),[],budget=3,mode="kc_only",allowed_questions={"2","3"})
        self.assertEqual({s["question_id"] for s in result["steps"]},{"2","3"})
        self.assertEqual(len(result["steps"]),2)

    def test_duplicate_prefix_rejected(self):
        with self.assertRaises(ValueError):
            plan(fixture(),[],fixed_prefix=["1","1"])

    def test_invalid_feedback_rejected(self):
        with self.assertRaises(ValueError):
            plan(fixture(),[{"KC:1":1.5}],budget=2)


if __name__=="__main__":
    unittest.main()
