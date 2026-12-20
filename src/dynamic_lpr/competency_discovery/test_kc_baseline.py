"""KC catalog retrieval regression tests."""
import unittest
from .kc_baseline import kc_catalog_report


class KCCatalogTests(unittest.TestCase):
    def test_uses_catalog_not_agent_evidence(self):
        mapping={"1":[1],"2":[1,2],"3":[2],"4":[3]}
        report=kc_catalog_report(mapping,["KC:1","KC:2"],{"1","2","3","4"},
                                 {"KC:1":0.3,"KC:2":0.4},per_kc=2)
        questions={r["question_id"] for row in report["resource_plan"]["candidates"]
                   for r in row["resources"]}
        self.assertEqual(questions,{"1","2","3"})
        self.assertEqual(report["candidate_count"],3)
        self.assertEqual(report["evaluation_targets"],["KC:1","KC:2"])

    def test_eligibility(self):
        report=kc_catalog_report({"1":[1],"2":[1]},["KC:1"],{"2"},
                                 {"KC:1":0.3})
        self.assertEqual(report["candidate_count"],1)

    def test_invalid_budget(self):
        with self.assertRaises(ValueError):
            kc_catalog_report({},["KC:1"],set(),{},per_kc=0)


if __name__=="__main__":
    unittest.main()
