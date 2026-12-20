"""Task history schema regression tests."""
import unittest
from types import SimpleNamespace
from .task_history import task_prefix


class TaskHistoryTests(unittest.TestCase):
    def test_missing_concepts_uses_question_mapping(self):
        task=SimpleNamespace(questions=["11","12"],responses=[1,0])
        prefix=task_prefix(task,{"11":[3],"12":["KC:4"]})
        self.assertEqual([x.kcs for x in prefix],[("KC:3",),("KC:4",)])
        self.assertEqual([x.correct for x in prefix],[True,False])

    def test_explicit_concepts(self):
        task=SimpleNamespace(questions=[11],responses=[1],concepts=[[5]])
        self.assertEqual(task_prefix(task)[0].kcs,("KC:5",))

    def test_missing_mapping_fails(self):
        task=SimpleNamespace(questions=[11],responses=[1])
        with self.assertRaisesRegex(ValueError,"missing KC mapping"):
            task_prefix(task,{})

    def test_length_mismatch_fails(self):
        task=SimpleNamespace(questions=[11,12],responses=[1])
        with self.assertRaisesRegex(ValueError,"Unaligned"):
            task_prefix(task,{"11":[1],"12":[2]})


if __name__=="__main__":
    unittest.main()
