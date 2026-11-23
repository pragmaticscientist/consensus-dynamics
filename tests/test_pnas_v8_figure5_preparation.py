"""Operational Figure5 partitions and exact native preflight parsing."""
import unittest

from scripts.experiments.pipelines import run_pnas_individual_v8_local as local
from scripts.experiments.pipelines import submit_pnas_individual_v8 as planner


class Figure5Partitions(unittest.TestCase):
    def test_subdivisions_preserve_every_native_task_and_parent_membership(self):
        for family, condition in (("scripted-mixtures", None), ("disclosed-mixtures", "random"),
                                  ("disclosed-mixtures", "majority")):
            tasks = local._all_tasks(family, "gemma4-31b", condition, "pnas-v8-fig5-fixture")
            parents = [local._selected_tasks(family, tasks, i, 2) for i in range(2)]
            self.assertEqual([len(p) for p in parents], [460, 440] if family == "scripted-mixtures" else [80, 80])
            for count in (2, 4, 6, 8):
                selected = [local._selected_tasks(family, tasks, i, count) for i in range(count)]
                combined = [task for shard in selected for task in shard]
                self.assertEqual(len(combined), len(set(combined)))
                self.assertEqual(set(combined), set(tasks))
                for parent in range(2):
                    start = parent * (count // 2)
                    self.assertEqual(set(task for shard in selected[start:start+count//2] for task in shard), set(parents[parent]))
            for count in (1, 3, 5):
                with self.assertRaises(ValueError):
                    local._selected_tasks(family, tasks, 0, count)

    def test_hybrid_hash_requires_one_complete_native_identity_line(self):
        digest, selected = "a"*64, "b"*64
        line = f"selected_tasks_sha256={selected} definition_sha256={digest} state=fresh"
        self.assertEqual(planner.preflight_definition_sha256(line, hybrid=True), digest)
        self.assertIsNone(planner.preflight_definition_sha256(line))
        self.assertIsNone(planner.preflight_definition_sha256(line+"\n"+line, hybrid=True))
        self.assertIsNone(planner.preflight_definition_sha256("definition_sha256="+digest, hybrid=True))


if __name__ == "__main__":
    unittest.main()
