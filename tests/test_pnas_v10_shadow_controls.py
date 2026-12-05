"""Offline checks for the released batch-invariant shadow and memory controls."""

from collections import Counter
from types import SimpleNamespace
import unittest

from scripts.experiments.control.probes import run_pnas_v10_controls as controls


class ShadowControlsTests(unittest.TestCase):
    def test_equal_nested_assignments(self):
        seeds = set(controls.v10.SEEDS)
        parents = {key: (dict(row, focal_agents=[a for a in range(10) if a != game["source_index"]]),
                         game, assignment)
                   for key, (row, game, assignment) in controls.scripted_parents().items()
                   if game["seed"] in seeds}
        comparison = {}
        for count, condition in ((1, None), (2, "two-focal"), (3, "three-focal")):
            tag = controls.BATCH_INVARIANT_TAG if count == 1 else controls.MULTI_SHADOW_TAG
            rows = []
            for shard in range(4):
                args = SimpleNamespace(family="fixed-shadow", condition=condition, campaign_tag=tag,
                                       shard_count=4, shard_index=shard)
                rows.extend(controls.derive_tasks(args, parents))
            self.assertEqual(len({row["id"] for row in rows}), 360)
            if count == 1:
                comparison[count] = {(row["parent_task_id"], row["focal"]): {row["focal"]} for row in rows}
            else:
                comparison[count] = {(row["parent_task_id"], row["anchor"]): set(row["focal_agents"]) for row in rows}
            for parent, (row, _, _) in parents.items():
                seats = row["focal_agents"]
                membership = Counter(focal for anchor in seats for focal in comparison[count][parent, anchor])
                self.assertEqual(membership, {seat: count for seat in seats})

        self.assertEqual(len(comparison[1]), 360)
        for index in comparison[1]:
            self.assertLess(comparison[1][index], comparison[2][index])
            self.assertLess(comparison[2][index], comparison[3][index])

    def test_three_shadows_change_only_peers_observations(self):
        initial = [1] * 4 + [0] * 6
        game = {"source_index": 0, "rounds": [{"votes": initial}]}
        task = {"focal_agents": [1, 2, 3], "seed": controls.v10.SEEDS[0]}
        votes = [1, 0, 0, 0] + initial[4:]
        for agent in range(1, 10):
            request = controls.game_request("fixed-shadow", task, game, votes, agent, 2)
            self.assertEqual(request["true_agree_count"], 8)
            self.assertEqual(request["agree_count"], 8 if agent <= 3 else 5)
        source = controls.game_request("fixed-shadow", task, game, votes, 0, 2)
        self.assertEqual(source["action"], "stay")

    def test_frozen_prompt_and_runtime_contracts(self):
        import json
        self.assertEqual(json.loads(controls.CONTRACT.read_bytes()), controls.contract())
        self.assertEqual(json.loads(controls.FIGURE3_CONTRACT.read_bytes()), controls.figure3_contract())
