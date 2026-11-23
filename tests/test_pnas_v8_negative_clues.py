import json
from pathlib import Path
import unittest
from consensus_dynamics import pnas_individual_v8 as d
from consensus_dynamics import experiment as e
from scripts.experiments.pipelines import run_pnas_individual_v8_local as local
from scripts.experiments.pipelines import run_pnas_individual_v8_luna as luna

class NegativeClues(unittest.TestCase):
    def test_original_frozen_contract_is_unchanged(self):
        original=json.loads(Path(d.__file__).with_name("pnas_individual_v8_contract.json").read_text())
        current=d.prompt_contract()
        for condition in d.NEGATIVE_CLUE_CONDITIONS:
            current["conditions"].pop(condition)
        self.assertEqual(current,original)
        d.check_prompt_contract()

    def test_only_private_prohibition_changes(self):
        protocols=set()
        for negative,positive in [("v8_no_coord","v8_coord"),("v8_no_coord_plus","v8_coord_plus")]:
            self.assertEqual(d.CLUES[negative],d.CLUES[positive].replace("can coordinate","must not coordinate"))
            kw=dict(prompt_version="v8",instruction_variant="individual_goal")
            self.assertEqual(e.role_instructions(True,prompt_condition=negative,**kw),e.role_instructions(True,**kw))
            self.assertEqual(e.role_instructions(False,prompt_condition=negative,**kw),e.role_instructions(False,**kw)+"\n\n"+d.CLUES[negative])
            protocols.add(d.protocol_id(negative))
        self.assertEqual(len(protocols),2)
        self.assertNotIn(d.protocol_id(),protocols)

    def test_nested_clone_finds_protected_owner_credentials_without_copying(self):
        import tempfile
        from unittest.mock import patch
        from types import SimpleNamespace
        from consensus_dynamics.credentials import enclosing_checkout_with_env
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); owner=root/"owner"; owner.mkdir()
            (owner/".git").write_text("gitdir: unused")
            (owner/".env").write_text("")
            nested=owner/".cache/clone";nested.mkdir(parents=True)
            (nested/".git").mkdir()
            (owner/".env").unlink()
            primary=root/"primary";primary.mkdir();(primary/".git").mkdir();(primary/".env").write_text("")
            def git_common(argv,cwd,**kw):
                target=nested/".git" if cwd==nested else primary/".git"
                return SimpleNamespace(returncode=0,stdout=str(target)+"\n")
            with patch("consensus_dynamics.credentials.subprocess.run",side_effect=git_common):
                self.assertEqual(enclosing_checkout_with_env(nested),primary)
            self.assertFalse((nested/".env").exists())

    def test_same_exact_schedule_for_both_models(self):
        expected={(s,r,d.SEEDS[r-1]) for s in (1,2,3,4) for r in range(1,11)}
        for condition in d.NEGATIVE_CLUE_CONDITIONS:
            tasks=local._all_tasks("clues","gemma4-31b",condition,"pnas-v8-negative-test")
            api=luna.build_tasks("baseline","pnas-v8-negative-test",condition=condition)
            self.assertEqual({(t.support,t.replicate,t.seed) for t in tasks},expected)
            self.assertEqual({(t.support,t.replicate,t.seed) for t in api},expected)
            self.assertEqual(len(tasks),40)
            self.assertEqual(len(api),40)
            self.assertTrue(all(t.protocol_id==d.protocol_id(condition) for t in api))

if __name__=="__main__":unittest.main()
