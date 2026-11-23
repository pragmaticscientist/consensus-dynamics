"""Native selection fixtures and paired-seed Figure5D statistics."""
import contextlib
import copy
import io
import json
import math
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from consensus_dynamics import experiment as engine, pnas_individual_v8 as v8
from consensus_dynamics.vllm_model_registry import VLLM_MODEL_SPECS
from scripts.analysis import analyze_pnas_v8_panel_d as panel
from scripts.analysis import analyze_pnas_individual_v8 as saved
from scripts.plotting import plot_pnas_v8_panel_d as plotter
from tests.core.test_experiment import ScriptedActionClient


def score_fixture():
    rows=[]
    for arm in ("baseline","caution"):
        for kr in range(9):
            for support in v8.SUPPORTS:
                for rep in range(1,6):
                    value=10+rep+support+2*kr+(5+rep*kr if arm=="caution" else 0)
                    identity=f"{arm}/{kr}/{support}/{rep}"
                    rows.append(dict(arm=arm,k_r=kr,support=support,replicate=rep,seed=v8.SEEDS[rep-1],
                        cic_percent=value,path="/synthetic/"+identity,sha256="fixture-"+identity,source_id="fixture/"+identity))
    return rows


class V8PanelDTests(unittest.TestCase):
    def native(self,path,kind,kr=0,km=0,version="v8"):
        design={"risk":v8.RISK_RANDOM_DESIGN,"scripted":v8.MIXTURE_DESIGN,"caution":v8.BASELINE_DESIGN}[kind]
        condition="v8_caution" if kind in ("risk","caution") else None
        if version=="v7":design=design.replace("v8","v7");condition=condition.replace("v8","v7") if condition else None
        with contextlib.redirect_stdout(io.StringIO()):
            return engine.run_stay_switch_experiment(ScriptedActionClient(),seed=v8.SEEDS[0],
                output_path=path,model=VLLM_MODEL_SPECS["gemma4-31b"].served_model,
                num_rounds=16 if version=="v8" else 15,instruction_variant="individual_goal",prompt_version=version,
                initialization="exact_correct_support",initial_correct_support=2,protocol_variant=design,
                prompt_condition=condition,random_agent_count=kr,majority_follower_count=km,
                execution_metadata={"model_revision":"native-fixture-checkpoint"})

    def test_prespecified_dependency_counts_and_paired_sem(self):
        self.assertEqual({kind:len(panel.expected_cells(kind)) for kind in panel.FAMILIES},panel.EXPECTED_COUNTS)
        rows=score_fixture();self.assertEqual(len(rows),360)
        result=panel.compute_interactions(rows)
        self.assertEqual((len(result["cic_summary"]),len(result["paired_seed_blocks"]),len(result["paired_support_cells"])),(18,40,160))
        for row in result["interactions"]:
            self.assertEqual(row["interaction_pp"],3*row["k_r"])
            self.assertAlmostEqual(row["sem_pp"],math.sqrt(.5)*row["k_r"])
            self.assertEqual(row["per_seed_values"],{str(rep):rep*row["k_r"] for rep in range(1,6)})
            self.assertEqual(row["seed_blocks"],5)
        self.assertEqual(result["overall_interaction"]["interaction_pp"],13.5)
        self.assertAlmostEqual(result["overall_interaction"]["sem_pp"],4.5*math.sqrt(.5))
        with self.assertRaisesRegex(ValueError,"exactly 360"):panel.compute_interactions(rows[:-1])
        with self.assertRaisesRegex(ValueError,"duplicate"):panel.compute_interactions(rows+[rows[0]])

    def test_native_selection_requires_only_180_scripted_slice_and_preserves_invalid(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            self.native(root/"zero.json","scripted")
            self.native(root/"two.json","scripted",kr=2)
            other=self.native(root/"unselected-majority.json","scripted",km=1)
            (root/"unselected-duplicate.json").write_text(json.dumps(other))
            partial=json.loads((root/"two.json").read_text());partial["rounds"].pop()
            (root/"invalid-original.json").write_text(json.dumps(partial))
            records,audit=panel.collect_selected([root],"scripted")
            self.assertEqual((len(records),audit["expected"],len(audit["missing"])),(2,180,178))
            self.assertEqual(len(audit["invalid_artifacts"]),1);self.assertEqual(len(audit["ignored_artifacts"]),2)
            self.assertEqual(Path(audit["invalid_artifacts"][0]["path"]).name,"invalid-original.json")
            self.assertTrue((root/"invalid-original.json").exists())
            (root/"selected-duplicate.json").write_text((root/"two.json").read_text())
            with self.assertRaisesRegex(RuntimeError,"duplicate valid V8"):panel.collect_selected([root],"scripted")

    def test_native_risk_caution_and_v7_rejection_keep_r15_denominator(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);risk=root/"risk";risk.mkdir();caution=root/"caution";caution.mkdir();scripted=root/"scripted";scripted.mkdir()
            game=self.native(risk/"risk.json","risk",kr=2)
            self.native(caution/"caution.json","caution")
            self.native(scripted/"base.json","scripted",kr=2)
            rows,audit=panel.collect_selected([risk],"risk")
            scores,rounds=saved.score(rows)
            agents=[a for a in range(10) if a!=game["source_index"] and a not in game["config"]["random_agent_indices"]]
            expected=100*sum(state["votes"][a]==game["correct_bit"] for state in game["rounds"][1:] for a in agents)/(15*7)
            self.assertEqual(scores[0]["cic_percent"],expected);self.assertEqual(len(rounds),16)
            self.assertEqual(scores[0]["group_size"],7)
            self.native(risk/"old.json","risk",kr=2,version="v7")
            _,audit=panel.collect_selected([risk],"risk")
            self.assertEqual(len(audit["foreign_artifacts"]),1);self.assertEqual(len(audit["invalid_artifacts"]),1)
            coverage,_,_,result=panel.analyze([risk],[scripted],[caution])
            self.assertEqual(coverage["status"],"incomplete");self.assertIsNone(result)
            self.assertEqual(coverage["expected_selected_artifacts"],360)

    def test_native_pairing_requires_shared_assignments_and_checkpoint(self):
        # Validation itself is exercised by native fixtures above; this full
        # routing fixture isolates matching identities across every contrast.
        records={kind:[] for kind in panel.FAMILIES}
        for kind in records:
            for _,kr,support,rep in sorted(panel.expected_cells(kind)):
                records[kind].append(dict(support=support,replicate=rep,game=dict(source_index=0,correct_bit=1,
                    rounds=[dict(votes=[1]*support+[0]*(10-support))],config=dict(random_agent_indices=list(range(1,kr+1)),
                    random_agent_policy="fixture",random_role_seed_scheme="roles",random_action_seed_scheme="actions",
                    execution_metadata=dict(model_revision="same-checkpoint")))))
        self.assertEqual(panel.validate_pairing(records),"same-checkpoint")
        mismatch=copy.deepcopy(records);mismatch["risk"][0]["game"]["rounds"][0]["votes"][1]^=1
        with self.assertRaisesRegex(ValueError,"assigned R0"):panel.validate_pairing(mismatch)
        mismatch=copy.deepcopy(records);mismatch["risk"][0]["game"]["config"]["random_action_seed_scheme"]="changed"
        with self.assertRaisesRegex(ValueError,"namespaces"):panel.validate_pairing(mismatch)
        mismatch=copy.deepcopy(records);mismatch["caution"][0]["game"]["config"]["execution_metadata"]["model_revision"]="different"
        with self.assertRaisesRegex(ValueError,"checkpoint"):panel.validate_pairing(mismatch)

    def test_provenance_bound_pdf_and_hash_failure(self):
        with tempfile.TemporaryDirectory() as td,patch.dict(os.environ,{"SLURM_JOB_ID":"fixture"}):
            root=Path(td);source=root/"analysis";source.mkdir();output=root/"figures"
            games=score_fixture();summary=panel.compute_interactions(games)
            coverage=dict(analysis_id=panel.ANALYSIS_ID,prompt_version="v8",status="complete",num_states=16,scoring_start_round=1,scored_rounds=15)
            manifest={**coverage,"inputs":games}
            for name,value in (("coverage.json",coverage),("cohort-manifest.json",manifest),("summary.json",summary)):
                (source/name).write_text(json.dumps(value))
            saved.write_csv(source/"games.csv",games)
            saved.write_csv(source/"interactions.csv",summary["interactions"])
            saved.write_csv(source/"paired-seed-blocks.csv",summary["paired_seed_blocks"])
            provenance=dict(outputs={p.name:saved.digest(p) for p in source.iterdir()},
                selected_artifacts={row["path"]:row["sha256"] for row in games})
            (source/"provenance.json").write_text(json.dumps(provenance))
            self.assertEqual(plotter.main(["--analysis-root",str(source),"--output-root",str(output)]),0)
            self.assertGreater((output/"figure5d.pdf").stat().st_size,1000)
            rows=json.loads((output/"figure5d.json").read_text());self.assertEqual(len(rows),26)
            self.assertEqual(len(rows[-1]["per_seed_values"]),5);self.assertIn("input_sha256",rows[-1])
            self.assertTrue((output/"figure5d-interaction.csv").exists())
            (source/"summary.json").write_text("{}")
            with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
                plotter.main(["--analysis-root",str(source),"--output-root",str(root/"changed")])
            self.assertFalse((root/"changed").exists())


if __name__=="__main__":unittest.main()
