"""V8 saved-data, action accounting, horizon and uncertainty regression tests."""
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

import numpy as np

from consensus_dynamics import experiment as engine, pnas_individual_v7 as v7, pnas_individual_v8 as v8
from model.fitting import gemma4_deterministic_initial_policy_v1 as policy
from model.simulation import pnas_v8_deterministic_initial as adapter
from scripts.analysis import analyze_pnas_individual_v8 as analysis
from scripts.plotting import plot_pnas_individual_v8 as plotter
from tests.core.test_experiment import ScriptedActionClient


def policy_record(condition="full"):
    return dict(family="gemma4_deterministic_initial_policy_v1",reduction=condition,variant="trend",
        models={phase:dict(names=policy.names(phase,condition),beta=[.1]*len(policy.names(phase,condition)),
                           identified=True) for phase in policy.phases(condition)})


def baseline_records():
    """Assigned supports; first majority-following decision then stable histories."""
    records=[]
    for support in v8.SUPPORTS:
        for replicate,seed in enumerate(v8.SEEDS,1):
            initial=[1]*support+[0]*(10-support)
            following=[1]+[0]*9
            records.append(dict(path=f"fixture/{support}/{replicate}",sha256="fixture",model="gemma4-31b",
                support=support,replicate=replicate,seed=seed,condition=None,population_size=10,
                protocol="fixture",family="baseline",score_scope="full_game",game=dict(
                    config=dict(num_agents=10,model="gemma4-31b"),source_index=0,correct_bit=1,
                    rounds=[dict(round=0,votes=initial)]+[dict(round=r,votes=following) for r in range(1,16)],summary={})))
    return records


class V8SimulationTests(unittest.TestCase):
    def test_historical_prefix_and_draw_streams_preserved_across_masks_and_reductions(self):
        for condition in policy.REDUCTIONS:
            for mask in policy.MASKS:
                for support,kr,km in ((1,0,0),(4,2,3)):
                    with self.subTest(condition=condition,mask=mask,support=support,kr=kr,km=km):
                        record=policy_record(condition)
                        old,_=policy.simulate(record,support,8,123,mask=mask,k_r=kr,k_m=km,randomized=True)
                        new,exposure=adapter.simulate(record,support,8,123,mask=mask,k_r=kr,k_m=km,randomized=True)
                        self.assertEqual(new.shape,(8,16,10));np.testing.assert_array_equal(old,new[:,:15])
                        self.assertTrue(np.all(new[:,:,0]==1));self.assertTrue(np.all(new[:,0].sum(axis=1)==support))
                        self.assertEqual(sum(exposure.values()),8*15*(9-kr-km))
                        for a in range(1+kr,1+kr+km):
                            peers=new[:,:-1].sum(axis=2)-new[:,:-1,a]
                            np.testing.assert_array_equal(new[:,1:,a],peers>=5)

    def test_invalid_compositions_remain_rejected(self):
        for kwargs in (dict(support=0),dict(k_r=9),dict(k_m=-1),dict(rollouts=0)):
            args=dict(record=policy_record(),support=1,rollouts=2,seed=1);args.update(kwargs)
            with self.assertRaises(ValueError):adapter.simulate(**args)


class V8AnalysisTests(unittest.TestCase):
    def test_exact_fixed_cells_and_approved_ablations(self):
        for family in ("baseline","baseline-remaining","memory","clues","caution-punishment",
                       "scripted-mixtures","disclosed-mixtures","gemma-luna-mixtures","risk-random-mixtures","other-models"):
            self.assertEqual(len(analysis.expected_canonical_cells(family)),v8.family(family).games)
        self.assertEqual(len(analysis.expected_canonical_cells("baseline-all")),180)
        self.assertEqual(len(analysis.expected_canonical_cells("ablations")),160)
        self.assertEqual(analysis.collect([],"ablations"),([],[]))
        with self.assertRaises(ValueError):analysis.expected_canonical_cells("population-20")
        with self.assertRaises(ValueError):analysis.expected_canonical_cells("baseline-repeat")

    def test_native_membership_rejects_v7_and_partial_v8_and_duplicates(self):
        with tempfile.TemporaryDirectory() as td, contextlib.redirect_stdout(io.StringIO()):
            root=Path(td)
            game=engine.run_stay_switch_experiment(ScriptedActionClient(),seed=v8.SEEDS[0],
                output_path=root/"valid.json",model="gpt-6-luna",num_rounds=16,
                instruction_variant="individual_goal",prompt_version="v8",initialization="exact_correct_support",
                initial_correct_support=1,protocol_variant=v8.BASELINE_DESIGN)
            old=engine.run_stay_switch_experiment(ScriptedActionClient(),seed=v7.SEEDS[0],
                output_path=root/"old.json",model="gpt-6-luna",num_rounds=15,
                instruction_variant="individual_goal",prompt_version="v7",initialization="exact_correct_support",
                initial_correct_support=1,protocol_variant=v7.BASELINE_DESIGN)
            partial=copy.deepcopy(game);partial["rounds"].pop()
            (root/"partial.json").write_text(json.dumps(partial))
            rows,invalid=analysis.collect([root],"baseline",("gpt-6-luna",))
            self.assertEqual((len(rows),len(invalid)),(1,2))
            self.assertEqual(len(analysis.score(rows)[1]),16)
            (root/"duplicate.json").write_text(json.dumps(game))
            with self.assertRaisesRegex(RuntimeError,"duplicate valid V8"):analysis.collect([root],"baseline",("gpt-6-luna",))

    def test_nine_support_baseline_union_keeps_native_designs_and_source_ids(self):
        with tempfile.TemporaryDirectory() as td,contextlib.redirect_stdout(io.StringIO()):
            root=Path(td)
            for support,design in ((1,v8.BASELINE_DESIGN),(5,v8.REMAINING_BASELINE_DESIGN)):
                engine.run_stay_switch_experiment(ScriptedActionClient(),seed=v8.SEEDS[0],
                    output_path=root/f"s{support}.json",model="gpt-6-luna",num_rounds=16,
                    instruction_variant="individual_goal",prompt_version="v8",initialization="exact_correct_support",
                    initial_correct_support=support,protocol_variant=design)
            combined,invalid=analysis.collect([root],"baseline-all",("gpt-6-luna",))
            self.assertEqual((len(combined),len(invalid)),(2,0))
            self.assertEqual({row["family"] for row in combined},{"baseline","baseline-remaining"})
            primary,_=analysis.collect([root/"s1.json"],"baseline",("gpt-6-luna",))
            self.assertEqual(primary[0]["source_id"],combined[0]["source_id"])
            self.assertNotEqual(combined[0]["source_id"],combined[1]["source_id"])
            self.assertEqual(analysis.analysis_spec("baseline").supports,(1,2,3,4))
            self.assertEqual(analysis.analysis_spec("baseline-all").supports,tuple(range(1,10)))

    def test_recovery_definitions_union_tasks_without_adding_observations(self):
        from consensus_dynamics import pnas_v8_controls as controls
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);original=root/"original";recovery=root/"recovery"
            for directory in (original,recovery):
                directory.mkdir();(directory/"definition.json").write_text(json.dumps(dict(kind="arrivals",prompt_version="v8")))
            original_result=dict(protocol_design=v8.PARENT_DESIGN,task_ids=["a","b"])
            recovery_result=dict(protocol_design=v8.PARENT_DESIGN,task_ids=["b"])
            with patch.object(controls,"validated_saved_schedule",side_effect=[original_result,recovery_result]):
                cells,definitions=analysis.selected_control_schedule([original,recovery],"arrivals")
            protocol=v8.protocol_id(family=v8.PARENT_DESIGN)
            self.assertEqual(cells,{(protocol,"a"),(protocol,"b")})
            self.assertEqual(definitions[1]["overlap_with_previous_definitions"],[(protocol,"b")])

    def test_scoring_denominator_excludes_source_scripted_and_separates_models(self):
        row=baseline_records()[0]
        cfg=row["game"]["config"];cfg.update(random_agent_indices=[1],majority_follower_indices=[2],
            agent_models={str(a):("gpt-6-luna" if a in (3,4) else "gemma4-31b") for a in range(10)})
        row["game"]["rounds"][-1]["votes"]=[1]*10
        games,rounds=analysis.score([row])
        self.assertEqual({r["scored_model"]:r["group_size"] for r in games},{"gemma4-31b":5,"gpt-6-luna":2})
        self.assertTrue(all(r["cic_percent"]==100/15 for r in games));self.assertEqual(len(rounds),32)
        row["game"]["rounds"].pop()
        with self.assertRaisesRegex(ValueError,"all assigned R0"):analysis.score([row])

    def test_assigned_r0_does_not_contribute_reward_or_consensus(self):
        row=baseline_records()[0]
        row["game"]["rounds"][0]["votes"]=[1]*10
        games,rounds=analysis.score([row])
        self.assertEqual(games[0]["cic_percent"],0)
        self.assertEqual(games[0]["correct_consensus_percent"],0)
        self.assertEqual(games[0]["signed_payoff_per_agent"],-15)
        self.assertEqual(rounds[0]["individual_correctness"],100)
        self.assertEqual(rounds[0]["scored_rounds"],0)
        self.assertIsNone(rounds[0]["cumulative_individual_correctness"])
        self.assertIsNone(rounds[0]["cumulative_correct_consensus"])
        self.assertEqual(rounds[-1]["scored_rounds"],15)
        for state in row["game"]["rounds"][1:]:state["votes"]=[1]*10
        row["game"]["rounds"][0]["votes"]=[1]+[0]*9
        games,rounds=analysis.score([row])
        self.assertEqual(games[0]["cic_percent"],100)
        self.assertEqual(games[0]["correct_consensus_percent"],100)
        self.assertEqual(games[0]["signed_payoff_per_agent"],15)
        self.assertEqual(rounds[1]["cumulative_individual_correctness"],100)

    def test_windows_have_observations_without_full_game_cic(self):
        row=baseline_records()[0];row["score_scope"]="observation_window"
        row["game"]["config"]["focal_agent"]=1;row["game"]["task"]={"checkpoint_round":2}
        row["game"]["rounds"]=row["game"]["rounds"][:4]
        self.assertEqual(analysis.score([row]),([],[]))
        windows=analysis.score_windows([row]);self.assertEqual(len(windows),4)
        self.assertTrue(all("cic_percent" not in r for r in windows))
        self.assertEqual(windows[-1]["relative_agree_count"],8)

    def test_prespecified_split_counts_retain_all_actions_and_heldout_contradictions(self):
        records=baseline_records()
        # A held-out R1 disagreement has zero probability and stays in the
        # predictive loss; it cannot change the prespecified training fit.
        heldout=next(r for r in records if r["support"]==1 and r["replicate"]==3)
        heldout["game"]["rounds"][1]["votes"]=heldout["game"]["rounds"][1]["votes"].copy()
        heldout["game"]["rounds"][1]["votes"][1]=1
        report,simulations=analysis.fit_policy(records)
        self.assertEqual(report["status"],"complete");self.assertEqual(simulations,[])
        self.assertEqual((report["training_actions"],report["heldout_actions"],report["total_actions"]),(2700,2700,5400))
        self.assertEqual(report["fits"]["full"]["free_coefficients"],8)
        self.assertEqual(set(report["delete_one_training_seed_fits"]["full"]),{"1","2","4","8","10"})
        full=report["heldout_metrics"]["full"]["all"]
        self.assertEqual(full["actions"],2700);self.assertEqual(full["log_loss_status"],"infinite")
        self.assertIsNone(full["mean_log_loss"]);self.assertGreaterEqual(full["zero_probability_actions"],1)

    def test_training_contradiction_blocks_fitted_panels_without_dropping_actions(self):
        records=baseline_records();row=records[0]
        row["game"]["rounds"][1]["votes"]=row["game"]["rounds"][1]["votes"].copy()
        row["game"]["rounds"][1]["votes"][1]=1
        report,simulations=analysis.fit_policy(records,simulate=True)
        self.assertEqual(report["status"],"unsupported_behavior");self.assertEqual(simulations,[])
        self.assertEqual(report["dependent_fitted_panels"],"blocked");self.assertEqual(report["training_actions"],2700)
        self.assertTrue(report["training_failures"])

    def test_jackknife_is_not_observed_sem_or_conditional_mcse(self):
        rows=[]
        for fold,value in (("point",10),("1",1),("2",2),("4",3),("8",4),("10",5)):
            for support in v8.SUPPORTS:
                rows.append(dict(condition="full",mask="full",k_r=0,k_m=0,fold=fold,support=support,
                                 mean_cic_percent=value,conditional_mcse_percent=2))
        summary=analysis.summarize_simulations(rows)[0]
        self.assertEqual(summary["mean_cic_percent"],10)
        self.assertAlmostEqual(summary["training_seed_jackknife_se_percent"],math.sqrt(8))
        self.assertEqual(summary["conditional_mcse_percent"],1)
        self.assertNotIn("observed_seed_sem_percent",summary)
        with self.assertRaisesRegex(ValueError,"five training-seed"):analysis.summarize_simulations(rows[:-4])

    def test_observed_curve_uncertainty_uses_seed_blocks_after_support_averaging(self):
        rows=[dict(seed=seed,support=support,cic_percent=value) for seed,support,value in
              ((1,1,0),(1,2,100),(2,1,100),(2,2,0))]
        estimate=plotter.seed_estimate(rows,"cic_percent",(1,2))
        self.assertEqual(estimate["mean"],50)
        self.assertEqual(estimate["observed_seed_sem_percent"],0)
        self.assertEqual(estimate["complete_seed_blocks"],2)
        rows.append(dict(seed=3,support=1,cic_percent=100))
        self.assertEqual(plotter.seed_estimate(rows,"cic_percent",(1,2))["complete_seed_blocks"],2)
        self.assertNotIn("training_seed_jackknife_se_percent",estimate)
        self.assertNotIn("conditional_mcse_percent",estimate)
        self.assertEqual(estimate["per_seed_means"],{"1":50,"2":50})
        self.assertEqual((estimate["lower_percent"],estimate["upper_percent"]),(50,50))
        single=plotter.seed_estimate(rows[:2],"cic_percent",(1,2))
        self.assertIsNone(single["observed_seed_sem_percent"])
        self.assertIsNone(single["lower_percent"]);self.assertIsNone(single["upper_percent"])

    def test_incomplete_empty_audit_is_written_as_incomplete(self):
        with tempfile.TemporaryDirectory() as td, patch.object(v8,"check_prompt_contract"), contextlib.redirect_stdout(io.StringIO()):
            root=Path(td);output=root/"out"
            result=analysis.main(["--raw-root",str(root/"missing"),"--models","gemma4-31b","--output-root",str(output),"--write"])
            self.assertEqual(result,1)
            coverage=json.loads((output/"coverage.json").read_text())
            self.assertEqual(coverage["status"],"incomplete");self.assertEqual(len(coverage["missing_tasks"]),40)
            self.assertEqual(coverage["num_states"],16)
            self.assertEqual(json.loads((output/"cohort-manifest.json").read_text())["inputs"],[])


class V8PlotTests(unittest.TestCase):
    def write_analysis(self,root,complete=True):
        root.mkdir();records=baseline_records()[:2]
        games,rounds=analysis.score(records)
        analysis.write_csv(root/"games.csv",games);analysis.write_csv(root/"rounds.csv",rounds)
        (root/"coverage.json").write_text(json.dumps(dict(prompt_version="v8",status="complete" if complete else "incomplete",num_states=16,scoring_start_round=1,scored_rounds=15)))
        (root/"cohort-manifest.json").write_text(json.dumps(dict(prompt_version="v8",status="complete" if complete else "incomplete",num_states=16,scoring_start_round=1,scored_rounds=15,inputs=[])))
        (root/"provenance.json").write_text(json.dumps(dict(outputs={p.name:analysis.digest(p) for p in root.iterdir()})))

    def test_r15_pdf_csv_json_and_hash_provenance(self):
        with tempfile.TemporaryDirectory() as td,patch.dict(os.environ,{"SLURM_JOB_ID":"fixture"}):
            root=Path(td);source=root/"analysis";output=root/"figures";self.write_analysis(source)
            self.assertEqual(plotter.main(["--analysis-root",str(source),"--output-root",str(output)]),0)
            rows=json.loads((output/"round-curves.json").read_text());self.assertEqual({r["round"] for r in rows},set(range(1,16)))
            instantaneous=json.loads((output/"supplement-instantaneous-correctness.json").read_text())
            self.assertEqual({r["round"] for r in instantaneous},set(range(16)))
            self.assertIn("per_seed_means",rows[0]);self.assertIn("input_sha256",rows[0])
            self.assertIn("lower_percent",rows[0]);self.assertIn("upper_percent",rows[0])
            self.assertGreater((output/"round-curves.pdf").stat().st_size,1000)
            self.assertTrue((output/"round-curves.csv").exists());self.assertTrue((output/"supplement-instantaneous-correctness.pdf").exists())
            provenance=json.loads((output/"provenance.json").read_text())
            self.assertEqual(provenance["num_states"],16)
            self.assertEqual(provenance["inputs"]["games.csv"],analysis.digest(source/"games.csv"))

    def test_incomplete_and_changed_hashes_block_plots(self):
        with tempfile.TemporaryDirectory() as td,patch.dict(os.environ,{"SLURM_JOB_ID":"fixture"}),contextlib.redirect_stderr(io.StringIO()):
            root=Path(td);source=root/"analysis";output=root/"figures";self.write_analysis(source,complete=False)
            with self.assertRaises(SystemExit):plotter.main(["--analysis-root",str(source),"--output-root",str(output)])
            self.assertFalse(output.exists())
            complete=root/"complete";self.write_analysis(complete)
            with (complete/"games.csv").open("a") as stream:stream.write("\n")
            with self.assertRaises(SystemExit):plotter.main(["--analysis-root",str(complete),"--output-root",str(output)])
            self.assertFalse(output.exists())


if __name__=="__main__":unittest.main()
