"""V8 Figure 5D: native paired caution-by-random-role interaction.

Select 160 caution/random games, 180 random-only baseline games and 20
homogeneous caution controls. The 200 controls are reused observations.
Incomplete selected cohorts have audit outputs, never fitted or plotted values.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import statistics

from consensus_dynamics import pnas_individual_v8 as v8
from consensus_dynamics.paths import REPOSITORY_ROOT
from scripts.analysis import analyze_pnas_individual_v8 as saved

ANALYSIS_ID="pnas_v8_figure5d_paired_interaction_v1"
FAMILIES={"risk":"risk-random-mixtures","scripted":"scripted-mixtures","caution":"caution-punishment"}
REPLICATES=tuple(range(1,6))
SUPPORTS=v8.SUPPORTS
EXPECTED_COUNTS={"risk":160,"scripted":180,"caution":20}


def expected_cells(kind):
    counts=range(1,9) if kind=="risk" else range(9) if kind=="scripted" else (0,)
    return {(kind,k,s,r) for k in counts for s in SUPPORTS for r in REPLICATES}


def selected_paths(roots,kind):
    """Filter the registered dependency slice before native validation.

    Unselected mixture cells need not be complete; even duplicate valid cells
    outside the selected slice cannot add an observation to this analysis.
    """
    selected=[];ignored=[];foreign=[];seen=set()
    for root in roots:
        candidates=[root] if root.is_file() else root.rglob("*.json") if root.exists() else ()
        for candidate in candidates:
            path=candidate.resolve()
            if path in seen:continue
            seen.add(path)
            try:game=json.loads(path.read_text())
            except (ValueError,UnicodeError,OSError):continue
            if not isinstance(game,dict) or not {"config","rounds","seed"}.issubset(game):continue
            cfg=game.get("config")
            if not isinstance(cfg,dict):selected.append(path);continue
            if cfg.get("prompt_version")!="v8":
                selected.append(path);foreign.append(dict(path=str(path),sha256=saved.digest(path),prompt_version=cfg.get("prompt_version")));continue
            replicate=v8.SEEDS.index(game["seed"])+1 if game["seed"] in v8.SEEDS else None
            common=cfg.get("initial_correct_support") in SUPPORTS and replicate in REPLICATES
            try:kr=len(cfg.get("random_agent_indices",[]));km=len(cfg.get("majority_follower_indices",[]))
            except TypeError:selected.append(path);continue
            wanted=(kind=="risk" or (common and km==0 and kr in range(9) and kind=="scripted")
                    or (common and cfg.get("prompt_condition")=="v8_caution" and kind=="caution"))
            if wanted:selected.append(path)
            else:ignored.append(dict(path=str(path),sha256=saved.digest(path),reason="outside prespecified Figure5D dependency slice"))
    return selected,ignored,foreign


def collect_selected(roots,kind):
    paths,ignored,foreign=selected_paths(roots,kind)
    records,invalid=saved.collect(paths,FAMILIES[kind],("gemma4-31b",))
    actual=set()
    for record in records:
        cfg=record["game"]["config"];kr=len(cfg.get("random_agent_indices",[]))
        cell=(kind,kr,record["support"],record["replicate"])
        if cell not in expected_cells(kind):raise ValueError("native completion is outside the selected Figure5D slice")
        if cell in actual:raise RuntimeError("duplicate valid selected Figure5D completion")
        actual.add(cell)
    return records,dict(kind=kind,expected=EXPECTED_COUNTS[kind],valid=len(records),missing=sorted(expected_cells(kind)-actual),
        invalid_artifacts=invalid,foreign_artifacts=foreign,ignored_artifacts=ignored)


def validate_pairing(records):
    """Pin initialization, role/coin namespaces and checkpoint before contrasts."""
    indexed={}
    revisions=set()
    for kind,rows in records.items():
        for row in rows:
            game=row["game"];cfg=game["config"];kr=len(cfg.get("random_agent_indices",[]))
            revision=cfg.get("execution_metadata",{}).get("model_revision")
            if not isinstance(revision,str) or not revision:raise ValueError("paired inputs require explicit native checkpoint revision")
            revisions.add(revision);indexed[kind,kr,row["support"],row["replicate"]]=row
    if len(revisions)!=1:raise ValueError("selected Figure5D inputs have different checkpoint revisions")
    for support in SUPPORTS:
        for replicate in REPLICATES:
            baseline=indexed["scripted",0,support,replicate]["game"]
            def assignment(game):return (game["source_index"],game["correct_bit"],game["rounds"][0]["votes"])
            anchor=assignment(baseline)
            for kind in FAMILIES:
                counts=range(1,9) if kind=="risk" else range(9) if kind=="scripted" else (0,)
                for kr in counts:
                    game=indexed[kind,kr,support,replicate]["game"]
                    if assignment(game)!=anchor:raise ValueError("paired source, latent correct opinion or assigned R0 differs")
                    if kr:
                        control=indexed["scripted",kr,support,replicate]["game"]
                        keys=("random_agent_indices","random_agent_policy","random_role_seed_scheme","random_action_seed_scheme")
                        if any(game["config"].get(key)!=control["config"].get(key) for key in keys):
                            raise ValueError("paired random roles or random-policy namespaces differ")
    return next(iter(revisions))


def estimate(values, *, field="mean_percent", units="percent"):
    if set(values)!=set(REPLICATES):raise ValueError("Figure5D estimates require all five paired seed blocks")
    mean=statistics.mean(values.values());sem=statistics.stdev(values.values())/math.sqrt(5)
    return {field:mean,"sem_"+units:sem,"lower_"+units:mean-sem,"upper_"+units:mean+sem,
        "seed_blocks":5,"per_seed_values":{str(rep):values[rep] for rep in REPLICATES},"supports":list(SUPPORTS),
        "replication_unit":"paired original replicate seed block; supports averaged equally within seed",
        "uncertainty_method":"sample stdev of five seed-block values / sqrt(5)"}


def compute_interactions(games):
    """Pair before uncertainty; marginal CIC whiskers are not contrast errors."""
    indexed={}
    for row in games:
        arm=row["arm"];key=(arm,int(row["k_r"]),int(row["support"]),int(row["replicate"]))
        if key in indexed:raise ValueError("duplicate selected score cell")
        indexed[key]=row
    expected={(arm,k,s,r) for arm in ("baseline","caution") for k in range(9) for s in SUPPORTS for r in REPLICATES}
    if set(indexed)!=expected:raise ValueError("paired interaction requires exactly 360 selected native scores")
    blocks={};block_rows=[];means=[]
    for arm in ("baseline","caution"):
        for kr in range(9):
            values={rep:statistics.mean(float(indexed[arm,kr,s,rep]["cic_percent"]) for s in SUPPORTS) for rep in REPLICATES}
            blocks[arm,kr]=values
            block_rows.extend(dict(arm=arm,k_r=kr,replicate=rep,seed=v8.SEEDS[rep-1],cic_percent=value,games=4,
                supports=list(SUPPORTS)) for rep,value in values.items())
            means.append(dict(arm=arm,k_r=kr,gemma_agents=9-kr,raw_games=20,**estimate(values)))
    interactions=[];paired=[];cell_pairs=[];deltas={}
    for kr in range(1,9):
        values={rep:(blocks["caution",kr][rep]-blocks["caution",0][rep])-
                      (blocks["baseline",kr][rep]-blocks["baseline",0][rep]) for rep in REPLICATES}
        deltas[kr]=values
        interactions.append(dict(k_r=kr,**estimate(values,field="interaction_pp",units="pp")))
        for rep,value in values.items():
            paired.append(dict(k_r=kr,replicate=rep,seed=v8.SEEDS[rep-1],
                caution_k=blocks["caution",kr][rep],caution_0=blocks["caution",0][rep],
                baseline_k=blocks["baseline",kr][rep],baseline_0=blocks["baseline",0][rep],
                interaction_pp=value,supports=list(SUPPORTS),paired_support_cells=4))
            for support in SUPPORTS:
                references={name:indexed[arm,k,support,rep] for name,arm,k in
                    (("caution_k","caution",kr),("caution_0","caution",0),("baseline_k","baseline",kr),("baseline_0","baseline",0))}
                cell_pairs.append(dict(k_r=kr,support=support,replicate=rep,seed=v8.SEEDS[rep-1],
                    interaction_pp=references["caution_k"]["cic_percent"]-references["caution_0"]["cic_percent"]-
                        references["baseline_k"]["cic_percent"]+references["baseline_0"]["cic_percent"],
                    inputs={name:{field:row[field] for field in ("path","sha256","source_id")} for name,row in references.items()}))
    overall=estimate({rep:statistics.mean(deltas[k][rep] for k in range(1,9)) for rep in REPLICATES},field="interaction_pp",units="pp")
    return dict(cic_summary=means,seed_blocks=block_rows,interactions=interactions,paired_seed_blocks=paired,
                paired_support_cells=cell_pairs,overall_interaction=overall)


def analyze(risk_roots,scripted_roots,caution_roots):
    records={};audits={}
    for kind,roots in (("risk",risk_roots),("scripted",scripted_roots),("caution",caution_roots)):
        records[kind],audits[kind]=collect_selected(roots,kind)
    complete=all(not audit["missing"] and not audit["foreign_artifacts"] for audit in audits.values())
    coverage=dict(analysis_id=ANALYSIS_ID,prompt_version="v8",num_states=16,decision_rounds=15,
        scoring_start_round=v8.SCORING_START_ROUND,scored_rounds=v8.NUM_SCORED_ROUNDS,
        expected_selected_artifacts=360,new_risk_games=160,reused_control_games=200,
        valid_selected_artifacts=sum(len(rows) for rows in records.values()),slices=audits,status="complete" if complete else "incomplete")
    inputs=[];games=[]
    for kind,rows in records.items():
        scored,_=saved.score(rows)
        for row in scored:
            if row["scored_model"]!="gemma4-31b" or row["group_size"]!=9-row["k_r"] or row["k_m"]:
                raise ValueError("Figure5D denominator must contain only the remaining Gemma participants")
            games.append({**row,"arm":"baseline" if kind=="scripted" else "caution","input_slice":kind})
        inputs.extend({key:value for key,value in row.items() if key!="game"} for row in rows)
    result=None
    if complete:
        coverage["checkpoint_revision"]=validate_pairing(records)
        coverage["pairing_checks"]={key:True for key in ("source","correct_opinion","assigned_R0","random_role_indices",
            "random_role_seed_namespace","random_action_seed_namespace","checkpoint_revision")}
        result=compute_interactions(games)
    return coverage,inputs,games,result


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    for kind in FAMILIES:parser.add_argument("--"+kind+"-raw-root",type=Path,nargs="+",required=True)
    parser.add_argument("--output-root",type=Path);parser.add_argument("--write",action="store_true")
    args=parser.parse_args(argv)
    if not os.environ.get("SLURM_JOB_ID"):parser.error("native saved-data Figure5D analysis runs on a CPU Slurm node")
    if args.write and args.output_root is None:parser.error("--write requires a fresh --output-root")
    v8.check_prompt_contract()
    coverage,inputs,games,result=analyze(args.risk_raw_root,args.scripted_raw_root,args.caution_raw_root)
    if args.write:
        args.output_root.mkdir(parents=True,exist_ok=False)
        manifest=dict(analysis_id=ANALYSIS_ID,prompt_version="v8",status=coverage["status"],num_states=16,decision_rounds=15,
            scoring_start_round=v8.SCORING_START_ROUND,scored_rounds=v8.NUM_SCORED_ROUNDS,
            expected_selected_artifacts=360,inputs=inputs,control_games_reused=200,new_risk_games=160,
            interaction="[CIC(caution,k)-CIC(caution,0)]-[CIC(baseline,k)-CIC(baseline,0)]",
            primary_unit="five paired seed blocks after equal averaging supports1–4",score="100*correct Gemma decision-round states/(15*(9-k_r))")
        for name,value in (("coverage.json",coverage),("cohort-manifest.json",manifest)):
            (args.output_root/name).write_text(json.dumps(value,indent=2)+"\n")
        saved.write_csv(args.output_root/"games.csv",games)
        if result:
            for key in ("cic_summary","seed_blocks","interactions","paired_seed_blocks","paired_support_cells"):
                saved.write_csv(args.output_root/(key.replace("_","-")+".csv"),result[key])
            (args.output_root/"summary.json").write_text(json.dumps(result,indent=2)+"\n")
        sources=(Path(__file__),Path(saved.__file__),REPOSITORY_ROOT/"consensus_dynamics/pnas_individual_v8.py",
            REPOSITORY_ROOT/"consensus_dynamics/pnas_individual_v8_contract.json",REPOSITORY_ROOT/"consensus_dynamics/experiment.py",
            REPOSITORY_ROOT/"consensus_dynamics/validation.py")
        provenance=dict(analysis_id=ANALYSIS_ID,prompt_version="v8",num_states=16,decision_rounds=15,
            sources={str(path):saved.digest(path) for path in sources},
            selected_artifacts={row["path"]:row["sha256"] for row in inputs},
            outputs={path.name:saved.digest(path) for path in args.output_root.iterdir() if path.is_file()},
            model_calls=0,new_games_created=0,control_games_reused=200)
        (args.output_root/"provenance.json").write_text(json.dumps(provenance,indent=2)+"\n")
    print(json.dumps(coverage,indent=2))
    return 0 if coverage["status"]=="complete" else 1


if __name__=="__main__":raise SystemExit(main())
