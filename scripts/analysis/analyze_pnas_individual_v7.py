"""Validate and summarize explicit V7 cohorts; optionally refit trusted policies.

Scanning an explicitly supplied raw root discovers artifacts, not membership:
membership is checked against the registered family, model, seed and support.
No historical cohort, generated pseudocode, API or model server is used.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
from typing import Any

from consensus_dynamics import pnas_individual_v7 as v7
from consensus_dynamics.validation import ValidationError, validate_artifact
from consensus_dynamics.vllm_model_registry import VLLM_MODEL_SPECS

ENGINE_DESIGNS={"baseline":v7.BASELINE_DESIGN,"baseline-remaining":v7.REMAINING_BASELINE_DESIGN,
    "memory":v7.MEMORY_DESIGN,"scripted-mixtures":v7.MIXTURE_DESIGN,
    "disclosed-mixtures":v7.DISCLOSED_DESIGN,"gemma-luna-mixtures":v7.HYBRID_DESIGN,
    "risk-random-mixtures":v7.RISK_RANDOM_DESIGN,
    "clues":v7.BASELINE_DESIGN,"caution-punishment":v7.BASELINE_DESIGN,"ablations":v7.BASELINE_DESIGN,
    "baseline-repeat":None,"other-models":None,
    "population-20":v7.POPULATION_DESIGNS[20],"population-30":v7.POPULATION_DESIGNS[30]}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def model_key(identifier: str) -> str:
    if identifier in v7.MODEL_KEYS:return identifier
    for key, spec in VLLM_MODEL_SPECS.items():
        if identifier == spec.served_model:return key
    raise ValueError(f"model is not in the V7 roster: {identifier}")


def collect(roots: list[Path], family: str, models: tuple[str, ...] | None = None):
    spec=v7.family(family);seeds=v7.seeds_for_family(family)
    allowed_models=set(models or spec.models)
    if not allowed_models.issubset(spec.models):raise ValueError("model is outside registered family")
    accepted=[];invalid=[];seen={};paths=set()
    for root in roots:
        if not root.exists():continue
        candidates=[root] if root.is_file() else root.rglob("*.json")
        for candidate in candidates:
            path=candidate.resolve()
            if path in paths:continue
            paths.add(path)
            try:data=json.loads(path.read_text())
            except (ValueError,UnicodeError,OSError):continue
            if not isinstance(data,dict) or not {"config","rounds","seed"}.issubset(data):continue
            config=data.get("config",{})
            try:
                from consensus_dynamics import pnas_v7_controls as controls
                artifact_kind=controls.classify_v7_artifact(data)
                if artifact_kind=="custom-game":
                    row=controls.load_custom_game_record(path)
                    if row["family"]!=family or row["model"] not in allowed_models:
                        raise ValueError("custom game is outside the selected family/model")
                    row.update(task_id=data["task_id"],protocol_design=config["protocol_variant"])
                    identity=(row["protocol"],data["task_id"])
                    if identity in seen:raise RuntimeError(f"duplicate valid V7 completion: {seen[identity]} and {path}")
                    seen[identity]=str(path);accepted.append(row);continue
                if family not in ENGINE_DESIGNS:raise ValueError("canonical artifact is outside the selected control family")
                if config.get("prompt_version")!="v7":raise ValueError("parent/artifact is not explicitly V7")
                if config.get("protocol_variant")!=ENGINE_DESIGNS[family]:raise ValueError("protocol design does not match selected family")
                model=model_key(config["model"])
                if model not in allowed_models:raise ValueError("model not selected for this cohort")
                if config.get("num_agents")!=spec.population_size:raise ValueError("population does not match family")
                support=config.get("initial_correct_support")
                if support not in spec.supports or data["seed"] not in seeds:raise ValueError("unregistered support/seed cell")
                condition=config.get("prompt_condition") or config.get("memory_condition") or config.get("role_disclosure")
                allowed_conditions=("random","majority") if family=="disclosed-mixtures" else spec.conditions
                if condition not in allowed_conditions:raise ValueError("condition does not belong to selected family")
                validate_artifact(data,label=str(path))
                rep=seeds.index(data["seed"])+(11 if family=="baseline-repeat" else 1)
                majority=tuple(config.get("majority_follower_indices",[]));random=tuple(config.get("random_agent_indices",[]))
                assignments=tuple(sorted(config.get("agent_models",{}).items()))
                identity=(model,condition,spec.population_size,support,data["seed"],majority,random,assignments)
                if identity in seen:raise RuntimeError(f"duplicate valid V7 completion: {seen[identity]} and {path}")
                seen[identity]=str(path)
                accepted.append(dict(path=str(path),sha256=digest(path),model=model,support=support,
                    replicate=rep,seed=data["seed"],condition=condition,population_size=spec.population_size,
                    task_id=f"{model}/support-{support:02d}/rep-{rep:02d}" if family in ("baseline","baseline-remaining") else path.stem,
                    protocol_design=config.get("protocol_variant"),family=family,protocol=data["protocol"],game=data))
            except ValidationError as exc:
                invalid.append(dict(path=str(path),sha256=digest(path),error=str(exc)))
            except RuntimeError:raise
            except (ValueError,KeyError,TypeError) as exc:
                invalid.append(dict(path=str(path),sha256=digest(path),error=str(exc)))
    accepted.sort(key=lambda r:(r["model"],r["condition"] or "",r["support"],r["replicate"],r["path"]))
    return accepted,invalid


def collect_probes(roots):
    from consensus_dynamics import pnas_v7_controls as controls
    rows=[];invalid=[];seen={};paths=set()
    for root in roots:
        candidates=[root] if root.is_file() else root.rglob("*.json") if root.exists() else ()
        for candidate in candidates:
            path=candidate.resolve()
            if path in paths:continue
            paths.add(path)
            try:record=json.loads(path.read_text())
            except (OSError,ValueError,UnicodeError):continue
            if not isinstance(record,dict) or record.get("artifact_schema")!="pnas_v7_belief_probe_v1":continue
            try:
                task=record["task"];ref=record["parent"]
                parent_path=Path(ref["path"])
                if not parent_path.is_absolute() or digest(parent_path)!=ref["sha256"]:
                    raise ValueError("probe parent artifact path/hash differs")
                parent_game=json.loads(parent_path.read_text())
                meta={"task_id":ref["task_id"],"model":task["model"],"support":task["support"],
                      "replicate":task["replicate"],"seed":task["seed"]}
                parent={"task_id":ref["task_id"],"meta":meta,"path":str(parent_path),
                        "sha256":ref["sha256"],"game":parent_game}
                controls.validate_probe_artifact(record,parent,treatment=record["treatment"])
                row=controls.probe_analysis_record(record,path=path,sha256=digest(path))
                identity=(row["protocol"],row["task_id"])
                if identity in seen:raise RuntimeError(f"duplicate valid V7 probe: {seen[identity]} and {path}")
                seen[identity]=str(path);rows.append(row)
            except RuntimeError:raise
            except (ValueError,TypeError,KeyError,OSError) as exc:
                invalid.append(dict(path=str(path),sha256=digest(path),error=str(exc)))
    return rows,invalid


def selected_control_schedule(roots,family):
    from consensus_dynamics import pnas_v7_controls as controls
    expected=set();definitions=[];paths=set()
    for root in roots:
        candidates=[root] if root.is_file() else root.rglob("definition.json") if root.exists() else ()
        for candidate in candidates:
            path=candidate.resolve()
            if path in paths:continue
            paths.add(path)
            try:data=json.loads(path.read_text())
            except (OSError,ValueError,UnicodeError):continue
            if data.get("kind")!=family or data.get("prompt_version")!="v7":continue
            result=controls.validated_saved_schedule(path)
            protocol=v7.protocol_id(family=result["protocol_design"])
            cells={(protocol,task_id) for task_id in result["task_ids"]}
            if expected & cells:raise ValueError("duplicate task selection in saved V7 control definitions")
            expected.update(cells);definitions.append(result)
    return expected,definitions


def score(records):
    games=[];rounds=[]
    for row in records:
        game=row["game"];config=game["config"];source=game["source_index"];correct=game["correct_bit"]
        scripted=set(config.get("majority_follower_indices",[]))|set(config.get("random_agent_indices",[]))
        groups={}
        assignments=config.get("agent_models",{})
        for agent in range(config["num_agents"]):
            if agent==source or agent in scripted:continue
            if "focal_agent" in config and agent!=config["focal_agent"]:continue
            label=model_key(assignments.get(str(agent),config["model"]))
            groups.setdefault(label,[]).append(agent)
        for label,agents in groups.items():
            total=0;consensus=0
            base={key:value for key,value in row.items() if key not in ("game",)}
            base.update(scored_model=label,group_size=len(agents),k_m=len(config.get("majority_follower_indices",[])),
                        k_r=len(config.get("random_agent_indices",[])),
                        k_l=sum(model_key(assignments.get(str(a),config["model"]))=="gpt-6-luna"
                            for a in range(config["num_agents"]) if a!=source)
                            if len(set(assignments.values()))>1 else 0)
            for r, state in enumerate(game["rounds"]):
                total+=sum(state["votes"][a]==correct for a in agents)
                consensus+=int(all(v==correct for v in state["votes"]))
                rounds.append({**base,"round":r,"individual_correctness":100*sum(state["votes"][a]==correct for a in agents)/len(agents),
                    "cumulative_individual_correctness":100*total/((r+1)*len(agents)),
                    "cumulative_correct_consensus":100*consensus/(r+1)})
            cic=100*total/(15*len(agents))
            games.append({**base,"cic_percent":cic,"correct_consensus_percent":100*consensus/15,
                "signed_payoff_per_agent":2*total/len(agents)-15,
                "estimated_api_cost_usd":game["summary"].get("total_estimated_cost_usd")})
    return games,rounds


def summarize(games, supports):
    groups={}
    for row in games:
        key=(row["scored_model"],row["condition"],row["population_size"],row["k_r"],row["k_m"],row.get("k_l",0),row["group_size"])
        groups.setdefault(key,[]).append(row)
    result=[]
    for key,rows in sorted(groups.items(),key=lambda x:str(x[0])):
        by_support={s:[r["cic_percent"] for r in rows if r["support"]==s] for s in supports}
        support_means={s:statistics.mean(values) if values else None for s,values in by_support.items()}
        mean=statistics.mean(support_means.values()) if all(v is not None for v in support_means.values()) else None
        blocks=[]
        for seed in sorted({r["seed"] for r in rows}):
            bundle=[r for r in rows if r["seed"]==seed]
            if {r["support"] for r in bundle}==set(supports):
                blocks.append(statistics.mean(statistics.mean(r["cic_percent"] for r in bundle if r["support"]==s) for s in supports))
        sem=statistics.stdev(blocks)/math.sqrt(len(blocks)) if len(blocks)>1 else None
        result.append(dict(zip(("model","condition","population_size","k_r","k_m","k_l","group_size"),key),
            valid_games=len(rows),mean_cic_percent=mean,seed_sem_percent=sem,
            complete_seed_blocks=len(blocks),support_means=support_means,
            weighting="equal starting supports; source and scripted agents excluded"))
    return result


def summarize_probes(probes):
    from collections import Counter
    groups={}
    for row in probes:
        key=(row["model"],row["condition"],row["question"],row["support"],row["trend"],row["post_switch_status"])
        groups.setdefault(key,[]).append(row)
    result=[]
    for key,rows in sorted(groups.items(),key=lambda item:str(item[0])):
        values=[row["answer_value"] for row in rows]
        numeric=all(type(value) in (int,float) for value in values)
        result.append(dict(zip(("model","condition","question","support","trend","post_switch_status"),key),
            responses=len(rows),mean_answer=statistics.mean(values) if numeric else None,
            answer_counts=dict(Counter(str(value) for value in values)),
            parent_games=len({row["parent_task_id"] for row in rows})))
    return result


def write_csv(path,rows):
    with path.open("w",newline="") as stream:
        if not rows:return
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader()
        writer.writerows({k:json.dumps(v,sort_keys=True) if isinstance(v,(dict,list,tuple)) else v for k,v in row.items()} for row in rows)


def fit_policy(records, *, simulate=False):
    """Freeze the historical split, family and draws; never execute elicited text."""
    import numpy as np
    from model.fitting import gemma4_deterministic_initial_policy_v1 as policy
    selected=[r for r in records if r["model"]=="gemma4-31b" and r["condition"] is None and r["support"] in v7.SUPPORTS]
    if {(r["support"],r["replicate"]) for r in selected}!={(s,r) for s in v7.SUPPORTS for r in range(1,11)} or len(selected)!=40:
        raise ValueError("fitting requires all 40 unique V7 Gemma baseline games")
    histories=[];metadata=[]
    for row in selected:
        game=row["game"];source=game["source_index"]
        order=[source]+[a for a in range(10) if a!=source]
        histories.append([[int(state["votes"][a]==game["correct_bit"]) for a in order] for state in game["rounds"]])
        metadata.append(dict(game=row["path"],support=row["support"],replicate=row["replicate"],seed=row["seed"]))
    all_rows=policy.replay(np.asarray(histories),metadata,[tuple(range(1,10))]*40)
    training={1,2,4,8,10};evaluation={3,5,6,7,9}
    fit_rows=[row for row in all_rows if row["replicate"] in training]
    if len(fit_rows)!=2520:raise ValueError("training action accounting changed")
    try:
        fit=policy.fit(fit_rows)
    except ValueError as exc:
        return {"status":"unsupported_behavior","reason":str(exc),"family":"gemma4_deterministic_initial_policy_v1",
                "training_replicates":sorted(training),"evaluation_replicates":sorted(evaluation)},[]
    fits={"full":fit};deletions={}
    heldout={}
    for condition in policy.REDUCTIONS:
        rows=policy.replay(np.asarray(histories),metadata,[tuple(range(1,10))]*40,condition=condition)
        chosen=[row for row in rows if row["replicate"] in training]
        fits[condition]=policy.fit(chosen,condition=condition)
        deletions[condition]={str(seed):policy.fit([r for r in chosen if r["replicate"]!=seed],condition=condition)
                             for seed in sorted(training)}
        predictions=policy.predict([r for r in rows if r["replicate"] in evaluation],fits[condition])
        heldout[condition]={}
        for phase in ("all",*sorted({r["phase"] for r in predictions})):
            selected_predictions=[r for r in predictions if phase=="all" or r["phase"]==phase]
            if not selected_predictions:continue
            losses=[r["log_loss"] for r in selected_predictions]
            impossible=sum(not math.isfinite(value) for value in losses)
            heldout[condition][phase]={"actions":len(losses),
                "mean_log_loss":statistics.mean(losses) if not impossible else None,
                "log_loss_status":"infinite" if impossible else "finite",
                "zero_probability_actions":impossible,
                "mean_brier":statistics.mean(r["brier"] for r in selected_predictions)}
    report={"status":"complete","family":fit["family"],"training_replicates":sorted(training),
            "evaluation_replicates":sorted(evaluation),"training_actions":len(fit_rows),
            "fits":fits,"delete_one_training_seed_fits":deletions,
            "heldout_actions":sum(r["replicate"] in evaluation for r in all_rows),
            "heldout_metrics":heldout,
            "uncertainty":"delete one training-seed block; point simulations also report conditional Monte Carlo SE"}
    simulations=[]
    if simulate:
        cache={}
        def simulate_one(record,condition,fold,support,mask="full",kr=0,km=0):
            key=(condition,fold,support,mask,kr,km)
            if key in cache:return cache[key]
            seed=2026103000+support
            history,exposure=policy.simulate(record,support,5000,seed,mask=mask,k_r=kr,k_m=km,randomized=True)
            rewards=100*np.mean(history[:,:,1+kr+km:],axis=(1,2))
            result=dict(condition=condition,fold=fold,mask=mask,k_r=kr,k_m=km,support=support,
                rollouts=5000,seed=seed,mean_cic_percent=float(np.mean(rewards)),
                conditional_mcse_percent=float(np.std(rewards,ddof=1)/np.sqrt(5000)),exposure=exposure)
            cache[key]=result
            return result
        for condition,record in fits.items():
            for support in v7.SUPPORTS:simulations.append(simulate_one(record,condition,"point",support))
            for fold,record in deletions[condition].items():
                for support in v7.SUPPORTS:simulations.append(simulate_one(record,condition,fold,support))
        for mask in policy.MASKS:
            for support in v7.SUPPORTS:simulations.append(simulate_one(fit,"full","point",support,mask=mask))
        for kr in range(9):
            for km in range(9-kr):
                for support in v7.SUPPORTS:
                    simulations.append(simulate_one(fit,"full","point",support,kr=kr,km=km))
        # Figure 5A majority-followers curve also has training-fit uncertainty.
        for fold,record in deletions["full"].items():
            for km in range(9):
                for support in v7.SUPPORTS:simulations.append(simulate_one(record,"full",fold,support,km=km))
        simulations=list(cache.values())
    return report,simulations


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw-root",type=Path,nargs="+",required=True)
    p.add_argument("--family",choices=tuple(v7.FAMILY_BY_KEY),default="baseline")
    p.add_argument("--models",nargs="+",choices=v7.MODEL_KEYS)
    p.add_argument("--output-root",type=Path)
    p.add_argument("--write",action="store_true")
    p.add_argument("--fit",action="store_true");p.add_argument("--simulate",action="store_true")
    args=p.parse_args(argv);v7.check_prompt_contract()
    if args.models and not set(args.models).issubset(v7.family(args.family).models):
        p.error("selected model is outside the registered family")
    if (args.fit or args.simulate) and args.family!="baseline":p.error("fit the forty-cell baseline family only")
    if (args.fit or args.simulate) and not os.environ.get("SLURM_JOB_ID"):
        p.error("policy fitting and simulations run only on a CPU Slurm node")
    probes=[]
    if args.family=="belief-probes":
        probes,invalid=collect_probes(args.raw_root);records=[];games=[];rounds=[]
        summary=summarize_probes(probes)
    else:
        records,invalid=collect(args.raw_root,args.family,tuple(args.models) if args.models else None)
        games,rounds=score(records);summary=summarize(games,v7.family(args.family).supports)
    expected=v7.family(args.family).games
    if args.models and expected is not None:expected=expected*len(args.models)//len(v7.family(args.family).models)
    definitions=[];missing=[]
    observed=len(probes) if args.family=="belief-probes" else len(records)
    if args.family in ("scripted-parents","fixed-shadow","arrivals","withdrawals","belief-probes"):
        expected_cells,definitions=selected_control_schedule(args.raw_root,args.family)
        actual_cells={(row["protocol"],row["task_id"]) for row in (probes if args.family=="belief-probes" else records)}
        if actual_cells-expected_cells:raise ValueError("valid control artifacts are outside the supplied saved task definitions")
        missing=sorted(expected_cells-actual_cells)
        if v7.family(args.family).dynamic:expected=len(expected_cells) if definitions else None
    complete=expected==observed and not missing
    coverage=dict(family=args.family,prompt_version="v7",expected_games=expected,
                  valid_games=len(records),valid_probes=len(probes),invalid_artifacts=invalid,
                  selected_definitions=definitions,missing_tasks=missing,
                  status="complete" if complete else "incomplete")
    if args.family=="belief-probes":
        coverage["expected_probes"]=coverage.pop("expected_games")
    inputs=[{key:value for key,value in row.items() if key!="game"} for row in records]
    if probes:inputs=probes
    manifest=dict(campaign_family=v7.CAMPAIGN_FAMILY,prompt_version="v7",objective="individual",kind=args.family,
                  status=coverage["status"],protocol_design=ENGINE_DESIGNS.get(args.family),inputs=inputs)
    fitted,simulations=(fit_policy(records,simulate=args.simulate) if args.fit or args.simulate else (None,[]))
    if args.write:
        if args.output_root is None:p.error("--write requires a fresh --output-root")
        args.output_root.mkdir(parents=True,exist_ok=False)
        for name,value in (("cohort-manifest.json",manifest),("coverage.json",coverage)):
            (args.output_root/name).write_text(json.dumps(value,indent=2)+"\n")
        for name,rows in (("games.csv",games),("rounds.csv",rounds),("summary.csv",summary),("simulations.csv",simulations),("probes.csv",probes)):
            write_csv(args.output_root/name,rows)
        if fitted:(args.output_root/"fitted-policy.json").write_text(json.dumps(fitted,indent=2)+"\n")
        repository=Path(v7.__file__).resolve().parents[1]
        source_paths=["consensus_dynamics/pnas_individual_v7.py","consensus_dynamics/pnas_individual_v7_contract.json",
                      "consensus_dynamics/experiment.py","consensus_dynamics/validation.py"]
        if fitted:source_paths += ["model/fitting/gemma4_deterministic_initial_policy_v1.py",
            "model/fitting/gemma4_first_decision_policy_v1.py","model/fitting/gemma4_compact_policy_v1.py"]
        provenance=dict(source_sha256=digest(Path(__file__)),prompt_contract=v7.prompt_contract(),
                        sources={name:digest(repository/name) for name in source_paths},
                        outputs={path.name:digest(path) for path in args.output_root.iterdir() if path.is_file()})
        (args.output_root/"provenance.json").write_text(json.dumps(provenance,indent=2)+"\n")
    print(json.dumps({"coverage":coverage,"summary":summary,"fit_status":fitted and fitted["status"]},indent=2))
    return 0 if coverage["status"]=="complete" else 1


if __name__=="__main__":raise SystemExit(main())
