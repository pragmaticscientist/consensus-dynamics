"""Validate and summarize explicit V8 cohorts; optionally refit trusted policies.

Scanning an explicitly supplied raw root discovers artifacts, not membership:
membership is checked against the registered family, model, seed and support.
No historical cohort, generated pseudocode, API or model server is used.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import replace
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
from typing import Any

from consensus_dynamics import pnas_individual_v8 as v8
from consensus_dynamics.paths import REPOSITORY_ROOT
from consensus_dynamics.pnas_v8_figure5_extension import EXTENSIONS
from consensus_dynamics.validation import ValidationError, validate_artifact
from consensus_dynamics.vllm_model_registry import VLLM_MODEL_SPECS

ENGINE_DESIGNS={"baseline":v8.BASELINE_DESIGN,"baseline-remaining":v8.REMAINING_BASELINE_DESIGN,
    "memory":v8.MEMORY_DESIGN,"scripted-mixtures":v8.MIXTURE_DESIGN,
    "disclosed-mixtures":v8.DISCLOSED_DESIGN,"gemma-luna-mixtures":v8.HYBRID_DESIGN,
    "risk-random-mixtures":v8.RISK_RANDOM_DESIGN,
    "clues":v8.BASELINE_DESIGN,"caution-punishment":v8.BASELINE_DESIGN,"ablations":v8.BASELINE_DESIGN,
    "other-models":None, **{family:v8.POPULATION_DESIGNS[size]
                           for size,family in v8.POPULATION_FAMILIES.items()}}


# Each support union preserves the native design of its input games.
EXTENSION_UNIONS = {
    "scripted-mixtures-all": ("scripted-mixtures", "scripted"),
    "disclosed-mixtures-all": ("disclosed-mixtures", "disclosed"),
    "risk-random-mixtures-all": ("risk-random-mixtures", "risk_random"),
    "risk-majority-mixtures": ("risk-majority-mixtures", "risk_majority"),
    "caution-all": ("caution-punishment", "caution"),
}
for key, (base, kind) in EXTENSION_UNIONS.items():
    extension = next(design for design, (name, _) in EXTENSIONS.items() if name == kind)
    ENGINE_DESIGNS[key] = ((ENGINE_DESIGNS[base], extension)
                           if key != base else (extension,))


def conditions_for(family, spec):
    if family in ("disclosed-mixtures", "disclosed-mixtures-all"):
        return ("random", "majority")
    return spec.conditions


def native_design_for(family, support):
    allowed = ENGINE_DESIGNS[family]
    if family not in EXTENSION_UNIONS:
        return allowed
    extension = allowed[-1]
    return extension if support in EXTENSIONS[extension][1] else allowed[0]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def model_key(identifier: str) -> str:
    if identifier in v8.MODEL_KEYS:return identifier
    for key, spec in VLLM_MODEL_SPECS.items():
        if identifier == spec.served_model:return key
    raise ValueError(f"model is not in the V8 roster: {identifier}")


def analysis_spec(family):
    if family=="baseline-all":
        return replace(v8.family("baseline"),key="baseline-all",supports=(*v8.SUPPORTS,*v8.REMAINING_SUPPORTS),
                       purpose="Supplementary nine-support baseline union; primary comparison remains supports1–4")
    if family in EXTENSION_UNIONS:
        base, _ = EXTENSION_UNIONS[family]
        spec = v8.family(base)
        return replace(spec, key=family, supports=tuple(range(1, 10)), replicates=5,
                       conditions=("v8_caution",) if family == "caution-all" else spec.conditions)
    return v8.family(family)


def scientific_source_id(row):
    """Stable scientific identity across original/recovery paths and analyses."""
    if row["family"] not in ENGINE_DESIGNS:
        return f'v8/{row["protocol"]}/{row["task_id"]}'
    model,condition,support,replicate,kr,km,kl=canonical_cell(row)
    return f'v8/{row["family"]}/{model}/{condition or "baseline"}/support-{support:02d}/rep-{replicate:02d}/kr-{kr}/km-{km}/kl-{kl}'


def collect_baseline_all(roots,models=None):
    """Union the two disjoint native designs; other artifacts remain invalid."""
    grouped={"baseline":[],"baseline-remaining":[]};seen=set()
    for root in roots:
        candidates=[root] if root.is_file() else root.rglob("*.json") if root.exists() else ()
        for candidate in candidates:
            path=candidate.resolve()
            if path in seen:continue
            seen.add(path)
            try:data=json.loads(path.read_text())
            except (ValueError,UnicodeError,OSError):continue
            if not isinstance(data,dict) or not {"config","rounds","seed"}.issubset(data):continue
            config=data.get("config")
            selected="baseline-remaining" if isinstance(config,dict) and config.get("protocol_variant")==v8.REMAINING_BASELINE_DESIGN else "baseline"
            grouped[selected].append(path)
    accepted=[];invalid=[]
    for family,paths in grouped.items():
        rows,errors=collect(paths,family,models);accepted.extend(rows);invalid.extend(errors)
    accepted.sort(key=lambda row:(row["model"],row["support"],row["replicate"]))
    return accepted,invalid


def expected_canonical_cells(family, models=None):
    """Exact scientific cells, independent of filename and campaign recovery tags."""
    spec=analysis_spec(family)
    models=tuple(models or spec.models)
    cells=set()
    for model in models:
        for condition in conditions_for(family, spec):
            compositions=((0,0,0),)
            if family in ("scripted-mixtures", "scripted-mixtures-all"):
                compositions=tuple((kr,km,0) for kr in range(9) for km in range(9-kr))
            elif family in ("risk-random-mixtures", "risk-random-mixtures-all"):
                compositions=tuple((kr,0,0) for kr in range(1,9))
            elif family=="risk-majority-mixtures":
                compositions=tuple((0,km,0) for km in range(1,9))
            elif family in ("disclosed-mixtures", "disclosed-mixtures-all"):
                compositions=tuple((count,0,0) if condition=="random" else (0,count,0) for count in range(1,9))
            elif family=="gemma-luna-mixtures":compositions=tuple((0,0,kl) for kl in range(1,9))
            for support in spec.supports:
                for replicate in range(1,spec.replicates+1):
                    for kr,km,kl in compositions:cells.add((model,condition,support,replicate,kr,km,kl))
    return cells


def canonical_cell(row):
    cfg=row["game"]["config"]
    assignments=cfg.get("agent_models",{})
    kl=sum(model_key(assignments.get(str(a),cfg["model"]))=="gpt-6-luna"
           for a in range(cfg["num_agents"]) if a!=row["game"]["source_index"]) if row["family"]=="gemma-luna-mixtures" else 0
    return (row["model"],row["condition"],row["support"],row["replicate"],
            len(cfg.get("random_agent_indices",[])),len(cfg.get("majority_follower_indices",[])),kl)


def collect(roots: list[Path], family: str, models: tuple[str, ...] | None = None):
    if family=="rationale-probes":
        raise ValueError("Use python -m scripts.analysis.analyze_pnas_v8_rationale --root ROOT for retrospective reasons")
    if family=="baseline-all":return collect_baseline_all(roots,models)
    spec=analysis_spec(family)
    seeds=tuple(v8.SEEDS[:5]) if family in EXTENSION_UNIONS else v8.seeds_for_family(family)
    allowed_models=set(models or spec.models)
    if not allowed_models.issubset(spec.models):raise ValueError("model is outside registered family")
    if spec.held_for_review:raise ValueError("V8 prompt ablations are held for separate text review")
    expected_cells = expected_canonical_cells(family, tuple(allowed_models))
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
                if not isinstance(config,dict):raise ValueError("artifact config must be an object")
                from consensus_dynamics import pnas_v8_controls as controls
                artifact_kind=controls.classify_v8_artifact(data)
                if artifact_kind in ("custom-game", "observation-window"):
                    if artifact_kind=="custom-game":
                        row=controls.load_custom_game_record(path)
                    else:
                        task=data["task"]
                        meta={key:task.get(key) for key in ("model","support","replicate","seed")}
                        meta["task_id"]=data["task_id"]
                        schema=data["artifact_schema"]
                        validator=(controls.validate_support_cycle_observation_window if "support_cycle" in schema
                                   else controls.validate_withdrawal_observation_window if "withdrawal" in schema
                                   else controls.validate_arrival_observation_window)
                        validator(data,meta)
                        window_family="withdrawals" if "support_cycle" in schema or "withdrawal" in schema else "arrivals"
                        if window_family!=family:raise ValueError("observation window is outside the selected family")
                        row=controls.analysis_game_record(data,path=path,sha256=digest(path),family=window_family)
                    row["score_scope"]="observation_window" if artifact_kind=="observation-window" else "full_game"
                    if row["family"]!=family or row["model"] not in allowed_models:
                        raise ValueError("custom game is outside the selected family/model")
                    row.update(task_id=data["task_id"],protocol_design=config["protocol_variant"])
                    row["source_id"]=scientific_source_id(row)
                    identity=(row["protocol"],data["task_id"])
                    if identity in seen:raise RuntimeError(f"duplicate valid V8 completion: {seen[identity]} and {path}")
                    seen[identity]=str(path);accepted.append(row);continue
                if family not in ENGINE_DESIGNS:raise ValueError("canonical artifact is outside the selected control family")
                if config.get("prompt_version")!="v8":raise ValueError("parent/artifact is not explicitly V8")
                if config.get("protocol_variant") != native_design_for(family, config.get("initial_correct_support")):raise ValueError("protocol design does not match selected family")
                model=model_key(config["model"])
                if model not in allowed_models:raise ValueError("model not selected for this cohort")
                if config.get("num_agents")!=spec.population_size:raise ValueError("population does not match family")
                support=config.get("initial_correct_support")
                if support not in spec.supports or data["seed"] not in seeds:raise ValueError("unregistered support/seed cell")
                condition=config.get("prompt_condition") or config.get("memory_condition") or config.get("disclosed_role")
                allowed_conditions=conditions_for(family, spec)
                if condition not in allowed_conditions:raise ValueError("condition does not belong to selected family")
                validate_artifact(data,label=str(path))
                rep=seeds.index(data["seed"])+1
                majority=tuple(config.get("majority_follower_indices",[]));random=tuple(config.get("random_agent_indices",[]))
                assignments=config.get("agent_models",{})
                kl=sum(model_key(assignments.get(str(a),config["model"]))=="gpt-6-luna"
                       for a in range(config["num_agents"]) if a!=data["source_index"]) if family=="gemma-luna-mixtures" else 0
                if family=="gemma-luna-mixtures":
                    from scripts.experiments.pipelines import run_pnas_individual_v8_hybrid as hybrid
                    task=hybrid.HybridTask(kl,support,rep,data["seed"])
                    source,_,luna_agents=hybrid._group_indices(task)
                    expected_models={str(a):hybrid.LUNA_MODEL if a in luna_agents else hybrid.GEMMA_MODEL for a in range(10)}
                    if data["source_index"]!=source or assignments!=expected_models:
                        raise ValueError("hybrid assignments differ from the registered seed/role allocation")
                elif assignments and any(value!=config["model"] for value in assignments.values()):
                    raise ValueError("homogeneous V8 family contains a mixed model assignment")
                identity=(model,condition,support,rep,len(random),len(majority),kl)
                if identity not in expected_cells:
                    raise ValueError("artifact is outside the exact registered V8 task schedule")
                if identity in seen:raise RuntimeError(f"duplicate valid V8 completion: {seen[identity]} and {path}")
                seen[identity]=str(path)
                accepted.append(dict(path=str(path),sha256=digest(path),model=model,support=support,
                    replicate=rep,seed=data["seed"],condition=condition,population_size=spec.population_size,
                    task_id=f"{model}/support-{support:02d}/rep-{rep:02d}" if family in ("baseline","baseline-remaining") else path.stem,
                    protocol_design=config.get("protocol_variant"),family=family,protocol=data["protocol"],
                    score_scope="full_game",game=data))
                accepted[-1]["source_id"]=scientific_source_id(accepted[-1])
            except ValidationError as exc:
                invalid.append(dict(path=str(path),sha256=digest(path),error=str(exc)))
            except RuntimeError:raise
            except (ValueError,KeyError,TypeError) as exc:
                invalid.append(dict(path=str(path),sha256=digest(path),error=str(exc)))
    accepted.sort(key=lambda r:(r["model"],r["condition"] or "",r["support"],r["replicate"],r["path"]))
    return accepted,invalid


def collect_probes(roots):
    from consensus_dynamics import pnas_v8_controls as controls
    rows=[];invalid=[];seen={};paths=set()
    for root in roots:
        candidates=[root] if root.is_file() else root.rglob("*.json") if root.exists() else ()
        for candidate in candidates:
            path=candidate.resolve()
            if path in paths:continue
            paths.add(path)
            try:record=json.loads(path.read_text())
            except (OSError,ValueError,UnicodeError):continue
            if not isinstance(record,dict) or record.get("artifact_schema")!="pnas_v8_belief_probe_v1":continue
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
                if identity in seen:raise RuntimeError(f"duplicate valid V8 probe: {seen[identity]} and {path}")
                seen[identity]=str(path);rows.append(row)
            except RuntimeError:raise
            except (ValueError,TypeError,KeyError,OSError) as exc:
                invalid.append(dict(path=str(path),sha256=digest(path),error=str(exc)))
    return rows,invalid


def selected_control_schedule(roots,family):
    from consensus_dynamics import pnas_v8_controls as controls
    expected=set();definitions=[];paths=set()
    for root in roots:
        candidates=[root] if root.is_file() else root.rglob("definition.json") if root.exists() else ()
        for candidate in candidates:
            path=candidate.resolve()
            if path in paths:continue
            paths.add(path)
            try:data=json.loads(path.read_text())
            except (OSError,ValueError,UnicodeError):continue
            if data.get("kind")!=family or data.get("prompt_version")!="v8":continue
            result=controls.validated_saved_schedule(path)
            protocol=v8.protocol_id(family=result["protocol_design"])
            cells={(protocol,task_id) for task_id in result["task_ids"]}
            # Recovery definitions intentionally repeat failed/missing original
            # cells. Union the scientific schedule; collect() separately rejects
            # duplicate valid completions, so attempts never become observations.
            overlap=sorted(expected & cells)
            expected.update(cells)
            definitions.append({**result,"path":str(path),"overlap_with_previous_definitions":overlap})
    return expected,definitions


def score(records):
    games=[];rounds=[]
    for row in records:
        if row.get("score_scope","full_game")!="full_game":continue
        game=row["game"];config=game["config"];source=game["source_index"];correct=game["correct_bit"]
        if len(game["rounds"])!=v8.NUM_ROUNDS or [state.get("round",r) for r,state in enumerate(game["rounds"])]!=list(range(v8.NUM_ROUNDS)):
            raise ValueError("full-game CIC requires all assigned R0--R15 states")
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
                scored_rounds=max(0,r-v8.SCORING_START_ROUND+1)
                if scored_rounds:
                    total+=sum(state["votes"][a]==correct for a in agents)
                    consensus+=int(all(v==correct for v in state["votes"]))
                rounds.append({**base,"round":r,"individual_correctness":100*sum(state["votes"][a]==correct for a in agents)/len(agents),
                    "scored_rounds":scored_rounds,
                    "cumulative_individual_correctness":100*total/(scored_rounds*len(agents)) if scored_rounds else None,
                    "cumulative_correct_consensus":100*consensus/scored_rounds if scored_rounds else None})
            cic=100*total/(v8.NUM_SCORED_ROUNDS*len(agents))
            games.append({**base,"cic_percent":cic,"correct_consensus_percent":100*consensus/v8.NUM_SCORED_ROUNDS,
                "scoring_start_round":v8.SCORING_START_ROUND,"scored_rounds":v8.NUM_SCORED_ROUNDS,
                "signed_payoff_per_agent":2*total/len(agents)-v8.NUM_SCORED_ROUNDS,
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
            valid_games=len(rows),mean_cic_percent=mean,observed_seed_sem_percent=sem,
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


TRAINING_REPLICATES=(1,2,4,8,10)
EVALUATION_REPLICATES=(3,5,6,7,9)
ROLLOUTS=5000
SIMULATION_ROOT_SEED=2026103000


def _training_contradictions(rows):
    return [{key:row[key] for key in ("game","support","replicate","seed","agent","round","phase","switch")}
            for row in rows if ((row["phase"] in ("initial","settling")
                and row["switch"]!=row["deterministic_prediction"])
                or (row["phase"]=="locked" and row["switch"]!=row["locked_prediction"]))]


def fit_policy(records, *, simulate=False):
    """Prespecified split and policy: every observed action stays in accounting."""
    import numpy as np
    from model.fitting import gemma4_deterministic_initial_policy_v1 as policy
    from model.simulation import pnas_v8_deterministic_initial as adapter
    selected=[r for r in records if r["model"]=="gemma4-31b" and r["condition"] is None
              and r["support"] in v8.SUPPORTS and r.get("family")=="baseline"
              and r.get("score_scope","full_game")=="full_game"]
    if {(r["support"],r["replicate"]) for r in selected}!={(s,r) for s in v8.SUPPORTS for r in range(1,11)} or len(selected)!=40:
        raise ValueError("fitting requires all 40 unique V8 Gemma baseline games")
    histories=[];metadata=[]
    for row in selected:
        game=row["game"];source=game["source_index"]
        if len(game["rounds"])!=v8.NUM_ROUNDS:raise ValueError("fit input is not assigned R0--R15")
        order=[source]+[a for a in range(10) if a!=source]
        histories.append([[int(state["votes"][a]==game["correct_bit"]) for a in order] for state in game["rounds"]])
        metadata.append(dict(game=row["path"],support=row["support"],replicate=row["replicate"],seed=row["seed"]))
    fits={};deletions={};heldout={};phase_counts={};failures=[]
    report=dict(status="complete",family="gemma4_deterministic_initial_policy_v1",
        free_coefficients=8,training_replicates=list(TRAINING_REPLICATES),evaluation_replicates=list(EVALUATION_REPLICATES),
        training_games=20,evaluation_games=20,training_actions=2700,heldout_actions=2700,total_actions=5400,
        num_states=v8.NUM_ROUNDS,decision_rounds=v8.NUM_ROUNDS-1,
        uncertainty="observed seed-block SEM; fitted delete-one-training-seed jackknife SE; conditional Monte Carlo SE are distinct",
        simulation_root_seed=SIMULATION_ROOT_SEED,rollouts_per_support_composition=ROLLOUTS)
    for condition in policy.REDUCTIONS:
        rows=policy.replay(np.asarray(histories),metadata,[tuple(range(1,10))]*40,condition=condition)
        training=[row for row in rows if row["replicate"] in TRAINING_REPLICATES]
        evaluation=[row for row in rows if row["replicate"] in EVALUATION_REPLICATES]
        if (len(training),len(evaluation),len(rows))!=(2700,2700,5400):raise ValueError("V8 action accounting changed")
        from collections import Counter
        phase_counts[condition]={"training":dict(Counter(r["phase"] for r in training)),
                                 "evaluation":dict(Counter(r["phase"] for r in evaluation))}
        contradictions=_training_contradictions(training)
        if contradictions:
            failures.append(dict(condition=condition,fold="point",reason="training action has zero probability under deterministic policy",
                                 contradictory_actions=len(contradictions),actions=contradictions));continue
        try:
            fits[condition]=policy.fit(training,condition=condition)
            if condition=="full" and fits[condition]["free_coefficients"]!=8:raise ValueError("the full policy must retain eight coefficients")
            deletions[condition]={}
            for replicate in TRAINING_REPLICATES:
                reduced=[row for row in training if row["replicate"]!=replicate]
                if len(reduced)!=2160:raise ValueError("training-seed deletion action accounting changed")
                deletions[condition][str(replicate)]=policy.fit(reduced,condition=condition)
        except (ValueError,RuntimeError) as exc:
            failures.append(dict(condition=condition,reason=str(exc)));continue
        predictions=policy.predict(evaluation,fits[condition]);heldout[condition]={}
        for phase in ("all",*sorted({r["phase"] for r in predictions})):
            selected_predictions=[r for r in predictions if phase=="all" or r["phase"]==phase]
            losses=[r["log_loss"] for r in selected_predictions]
            impossible=sum(not math.isfinite(value) for value in losses)
            heldout[condition][phase]=dict(actions=len(losses),mean_log_loss=statistics.mean(losses) if not impossible else None,
                log_loss_status="infinite" if impossible else "finite",zero_probability_actions=impossible,
                mean_brier=statistics.mean(r["brier"] for r in selected_predictions))
    report.update(fits=fits,delete_one_training_seed_fits=deletions,heldout_metrics=heldout,phase_counts=phase_counts,
                  training_failures=failures,predictive_failures=sum(metrics["all"]["zero_probability_actions"] for metrics in heldout.values()))
    if failures:
        report.update(status="unsupported_behavior",dependent_fitted_panels="blocked",reason="prespecified policy cannot support all training actions/fits")
        return report,[]
    simulations=[]
    if simulate:
        cache={}
        def simulate_one(record,condition,fold,support,mask="full",kr=0,km=0):
            key=(condition,fold,support,mask,kr,km)
            if key in cache:return
            seed=SIMULATION_ROOT_SEED+support
            history,exposure=adapter.simulate(record,support,ROLLOUTS,seed,mask=mask,k_r=kr,k_m=km,randomized=True)
            if history.shape!=(ROLLOUTS,v8.NUM_ROUNDS,10) or not np.all(history[:,:,0]==1):
                raise ValueError("simulation horizon or source invariance changed")
            rewards=100*np.mean(history[:,v8.SCORING_START_ROUND:,1+kr+km:],axis=(1,2))
            unidentified={phase:count for phase,count in exposure.items()
                if phase!="locked" and not record["models"][phase]["identified"]}
            cache[key]=dict(condition=condition,fold=fold,mask=mask,k_r=kr,k_m=km,support=support,
                num_states=v8.NUM_ROUNDS,decision_rounds=v8.NUM_ROUNDS-1,rollouts=ROLLOUTS,seed=seed,
                mean_cic_percent=float(np.mean(rewards)),
                conditional_mcse_percent=float(np.std(rewards,ddof=1)/np.sqrt(ROLLOUTS)),
                exposure=exposure,unidentified_phase_exposure=unidentified,
                predictive_zero_probability_actions=heldout[condition]["all"]["zero_probability_actions"])
        for condition,record in fits.items():
            for support in v8.SUPPORTS:simulate_one(record,condition,"point",support)
            for fold,deleted in deletions[condition].items():
                for support in v8.SUPPORTS:simulate_one(deleted,condition,fold,support)
        # Every plotted intervention and composition receives the same five
        # training-seed deletions; the policy family and simulation draws stay fixed.
        for mask in policy.MASKS:
            for fold,record in (("point",fits["full"]),*deletions["full"].items()):
                for support in v8.SUPPORTS:simulate_one(record,"full",fold,support,mask=mask)
        for kr in range(9):
            for km in range(9-kr):
                for fold,record in (("point",fits["full"]),*deletions["full"].items()):
                    for support in v8.SUPPORTS:simulate_one(record,"full",fold,support,kr=kr,km=km)
        simulations=list(cache.values())
    return report,simulations


def summarize_simulations(rows, supports=v8.SUPPORTS):
    """Equal-support estimates with jackknife SE and conditional MCSE separate."""
    groups={}
    for row in rows:
        key=(row["condition"],row["mask"],int(row["k_r"]),int(row["k_m"]))
        groups.setdefault(key,[]).append(row)
    summary=[]
    for key,group in sorted(groups.items()):
        folds={}
        for row in group:
            slot=folds.setdefault(str(row["fold"]),{})
            support=int(row["support"])
            if support in slot:raise ValueError("duplicate fitted simulation support/fold")
            slot[support]=row
        if set(folds)!={"point",*map(str,TRAINING_REPLICATES)}:raise ValueError("fitted uncertainty requires five training-seed deletion estimates")
        if any(set(values)!=set(supports) for values in folds.values()):raise ValueError("incomplete fitted support coverage")
        estimate=lambda values:statistics.mean(float(values[s]["mean_cic_percent"]) for s in supports)
        point=estimate(folds["point"]);deletions=[estimate(folds[str(rep)]) for rep in TRAINING_REPLICATES]
        mean=statistics.mean(deletions)
        jackknife=math.sqrt((len(deletions)-1)/len(deletions)*sum((value-mean)**2 for value in deletions))
        mcse=math.sqrt(sum(float(folds["point"][s]["conditional_mcse_percent"])**2 for s in supports))/len(supports)
        summary.append(dict(zip(("condition","mask","k_r","k_m"),key),mean_cic_percent=point,
            training_seed_jackknife_se_percent=jackknife,conditional_mcse_percent=mcse,
            deletion_estimates_percent=deletions,training_seed_deletion_replicates=list(TRAINING_REPLICATES),
            training_seed_jackknife_lower_percent=point-jackknife,training_seed_jackknife_upper_percent=point+jackknife,
            conditional_mc_lower_percent=point-mcse,conditional_mc_upper_percent=point+mcse,
            replication_unit="training replicate seed block",uncertainty_method="sqrt((4/5)*sum((deleted-mean_deleted)^2))",
            supports=list(supports),rollouts_per_support=ROLLOUTS))
    return summary


def score_windows(records):
    """Descriptive observed states/actions only, never full-game CIC for windows."""
    rows=[]
    for row in records:
        if row.get("score_scope")!="observation_window":continue
        game=row["game"];task=game["task"];agent=game["config"]["focal_agent"]
        for index,state in enumerate(game["rounds"]):
            relative=sum(vote==state["votes"][agent] for a,vote in enumerate(state["votes"]) if a!=agent)
            rows.append({**{key:value for key,value in row.items() if key!="game"},
                "round":state.get("round",index),"focal_agent":agent,"relative_agree_count":relative,
                "relative_disagree_count":9-relative,"correct":int(state["votes"][agent]==game["correct_bit"]),
                "focal_switch":None if not index else int(state["votes"][agent]!=game["rounds"][index-1]["votes"][agent]),
                "checkpoint_round":task.get("checkpoint_round"),"score_scope":"observation_window"})
    return rows


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw-root",type=Path,nargs="+",required=True)
    p.add_argument("--family",choices=(*dict.fromkeys((*v8.FAMILY_BY_KEY,*EXTENSION_UNIONS)),"baseline-all"),default="baseline")
    p.add_argument("--models",nargs="+",choices=v8.MODEL_KEYS)
    p.add_argument("--output-root",type=Path)
    p.add_argument("--write",action="store_true")
    p.add_argument("--fit",action="store_true");p.add_argument("--simulate",action="store_true")
    args=p.parse_args(argv);v8.check_prompt_contract()
    if args.family=="rationale-probes":
        p.error("Use python -m scripts.analysis.analyze_pnas_v8_rationale --root ROOT for retrospective reasons")
    if args.models and not set(args.models).issubset(analysis_spec(args.family).models):
        p.error("selected model is outside the registered family")
    if (args.fit or args.simulate) and args.family!="baseline":p.error("fit the forty-cell baseline family only")
    if (args.fit or args.simulate) and not os.environ.get("SLURM_JOB_ID"):
        p.error("policy fitting and simulations run only on a CPU Slurm node")
    if analysis_spec(args.family).held_for_review:p.error("V8 ablations are held for separate text review")
    probes=[];windows=[]
    if args.family=="belief-probes":
        probes,invalid=collect_probes(args.raw_root);records=[];games=[];rounds=[]
        summary=summarize_probes(probes)
    else:
        records,invalid=collect(args.raw_root,args.family,tuple(args.models) if args.models else None)
        windows=score_windows(records)
        games,rounds=score(records);summary=summarize(games,analysis_spec(args.family).supports)
    expected=analysis_spec(args.family).games
    if args.models and expected is not None:expected=expected*len(args.models)//len(analysis_spec(args.family).models)
    definitions=[];missing=[]
    observed=len(probes) if args.family=="belief-probes" else len(records)
    if args.family in ("scripted-parents","fixed-shadow","arrivals","withdrawals","belief-probes"):
        expected_cells,definitions=selected_control_schedule(args.raw_root,args.family)
        actual_cells={(row["protocol"],row["task_id"]) for row in (probes if args.family=="belief-probes" else records)}
        if actual_cells-expected_cells:raise ValueError("valid control artifacts are outside the supplied saved task definitions")
        missing=sorted(expected_cells-actual_cells)
        if analysis_spec(args.family).dynamic:expected=len(expected_cells) if definitions else None
    else:
        expected_cells=expected_canonical_cells(args.family,tuple(args.models) if args.models else None)
        actual_cells={canonical_cell(row) for row in records}
        missing=sorted(expected_cells-actual_cells,key=str)
        if actual_cells-expected_cells:raise ValueError("unregistered canonical V8 scientific cells")
    complete=expected==observed and not missing
    coverage=dict(family=args.family,prompt_version="v8",expected_games=expected,
                  valid_games=sum(r.get("score_scope","full_game")=="full_game" for r in records),
                  valid_windows=sum(r.get("score_scope")=="observation_window" for r in records),
                  valid_observations=observed,valid_probes=len(probes),invalid_artifacts=invalid,
                  num_states=v8.NUM_ROUNDS,decision_rounds=v8.NUM_ROUNDS-1,
                  scoring_start_round=v8.SCORING_START_ROUND,scored_rounds=v8.NUM_SCORED_ROUNDS,
                  selected_definitions=definitions,missing_tasks=missing,
                  status="complete" if complete else "incomplete")
    if args.family=="belief-probes":
        coverage["expected_probes"]=coverage.pop("expected_games")
    inputs=[{key:value for key,value in row.items() if key!="game"} for row in records]
    if probes:inputs=probes
    manifest=dict(campaign_family=v8.CAMPAIGN_FAMILY,prompt_version="v8",objective="individual",kind=args.family,
                  status=coverage["status"],protocol_design=ENGINE_DESIGNS.get(args.family),
                  num_states=v8.NUM_ROUNDS,decision_rounds=v8.NUM_ROUNDS-1,
                  scoring_start_round=v8.SCORING_START_ROUND,scored_rounds=v8.NUM_SCORED_ROUNDS,
                  supports=list(analysis_spec(args.family).supports),
                  comparison_scope="supplementary supports1–9; primary wrong-majority comparison remains supports1–4" if args.family=="baseline-all" else "registered family",
                  inputs=inputs)
    if args.family == "scripted-parents":
        # A recovery has its own selected definition. Bind every selected valid
        # artifact to that actual definition, while retaining the full union of
        # scheduled cells; never relabel a recovery with the original definition.
        from consensus_dynamics import pnas_v8_controls as controls
        source_definitions = []
        for source in definitions:
            path = Path(source["path"])
            definition = json.loads(path.read_text())
            source_definitions.append(dict(path=str(path), sha256=source["sha256"],
                fingerprint=controls.fingerprint(definition),
                tasks={task["task_id"]: controls.fingerprint(task) for task in definition["tasks"]}))
        for row, record in zip(inputs, records):
            game = record["game"]
            matches = [source for source in source_definitions
                if source["fingerprint"] == game.get("definition_sha256")
                and source["tasks"].get(row["task_id"]) == controls.fingerprint(game["task"])]
            if len(matches) != 1:
                raise ValueError("scripted parent has no unique actual source definition/task")
            row.update(source_definition_path=matches[0]["path"],
                       source_definition_sha256=matches[0]["sha256"])
        manifest["source_definitions"] = [{key: source[key] for key in ("path", "sha256")}
                                           for source in source_definitions]
    fitted,simulations=(fit_policy(records,simulate=args.simulate) if args.fit or args.simulate else (None,[]))
    simulation_summary=summarize_simulations(simulations) if simulations else []
    if args.write:
        if args.output_root is None:p.error("--write requires a fresh --output-root")
        args.output_root.mkdir(parents=True,exist_ok=False)
        for name,value in (("cohort-manifest.json",manifest),("coverage.json",coverage)):
            (args.output_root/name).write_text(json.dumps(value,indent=2)+"\n")
        for name,rows in (("games.csv",games),("rounds.csv",rounds),("summary.csv",summary),("simulations.csv",simulations),("probes.csv",probes),("windows.csv",windows),("simulation-summary.csv",simulation_summary)):
            write_csv(args.output_root/name,rows)
        if fitted:(args.output_root/"fitted-policy.json").write_text(json.dumps(fitted,indent=2)+"\n")
        repository=REPOSITORY_ROOT
        source_paths=["consensus_dynamics/pnas_individual_v8.py","consensus_dynamics/pnas_individual_v8_contract.json",
                      "consensus_dynamics/experiment.py","consensus_dynamics/validation.py",
                      "consensus_dynamics/pnas_v8_controls.py"]
        if args.family=="gemma-luna-mixtures":source_paths += [
            "scripts/experiments/pipelines/run_pnas_individual_v8_hybrid.py",
            "consensus_dynamics/gemma_luna_online_mixture.py"]
        if fitted:source_paths += ["model/fitting/gemma4_deterministic_initial_policy_v1.py",
            "model/fitting/gemma4_first_decision_policy_v1.py","model/fitting/gemma4_compact_policy_v1.py",
            "model/simulation/pnas_v8_deterministic_initial.py"]
        provenance=dict(prompt_version="v8",num_states=v8.NUM_ROUNDS,decision_rounds=v8.NUM_ROUNDS-1,
                        scoring_start_round=v8.SCORING_START_ROUND,scored_rounds=v8.NUM_SCORED_ROUNDS,
                        source_sha256=digest(Path(__file__)),prompt_contract=v8.prompt_contract(),
                        sources={name:digest(repository/name) for name in source_paths},
                        outputs={path.name:digest(path) for path in args.output_root.iterdir() if path.is_file()})
        (args.output_root/"provenance.json").write_text(json.dumps(provenance,indent=2)+"\n")
    print(json.dumps({"coverage":coverage,"summary":summary,"fit_status":fitted and fitted["status"],"simulated_cells":len(simulations)},indent=2))
    return 0 if coverage["status"]=="complete" else 1


if __name__=="__main__":raise SystemExit(main())
