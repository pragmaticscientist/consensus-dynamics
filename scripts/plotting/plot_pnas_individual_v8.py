"""Render complete, hash-validated V8 saved-data cohorts as PDFs and sidecars.

Full-game rewards score R1 through R15; assigned R0 remains diagnostic. Independent observation windows
and belief probes have descriptive panels and never receive full-game CIC.
This module makes no model requests and never refits a policy.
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

from consensus_dynamics.paths import REPOSITORY_ROOT
from consensus_dynamics import pnas_individual_v8 as v8

LABELS={"gemma4-31b":"Gemma4-31B","gpt-6-luna":"GPT-6 Luna",
    "v8_same_model":"SAME","v8_coord":"COORD","v8_coord_plus":"COORD+",
    "v8_caution":"Caution","v8_punishment":"Punishment",
    "no_thinking_history":"No thinking history","last_state_only":"Last state only"}
COLORS={"gemma4-31b":"#3F007D","gpt-6-luna":"#2166AC"}
REDUCTIONS={"full":"Full","no_selective_entry":"No selective\nentry",
            "no_commitment":"No\ncommitment","no_trends":"No trends"}
MASKS={"full":"Full","no_entry":"No entry","no_persistence":"No persistence","no_trends":"No trends"}


def load_csv(path):
    if not path.exists():return []
    with path.open(newline="") as stream:return list(csv.DictReader(stream))


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def series_key(row):
    return (row.get("scored_model",row.get("model","")),row.get("condition","") or "baseline",
            row.get("population_size","10"),row.get("k_r","0"),row.get("k_m","0"),row.get("k_l","0"))


def label(key):
    model,condition,n,kr,km,kl=key
    result=LABELS.get(model,model)
    if condition!="baseline":result+=" · "+LABELS.get(condition,condition)
    if n!="10":result+=" · N="+n
    if kr!="0" or km!="0":result+=rf" · $k_r={kr}, k_m={km}$"
    if kl!="0":result+=rf" · $k_\mathrm{{L}}={kl}$"
    return result


def seed_estimate(rows, field, supports=None):
    """Equal-support mean and SEM over complete observed seed blocks."""
    supports=tuple(supports or sorted({int(row["support"]) for row in rows}))
    support_means={s:statistics.mean(float(row[field]) for row in rows if int(row["support"])==s) for s in supports}
    blocks=[];seed_means={}
    for seed in sorted({row["seed"] for row in rows}):
        bundle=[row for row in rows if row["seed"]==seed]
        if {int(row["support"]) for row in bundle}==set(supports):
            value=statistics.mean(statistics.mean(float(row[field]) for row in bundle if int(row["support"])==s) for s in supports)
            blocks.append(value);seed_means[str(seed)]=value
    mean=statistics.mean(support_means.values())
    sem=statistics.stdev(blocks)/math.sqrt(len(blocks)) if len(blocks)>1 else None
    return dict(mean=mean,observed_seed_sem_percent=sem,
        lower_percent=mean-sem if sem is not None else None,upper_percent=mean+sem if sem is not None else None,
        complete_seed_blocks=len(blocks),supports=list(supports),valid_game_rows=len(rows),per_seed_means=seed_means,
        replication_unit="observed replicate seed block",uncertainty_method="sample stdev of equal-support seed means / sqrt(seed blocks)")


def save_panel(fig, root, stem, rows, input_sha256):
    """Every PDF has both machine-readable sidecars and stable PDF metadata."""
    rows=[{**row,"input_sha256":input_sha256} for row in rows]
    fig.savefig(root/(stem+".pdf"),metadata={"CreationDate":None,"ModDate":None})
    (root/(stem+".json")).write_text(json.dumps(rows,indent=2,allow_nan=False)+"\n")
    with (root/(stem+".csv")).open("w",newline="") as stream:
        if rows:
            keys=list(dict.fromkeys(key for row in rows for key in row))
            writer=csv.DictWriter(stream,fieldnames=keys);writer.writeheader()
            writer.writerows({key:json.dumps(value,sort_keys=True) if isinstance(value,(dict,list,tuple)) else value
                             for key,value in row.items()} for row in rows)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis-root",type=Path,required=True)
    parser.add_argument("--output-root",type=Path,required=True)
    args=parser.parse_args(argv)
    source=args.analysis_root.resolve()
    coverage=json.loads((source/"coverage.json").read_text())
    provenance=json.loads((source/"provenance.json").read_text())
    manifest=json.loads((source/"cohort-manifest.json").read_text())
    if (coverage.get("prompt_version")!="v8" or coverage.get("status")!="complete"
            or coverage.get("num_states")!=v8.NUM_ROUNDS or manifest.get("prompt_version")!="v8"
            or manifest.get("status")!="complete" or manifest.get("num_states")!=v8.NUM_ROUNDS):
        parser.error("plots require a complete explicitly V8 cohort with all 16 states; incomplete cohorts remain audit outputs")
    if any(record.get("scoring_start_round")!=v8.SCORING_START_ROUND
           or record.get("scored_rounds")!=v8.NUM_SCORED_ROUNDS for record in (coverage,manifest)):
        parser.error("plots require V8 decision-round reward scoring; assigned R0 is not scored")
    for name,expected in provenance["outputs"].items():
        if digest(source/name)!=expected:parser.error("saved-data hash changed: "+name)
    for name in ("cohort-manifest.json","coverage.json","games.csv","rounds.csv"):
        if name not in provenance["outputs"]:parser.error("required saved-data file is not hash-bound: "+name)
    for name in ("probes.csv","windows.csv","simulation-summary.csv","fitted-policy.json"):
        if (source/name).exists() and name not in provenance["outputs"]:parser.error("optional saved-data input is not hash-bound: "+name)
    games=load_csv(source/"games.csv");rounds=load_csv(source/"rounds.csv")
    probes=load_csv(source/"probes.csv");windows=load_csv(source/"windows.csv")
    fitted=load_csv(source/"simulation-summary.csv")
    fit_report=json.loads((source/"fitted-policy.json").read_text()) if (source/"fitted-policy.json").exists() else None
    if fitted and (not fit_report or fit_report.get("status")!="complete"):
        parser.error("dependent fitted panels are blocked without a complete supported prespecified fit")
    if not games and not probes and not windows:parser.error("no validated games, independent windows or probes to plot")
    full_rounds={}
    for row in rounds:full_rounds.setdefault((row["path"],row["scored_model"]),set()).add(int(row["round"]))
    if any(values!=set(range(v8.NUM_ROUNDS)) for values in full_rounds.values()):parser.error("full-game curves require R0--R15")
    if games and not full_rounds:parser.error("full-game scores have no complete round rows")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.colors import LinearSegmentedColormap
    from scripts.plotting import publication_uncertainty as uncertainty
    plt.rcParams.update({"font.family":"DejaVu Serif","mathtext.fontset":"dejavuserif",
        "font.size":6.2,"axes.labelsize":6.2,"xtick.labelsize":5.7,"ytick.labelsize":5.5,
        "legend.fontsize":5.8,"pdf.fonttype":42,"ps.fonttype":42,
        "axes.spines.top":False,"axes.spines.right":False})
    input_sha256={name:digest(source/name) for name in provenance["outputs"]}
    input_sha256["provenance.json"]=digest(source/"provenance.json")
    args.output_root.mkdir(parents=True,exist_ok=False)
    def axis_figure():
        fig,axis=plt.subplots(figsize=(3.4,2.35));fig.subplots_adjust(left=.17,right=.98,bottom=.25,top=.96)
        return fig,axis
    def finish(fig,stem,rows):
        save_panel(fig,args.output_root,stem,rows,input_sha256);plt.close(fig)
    def whiskers(axis,x,means,errors,color):
        selected=[i for i,error in enumerate(errors) if error is not None]
        if selected:
            uncertainty.add_error_bars(axis,[x[i] for i in selected],[means[i] for i in selected],
                [errors[i] for i in selected],color=color)
        bounds=getattr(axis,"_v8_error_bounds",[0.,100.])
        for mean,error in zip(means,errors):
            if error is not None:bounds=[min(bounds[0],mean-error),max(bounds[1],mean+error)]
        axis._v8_error_bounds=bounds
    def probability_limits(axis):
        lower,upper=getattr(axis,"_v8_error_bounds",[0.,100.]);pad=.02*max(upper-lower,1.)
        axis.set_ylim(lower-pad if lower<0 else 0,upper+pad if upper>100 else 100)
    groups={}
    for row in games:groups.setdefault(series_key(row),[]).append(row)
    # Large composition grids use heatmaps; the same per-series records remain
    # available in analysis CSVs rather than an unreadable many-line panel.
    full_support_supplement=manifest.get("kind")=="baseline-all"
    if groups and len(groups)<=12:
        fig,axis=axis_figure();sidecar=[]
        for index,(key,rows) in enumerate(sorted(groups.items())):
            supports=sorted({int(row["support"]) for row in rows});values=[];errors=[]
            for support in supports:
                stat=seed_estimate([row for row in rows if int(row["support"])==support],"cic_percent",(support,))
                values.append(stat["mean"]);errors.append(stat["observed_seed_sem_percent"])
                sidecar.append(dict(series=label(key),support=support,cic_percent=stat.pop("mean"),**stat))
            line=axis.plot(supports,values,marker=("o","s","^","D")[index%4],ms=2.5,lw=.9,
                color=COLORS.get(key[0]),linestyle=("-","--",":","-.")[index%4],label=label(key))[0]
            whiskers(axis,supports,values,errors,line.get_color())
        axis.set(xlabel="Initial correct support",ylabel="CIC (%)");probability_limits(axis);axis.legend(frameon=False)
        finish(fig,"supplement-full-support-scores" if full_support_supplement else "support-scores",sidecar)
        curves={}
        for row in rounds:curves.setdefault(series_key(row),[]).append(row)
        for field,ylabel,stem in (("cumulative_individual_correctness","CIC (%)","round-curves"),
            ("individual_correctness","Individual correctness (%)","supplement-instantaneous-correctness"),
            ("cumulative_correct_consensus","Cumulative correct consensus (%)","supplement-correct-consensus")):
            fig,axis=axis_figure();sidecar=[]
            for index,(key,rows) in enumerate(sorted(curves.items())):
                means=[];errors=[]
                curve_rounds=range(0 if field=="individual_correctness" else v8.SCORING_START_ROUND,v8.NUM_ROUNDS)
                for r in curve_rounds:
                    stat=seed_estimate([row for row in rows if int(row["round"])==r],field)
                    means.append(stat["mean"]);errors.append(stat["observed_seed_sem_percent"])
                    sidecar.append(dict(series=label(key),round=r,value_percent=stat.pop("mean"),**stat))
                color=COLORS.get(key[0]);line=axis.plot(curve_rounds,means,lw=.9,color=color,
                    linestyle=("-","--",":","-.")[index%4],label=label(key))[0]
                whiskers(axis,list(curve_rounds),means,errors,line.get_color())
            axis.set(xlabel="Round",ylabel=ylabel,xlim=(0,v8.NUM_ROUNDS-1),xticks=(0,3,6,9,12,15));probability_limits(axis);axis.legend(frameon=False)
            finish(fig,("supplement-full-support-"+stem.removeprefix("supplement-")) if full_support_supplement else stem,sidecar)
    if any(int(row.get("k_l",0)) for row in games):
        fig,axis=axis_figure();sidecar=[]
        for model in sorted({row["scored_model"] for row in games}):
            selected=[row for row in games if row["scored_model"]==model]
            counts=sorted({int(row["k_l"]) for row in selected});values=[];errors=[]
            for count in counts:
                stat=seed_estimate([row for row in selected if int(row["k_l"])==count],"cic_percent")
                values.append(stat["mean"]);errors.append(stat["observed_seed_sem_percent"])
                sidecar.append(dict(model=model,luna_count=count,cic_percent=stat.pop("mean"),**stat))
            axis.plot(counts,values,marker="o",ms=2.5,lw=.9,color=COLORS[model],label=LABELS[model])
            whiskers(axis,counts,values,errors,COLORS[model])
        axis.set(xlabel="GPT-6 Luna participants",ylabel="CIC (%)");probability_limits(axis);axis.legend(frameon=False)
        finish(fig,"gemma-luna-mixture",sidecar)
    if any(int(row.get("k_r",0)) or int(row.get("k_m",0)) for row in games):
        for model in sorted({row["scored_model"] for row in games}):
            selected=[row for row in games if row["scored_model"]==model];matrix=np.full((9,9),np.nan);sidecar=[]
            for kr,km in sorted({(int(row["k_r"]),int(row["k_m"])) for row in selected}):
                stat=seed_estimate([row for row in selected if int(row["k_r"])==kr and int(row["k_m"])==km],"cic_percent")
                matrix[kr,km]=stat["mean"];sidecar.append(dict(model=model,k_r=kr,k_m=km,cic_percent=stat.pop("mean"),**stat))
            fig,axis=plt.subplots(figsize=(3.4,2.75));fig.subplots_adjust(left=.14,right=.84,bottom=.17,top=.96)
            cmap=LinearSegmentedColormap.from_list(model,["white",COLORS.get(model,"#3F007D")])
            mesh=axis.imshow(matrix,origin="lower",vmin=0,vmax=100,cmap=cmap,interpolation="none")
            axis.set(xlabel=r"$k_m$",ylabel=r"$k_r$",xticks=range(9),yticks=range(9));fig.colorbar(mesh,ax=axis,fraction=.05,pad=.04).set_label("CIC (%)")
            finish(fig,model+"-compositions",sidecar)
    if windows:
        fig,axis=axis_figure();sidecar=[]
        for condition in sorted({row["condition"] for row in windows}):
            selected=[row for row in windows if row["condition"]==condition];x=sorted({int(row["round"]) for row in selected});y=[]
            for r in x:
                cell=[row for row in selected if int(row["round"])==r];mean=statistics.mean(int(row["relative_agree_count"]) for row in cell)
                y.append(mean);sidecar.append(dict(condition=condition,round=r,relative_agree_count=mean,
                    observed_windows=len(cell),score_scope="observation_window",weighting="descriptive observed-window mean"))
            axis.plot(x,y,lw=.9,label=condition)
        axis.set(xlabel="Observed round",ylabel="Focal agreement count",xlim=(0,15),ylim=(0,9));axis.legend(frameon=False)
        finish(fig,"observation-windows",sidecar)
    for question in sorted({row["question"] for row in probes}):
        selected=[row for row in probes if row["question"]==question];conditions=sorted({row["condition"] for row in selected})
        fig,axis=axis_figure()
        if question=="confidence":
            for condition in conditions:
                values=[float(row["answer_value"]) for row in selected if row["condition"]==condition]
                axis.hist(values,bins=10,weights=[100/len(values)]*len(values),histtype="step",lw=.9,label=condition)
            axis.set(xlabel="Reported confidence",ylabel="Responses (%)")
        else:
            answers=sorted({row["answer_value"] for row in selected});width=.8/len(conditions)
            for index,condition in enumerate(conditions):
                cell=[row for row in selected if row["condition"]==condition]
                values=[100*sum(row["answer_value"]==answer for row in cell)/len(cell) for answer in answers]
                axis.bar([x-.4+width*(index+.5) for x in range(len(answers))],values,width=width,label=condition)
            axis.set(xticks=range(len(answers)),xticklabels=answers,xlabel="Probe answer",ylabel="Responses (%)",ylim=(0,100))
        axis.legend(frameon=False);finish(fig,question+"-probe",selected)
    if fitted:
        selected=[row for row in fitted if row["mask"]=="full" and int(row["k_r"])==0 and int(row["k_m"])==0]
        fig,axis=axis_figure()
        means=[float(row["mean_cic_percent"]) for row in selected]
        axis.bar(range(len(selected)),means,color="#3F007D",width=.65)
        whiskers(axis,list(range(len(selected))),means,
            [float(row["training_seed_jackknife_se_percent"]) for row in selected],"#34244B")
        axis.set(xticks=range(len(selected)),xticklabels=[REDUCTIONS.get(row["condition"],row["condition"]) for row in selected],ylabel="CIC (%)");probability_limits(axis)
        if fit_report.get("predictive_failures"):axis.set_title("Held-out zero-probability actions: see fit audit",fontsize=6)
        finish(fig,"fitted-reductions",selected)
        selected=[row for row in fitted if row["condition"]=="full" and int(row["k_r"])==0 and int(row["k_m"])==0]
        fig,axis=axis_figure()
        means=[float(row["mean_cic_percent"]) for row in selected]
        axis.bar(range(len(selected)),means,color="#3F007D",width=.65)
        whiskers(axis,list(range(len(selected))),means,
            [float(row["training_seed_jackknife_se_percent"]) for row in selected],"#34244B")
        axis.set(xticks=range(len(selected)),xticklabels=[MASKS.get(row["mask"],row["mask"]) for row in selected],ylabel="CIC (%)");probability_limits(axis)
        finish(fig,"supplement-fitted-masks",selected)
        for mask in sorted({row["mask"] for row in fitted}):
            selected=[row for row in fitted if row["condition"]=="full" and row["mask"]==mask]
            if len(selected)<2:continue
            matrix=np.full((9,9),np.nan)
            for row in selected:matrix[int(row["k_r"]),int(row["k_m"])]=float(row["mean_cic_percent"])
            fig,axis=plt.subplots(figsize=(3.4,2.75));fig.subplots_adjust(left=.14,right=.84,bottom=.17,top=.96)
            mesh=axis.imshow(matrix,origin="lower",vmin=0,vmax=100,cmap=LinearSegmentedColormap.from_list("fitted",["white","#3F007D"]),interpolation="none")
            axis.set(xlabel=r"$k_m$",ylabel=r"$k_r$",xticks=range(9),yticks=range(9));fig.colorbar(mesh,ax=axis,fraction=.05,pad=.04).set_label("CIC (%)")
            finish(fig,"fitted-mixtures-"+mask,selected)
    inputs={name:digest(source/name) for name in provenance["outputs"]}
    inputs["provenance.json"]=digest(source/"provenance.json")
    output={path.name:digest(path) for path in args.output_root.iterdir() if path.is_file()}
    (args.output_root/"provenance.json").write_text(json.dumps(dict(prompt_version="v8",num_states=v8.NUM_ROUNDS,
        decision_rounds=v8.NUM_ROUNDS-1,analysis_root=str(source),analysis_kind=manifest.get("kind"),
        support_scope=manifest.get("supports"),repository_root=str(REPOSITORY_ROOT),inputs=inputs,
        plotter_sha256=digest(Path(__file__)),uncertainty_style_sha256=digest(Path(uncertainty.__file__)),
        outputs=output,uncertainty={
            "observed":"SEM over complete observed seed blocks after equal support averaging",
            "fitted":"five training-seed deletion jackknife SE; conditional Monte Carlo SE remains in sidecars",
            "windows":"descriptive observed-window means, no full-game CIC",
            "probes":"independent reported answers, no full-game CIC"}),indent=2)+"\n")
    return 0


if __name__=="__main__":raise SystemExit(main())
