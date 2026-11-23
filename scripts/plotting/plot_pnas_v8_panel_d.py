"""Render complete, provenance-bound V8 Figure5D curves and paired interaction."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from scripts.analysis import analyze_pnas_individual_v8 as saved
from scripts.analysis.analyze_pnas_v8_panel_d import ANALYSIS_ID


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis-root",type=Path,required=True)
    parser.add_argument("--output-root",type=Path,required=True)
    args=parser.parse_args(argv)
    if not os.environ.get("SLURM_JOB_ID"):parser.error("Figure5D plotting runs on a CPU Slurm node")
    source=args.analysis_root.resolve()
    coverage=json.loads((source/"coverage.json").read_text());manifest=json.loads((source/"cohort-manifest.json").read_text())
    provenance=json.loads((source/"provenance.json").read_text())
    if any(value.get("analysis_id")!=ANALYSIS_ID or value.get("prompt_version")!="v8" or value.get("status")!="complete"
           or value.get("num_states")!=16 for value in (coverage,manifest)):
        parser.error("Figure5D requires a complete explicitly V8 paired cohort with 16 states")
    if any(value.get("scoring_start_round")!=1 or value.get("scored_rounds")!=15 for value in (coverage,manifest)):
        parser.error("Figure5D requires decision-round reward scoring; assigned R0 is not scored")
    if len(manifest.get("inputs",[]))!=360 or len(provenance.get("selected_artifacts",{}))!=360:
        parser.error("Figure5D requires exactly 360 unique selected artifacts, including 200 reused controls")
    for name in ("coverage.json","cohort-manifest.json","summary.json","games.csv","interactions.csv","paired-seed-blocks.csv"):
        if name not in provenance["outputs"]:parser.error("unbound analysis input: "+name)
    for name,expected in provenance["outputs"].items():
        if saved.digest(source/name)!=expected:parser.error("changed saved-data hash: "+name)
    summary=json.loads((source/"summary.json").read_text())
    means=summary["cic_summary"];interactions=summary["interactions"]
    if (len(means)!=18 or len(interactions)!=8 or any(row["seed_blocks"]!=5 for row in (*means,*interactions))):
        parser.error("Figure5D requires every condition/count cell and five paired seed blocks")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scripts.plotting import publication_uncertainty as uncertainty
    plt.rcParams.update({"font.family":"DejaVu Serif","mathtext.fontset":"dejavuserif","font.size":6.2,
        "axes.labelsize":6.2,"xtick.labelsize":5.7,"ytick.labelsize":5.5,"legend.fontsize":5.8,
        "pdf.fonttype":42,"axes.spines.top":False,"axes.spines.right":False})
    args.output_root.mkdir(parents=True,exist_ok=False)
    fig,(curve,interaction)=plt.subplots(1,2,figsize=(7,2.45));fig.subplots_adjust(left=.08,right=.985,bottom=.22,top=.94,wspace=.35)
    for arm,color,style,fill,title in (("baseline","#9980B6","--","white","Without clue"),
                                    ("caution","#3F007D","-","#3F007D","With risk clue")):
        rows=sorted((row for row in means if row["arm"]==arm),key=lambda row:row["k_r"])
        x=[row["k_r"] for row in rows];y=[row["mean_percent"] for row in rows]
        curve.plot(x,y,color=color,linestyle=style,marker="o",mfc=fill,mec=color,ms=3,lw=.85,label=title)
        uncertainty.add_error_bars(curve,x,y,[row["sem_percent"] for row in rows],color=color)
    lower=min(0,min(row["lower_percent"] for row in means));upper=max(100,max(row["upper_percent"] for row in means))
    curve.set(xlabel=r"Random participants $k_r$",ylabel="CIC (%)",xticks=range(9),xlim=(-.2,8.2),
              ylim=(lower-2 if lower<0 else 0,upper+2 if upper>100 else 100))
    curve.legend(frameon=False,loc="best")
    x=[row["k_r"] for row in interactions];y=[row["interaction_pp"] for row in interactions]
    interaction.axhline(0,color="#777777",lw=.5)
    interaction.plot(x,y,color="#3F007D",marker="o",ms=3,lw=.85)
    uncertainty.add_error_bars(interaction,x,y,[row["sem_pp"] for row in interactions],color="#3F007D")
    lower=min(0,min(row["lower_pp"] for row in interactions));upper=max(0,max(row["upper_pp"] for row in interactions))
    padding=max(1,.07*(upper-lower))
    interaction.set(xlabel=r"Random participants $k_r$",ylabel="Paired interaction (pp)",xticks=range(1,9),xlim=(.8,8.2),ylim=(lower-padding,upper+padding))
    inputs={name:saved.digest(source/name) for name in provenance["outputs"]};inputs["provenance.json"]=saved.digest(source/"provenance.json")
    rows=[{**row,"panel":"cic","input_sha256":inputs} for row in means]+[{**row,"panel":"interaction","input_sha256":inputs} for row in interactions]
    fig.savefig(args.output_root/"figure5d.pdf",metadata={"CreationDate":None,"ModDate":None});plt.close(fig)
    (args.output_root/"figure5d.json").write_text(json.dumps(rows,indent=2)+"\n")
    # The two panels have different units and columns; keep their CSVs explicit.
    saved.write_csv(args.output_root/"figure5d-cic.csv",rows[:18])
    saved.write_csv(args.output_root/"figure5d-interaction.csv",rows[18:])
    (args.output_root/"provenance.json").write_text(json.dumps(dict(analysis_id=ANALYSIS_ID,prompt_version="v8",num_states=16,
        decision_rounds=15,analysis_root=str(source),inputs=inputs,selected_artifacts=provenance["selected_artifacts"],
        plotter_sha256=saved.digest(Path(__file__)),uncertainty_style_sha256=saved.digest(Path(uncertainty.__file__)),
        outputs={path.name:saved.digest(path) for path in args.output_root.iterdir() if path.is_file()},
        uncertainty="mean +/- 1 SEM across five paired seed blocks; supports1–4 averaged equally within seed",
        interaction="[Caution(k)-Caution(0)]-[Baseline(k)-Baseline(0)]; compute within seed before SEM",
        controls_reused=200,new_risk_games=160,model_calls=0),indent=2)+"\n")
    return 0


if __name__=="__main__":raise SystemExit(main())
