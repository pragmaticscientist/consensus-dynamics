"""Validated five-seed V2 caution/random comparison, with paired interactions."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev
from consensus_dynamics import gemma_risk_random_mixture as design
from consensus_dynamics.paths import REPOSITORY_ROOT as ROOT
from consensus_dynamics.validation import validate_artifact, ValidationError
from consensus_dynamics.experiment import role_instructions
from consensus_dynamics.prompt_ablations import RISK_AVOIDANCE_ROLE_FINGERPRINTS
from scripts.experiments.robustness.run_gemma4_online_mixture_v1 import game_path, validate_game, fingerprint, atomic_json
from scripts.analysis.analyze_gemma4_online_mixture_v1 import write_csv

BASE=ROOT/'results/gemma4_online_policy_mixture_v1/v1-h100-r1/games.csv'
CAUTION=ROOT/'results/prompt-ablations/risk-avoidance-v1-h100-r1/gemma4-31b/individual/v2_risk_avoidance_cue'

def file_hash(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def score(game, indices):
    if not indices or len(game['rounds'])!=15:raise ValueError('require complete R0--R14 and nonempty Gemma group')
    return 100*sum(row['votes'][i]==game['correct_bit'] for row in game['rounds'] for i in indices)/(15*len(indices))

def summarize(values):
    vals=list(values.values())
    return dict(mean=mean(vals) if vals else None,sem=stdev(vals)/len(vals)**.5 if len(vals)>1 else None,
                seed_blocks=len(vals),seed_values=values)

def summaries(rows):
    available={(r['condition'],r['k_r'],r['support'],r['replicate']):r['cic_percent']
               for r in rows if r['status']=='valid'}
    blocks={}
    result=[]
    for q in ('Baseline','Caution'):
        for k in range(9):
            values={}
            for rep in range(1,6):
                keys=[(q,k,s,rep) for s in design.SUPPORTS]
                if all(key in available for key in keys):values[rep]=mean(available[key] for key in keys)
            blocks[q,k]=values
            item=dict(condition=q,k_r=k,G=9-k,**summarize(values))
            item['complete']=len(values)==5
            result.append(item)
    contrasts=[]
    delta={}
    for k in range(1,9):
        vals={rep:blocks['Caution',k][rep]-blocks['Caution',0][rep]
                  -blocks['Baseline',k][rep]+blocks['Baseline',0][rep]
              for rep in range(1,6) if all(rep in blocks[q,j] for q,j in
                    (('Caution',k),('Caution',0),('Baseline',k),('Baseline',0)))}
        delta[k]=vals
        contrasts.append(dict(k_r=k,**summarize(vals),complete=len(vals)==5))
    overall={rep:mean(delta[k][rep] for k in range(1,9))
             for rep in range(1,6) if all(rep in delta[k] for k in range(1,9))}
    return result,contrasts,summarize(overall)

def analyze(raw_root, output, *, make_plot=True):
    output=Path(output);raw_root=Path(raw_root)
    inputs=[];rows=[];seen=set();assignments={}
    pinned=ROOT/'results/gemma4_risk_random_mixture_v1/control-inputs-v1.json'
    frozen_controls=json.loads(pinned.read_text())
    baseline_csv=Path(frozen_controls[0]['path'])
    caution_root=baseline_csv.parents[3]/CAUTION.relative_to(ROOT)
    def add(p,q,k,s,rep,*,expected_hash=None,task=None,definition=None):
        key=(q,k,s,rep)
        if key in seen:raise ValueError(f'duplicate valid task {key}')
        payload=p.read_bytes();digest=hashlib.sha256(payload).hexdigest()
        if expected_hash and digest!=expected_hash:raise ValueError(f'frozen baseline bytes changed: {p}')
        game=json.loads(payload);validate_artifact(game,label=str(p))
        cfg=game['config']
        if (game['seed']!=design.SEEDS[rep-1] or cfg['initial_correct_support']!=s
            or cfg['prompt_version']!='v2' or cfg['instruction_variant']!='individual_goal'
            or len(cfg.get('majority_follower_indices',[]))!=0
            or len(cfg.get('random_agent_indices',[]))!=k):raise ValueError(f'wrong control identity: {p}')
        if q=='Caution' and cfg.get('prompt_condition')!=design.PROMPT_CONDITION:raise ValueError('wrong caution prompt')
        if q=='Baseline' and cfg.get('prompt_condition') is not None:raise ValueError('baseline carries a clue')
        assignment=(game['source_index'],game['correct_bit'],game['rounds'][0]['votes'],
                    cfg.get('random_agent_indices',[]),cfg.get('execution_metadata',{}).get('model_revision'))
        if q=='Baseline':assignments[k,s,rep]=assignment
        elif assignments.get((k,s,rep))!=assignment:
            raise ValueError(f'paired assignment/checkpoint mismatch: {p}')
        if task is not None:validate_game(p,task,definition,result=game)
        indices=cfg.get('gemma_agent_indices',[i for i in range(10) if i!=game['source_index']])
        if len(indices)!=9-k:raise ValueError('incorrect Gemma denominator')
        seen.add(key);inputs.append(dict(path=str(p.resolve()),sha256=digest))
        rows.append(dict(condition=q,k_r=k,support=s,replicate=rep,seed=game['seed'],
                         status='valid',G=len(indices),cic_percent=score(game,indices),path=str(p),sha256=digest))
    inputs.append(dict(path=str(baseline_csv),sha256=file_hash(baseline_csv)))
    for row in csv.DictReader(baseline_csv.open()):
        k,s,rep=int(row['k_r']),int(row['initial_correct_support']),int(row['replicate'])
        if row['objective']=='individual' and int(row['k_m'])==0 and s in design.SUPPORTS and rep<=5:
            if row['status']!='valid':raise ValueError('required saved baseline is not valid')
            add(Path(row['artifact_path']),'Baseline',k,s,rep,expected_hash=row['artifact_sha256'])
    if sum(r['condition']=='Baseline' for r in rows)!=180:raise ValueError('require all 180 baseline games')
    for s in design.SUPPORTS:
        for rep,seed in enumerate(design.SEEDS,1):
            paths=list(caution_root.glob(f'run-support-{s:02d}-rep-{rep:02d}-seed-{seed}-job-*.json'))
            if len(paths)!=1:raise ValueError('require one frozen caution0 artifact per task')
            add(paths[0],'Caution',0,s,rep)
    control_inputs=list(inputs)
    if frozen_controls!=control_inputs:raise ValueError('frozen campaign controls changed')
    frozen=output/'control-inputs.json'
    if frozen.exists() and json.loads(frozen.read_text())!=control_inputs:raise ValueError('pinned controls changed')
    definition_path=raw_root/'shard-0/definition.json'
    definition=json.loads(definition_path.read_text()) if definition_path.exists() else None
    if definition is not None:
        if any(definition.get(k)!=v for k,v in design.descriptor().items()):raise ValueError('changed campaign definition')
        inputs.append(dict(path=str(definition_path),sha256=file_hash(definition_path)))
    for task in design.tasks(('individual',),0):
        p=game_path(raw_root,0,task);journal=p.with_name('attempt.json');error=''
        status='unattempted'
        if journal.exists():
            j=json.loads(journal.read_text());status='pending' if j.get('status')=='in_progress' else 'failed'
            inputs.append(dict(path=str(journal),sha256=file_hash(journal)))
        if p.exists():
            try:
                if definition is None:raise ValueError('game without definition')
                add(p,'Caution',task.k_r,task.initial_correct_support,task.replicate,task=task,definition=definition)
                continue
            except (ValueError,ValidationError,KeyError,TypeError) as exc:
                status='pending' if status=='pending' else 'invalid';error=str(exc)
                inputs.append(dict(path=str(p),sha256=file_hash(p),status=status))
        rows.append(dict(condition='Caution',k_r=task.k_r,support=task.initial_correct_support,
            replicate=task.replicate,seed=task.seed,status=status,G=task.n_gemma,cic_percent=None,path=str(p),error=error))
    means,contrasts,overall=summaries(rows)
    output.mkdir(parents=True,exist_ok=True)
    atomic_json(frozen,control_inputs)
    write_csv(output/'games.csv',rows)
    atomic_json(output/'summary.json',dict(means=means,interactions=contrasts,mean_interaction=overall))
    table=[{**r,'seed_values':json.dumps(r['seed_values'],sort_keys=True)} for r in means]
    write_csv(output/'cell-scores.csv',table)
    write_csv(output/'interactions.csv',[{**r,'seed_values':json.dumps(r['seed_values'],sort_keys=True)} for r in contrasts])
    provenance=dict(campaign=design.CAMPAIGN_DESIGN,expected_new_games=160,
        valid_new_games=sum(r['condition']=='Caution' and r['k_r']>0 and r['status']=='valid' for r in rows),
        reused_games=200,expected_total_games=360,provisional=not all(r['complete'] for r in means),
        score='Gemma-only CIC over assigned R0--R14; source/random agents excluded',
        uncertainty='equal supports 1--4 within seed, five first original V2 seed blocks; paired SEM for contrasts',
        interaction='(Caution(k)-Caution(0))-(Baseline(k)-Baseline(0)); equal k=1..8 average',
        interpretation='effect on remaining Gemma agents; group size changes with composition; exploratory five-seed comparison',inputs=inputs)
    atomic_json(output/'provenance.json',provenance)
    if make_plot:
        from scripts.plotting.plot_gemma4_risk_random_mixture_v1 import plot
        plot(means,output/'risk-random.pdf')
    return provenance

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--raw-root',type=Path,default=ROOT/'vllm-results'/design.CAMPAIGN_DESIGN/design.DEFAULT_TAG)
    p.add_argument('--output-dir',required=True,type=Path);p.add_argument('--no-plot',action='store_true')
    a=p.parse_args(argv);print(json.dumps(analyze(a.raw_root,a.output_dir,make_plot=not a.no_plot),indent=2))
if __name__=='__main__':main()
