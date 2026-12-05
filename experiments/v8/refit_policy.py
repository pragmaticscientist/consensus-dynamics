"""Refit the Figure 3 policy from native-audited V8 or V10 baseline games.

Uses the manuscript seven-parameter linear-clock policy and trusted frozen
phase transitions. R0 is assigned; all scores cover decisions R1--R15 only.
"""
from argparse import ArgumentParser
from pathlib import Path
from fractions import Fraction
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv, hashlib, itertools, json, math, os, statistics, time
import numpy as np
from consensus_dynamics import pnas_individual_v8 as v8
from consensus_dynamics.validation import validate_artifact
from model.fitting import gemma4_deterministic_initial_policy_v1_unpenalized as canonical
from model.fitting import gemma4_single_clock_policy_v1_unpenalized as clock
from model.fitting import gemma4_simple_baselines_v1 as simple
from model.fitting import gemma4_simple_baselines_v1_unpenalized as simple_mle

# The original split selection excluded an earlier allocation as specified
# before fitting. Replicate indices describe the design, independent of fit.
PREVIOUS_TRAINING_REPLICATES = [1, 4, 5, 6, 10]
INPUTS={}

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def load(path,expected=None):
    path=Path(path).resolve();b=path.read_bytes();h=hashlib.sha256(b).hexdigest()
    assert expected is None or h==expected, str(path)
    INPUTS[str(path)]=h
    return json.loads(b)
def save(name,obj): (OUT/name).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
def write(name,rows):
    rows=list(rows)
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader();w.writerows(rows)
def history(g):
    source=g['source_index'];h=np.array([[int(v==g['correct_bit']) for v in r['votes']] for r in g['rounds']])
    assert h.shape==(16,10) and np.all(h[:,source]==1)
    return h[:,[source,*[a for a in range(10) if a!=source]]]
def baseline(manifest_path):
    manifest=load(manifest_path)
    if (manifest.get('status'), manifest.get('prompt_version'), manifest.get('kind')) != ('complete', 'v8', 'baseline'):
        raise ValueError('supply a complete native V8 baseline cohort manifest')
    records=[]
    for row in manifest['inputs']:
        if row['model'] != 'gemma4-31b':
            continue
        game=load(row['path'],row['sha256'])
        validate_artifact(game, label=row['path'])
        h=history(game)
        if (game['config']['prompt_version'] != 'v8'
                or game['config']['protocol_variant'] != v8.BASELINE_DESIGN
                or h[0].sum() != row['support']
                or game['seed'] != v8.SEEDS[row['replicate']-1]):
            raise ValueError(f"unexpected baseline artifact: {row['path']}")
        records.append({k:row[k] for k in ('support','replicate','path','sha256')} |
                       dict(id=row['path'],seed=game['seed'],h=h))
    assert len(records)==40 and Counter((r['support'],r['replicate']) for r in records)==Counter(itertools.product(range(1,5),range(1,11)))
    return records

def baseline_v10(audit_path):
    from consensus_dynamics import pnas_individual_v10 as v10

    audit = load(audit_path)
    if not (audit["native_validation"] and audit["terminal_inputs"] and audit["model"] == "gemma4-31b"):
        raise ValueError("supply a terminal native audit of V10 Gemma4-31B baseline games")
    hashes = {row["path"]: row["sha256"] for row in audit["inputs"]}
    records = []
    for task_id in audit["valid_task_ids"]:
        support = int(task_id.split("/support-")[1].split("/")[0])
        if support not in range(1, 5):
            continue
        replicate = int(task_id.rsplit("rep-", 1)[1])
        task = audit["tasks"][task_id]
        if task["status"] != "valid" or len(task["paths"]) != 1:
            raise ValueError(f"ambiguous baseline artifact for {task_id}")
        path = task["paths"][0]
        game = load(path, hashes[path])
        validate_artifact(game, label=path)
        h = history(game)
        if (game["config"]["prompt_version"] != "v10"
                or game["config"]["protocol_variant"] not in (v10.BASELINE_DESIGN, v10.WRONG_MAJORITY_DESIGN)
                or h[0].sum() != support or game["seed"] != v10.SEEDS[replicate - 1]):
            raise ValueError(f"unexpected V10 baseline artifact: {task_id}")
        records.append(dict(id=task_id, support=support, replicate=replicate, seed=game["seed"],
                            path=path, sha256=hashes[path], h=h))
    expected = Counter(itertools.product(range(1, 5), range(1, 11)))
    if Counter((r["support"], r["replicate"]) for r in records) != expected:
        raise ValueError("the refit requires all forty wrong-majority baseline games")
    return records


def select_split(records, previous=PREVIOUS_TRAINING_REPLICATES):
    counts={(r['replicate'],r['support']):int(r['h'][1:,1:].sum()) for r in records}
    scores={r:Fraction(sum(counts[r,s] for s in range(1,5)),4*135)*100 for r in range(1,11)}
    candidates=[]
    for train in itertools.combinations(range(1,11),5):
        test=tuple(r for r in range(1,11) if r not in train)
        delta=sum((scores[r] for r in train),Fraction())/5-sum((scores[r] for r in test),Fraction())/5
        gaps=[Fraction(sum(counts[r,s] for r in train)-sum(counts[r,s] for r in test),5*135)*100 for s in range(1,5)]
        candidates.append(dict(train_replicates=list(train),test_replicates=list(test),eligible_orientation=1 in train,
            train_cc_percent=float(sum(scores[r] for r in train)/5),test_cc_percent=float(sum(scores[r] for r in test)/5),
            signed_gap_pp=float(delta),absolute_gap_pp=float(abs(delta)),exact_absolute_gap=str(abs(delta)),
            support_gaps_pp=list(map(float,gaps)),support_squared_gap_sum=float(sum(x*x for x in gaps)),
            exact_support_squared_gap_sum=str(sum(x*x for x in gaps))))
    eligible=sorted((r for r in candidates if r['eligible_orientation']),key=lambda r:(Fraction(r['exact_absolute_gap']),Fraction(r['exact_support_squared_gap_sum']),r['train_replicates']))
    chosen=next(row for row in eligible if row['train_replicates'] != previous)
    split=dict(**chosen,method='minimum_absolute_baseline_CC_gap_then_support_squared_gaps_then_lexicographic_train',
        metric='mean uninformed correctness over R1--R15; equal supports1--4; four games of each seed stay together',
        candidate_partitions=252,unique_unoriented_partitions=126,**({'previous_training_replicates_excluded':previous} if previous is not None else {}),orientation='replicate1 is training',outcome_balanced=True,
        fit_results_used=False,frozen_before_fitting=True,training_games=20,test_games=20,
        interpretation='Descriptive validation on disjoint histories: allocation uses observed baseline outcomes from both sets; not an unselected random test sample.')
    write('candidate-splits.csv',candidates);save('split.json',split)
    write('seed-performance.csv',[dict(replicate=r,seed=next(x['seed'] for x in records if x['replicate']==r),split='train' if r in chosen['train_replicates'] else 'test',mean_cc_percent=float(scores[r]),**{f'support_{s}_cc_percent':100*counts[r,s]/135 for s in range(1,5)}) for r in range(1,11)])
    print('FROZEN_SPLIT '+json.dumps(split),flush=True)
    return split

def replay(records,condition):
    rows=canonical.replay(np.stack([r['h'] for r in records]),[{k:r[k] for k in ('support','replicate','seed')}|{'game':r['id']} for r in records],[list(range(1,10)) for _ in records],condition)
    assert len(rows)==135*len(records)
    return rows

def simple_rows(records):
    rows=[]
    for g in records:
        h=g['h']
        for r in range(1,16):
            for a in range(1,10):
                rows.append(dict(game=g['id'],replicate=g['replicate'],support=g['support'],round=r,agent=a,
                    agree=int((h[r-1]==h[r-1,a]).sum()-1),switch=int(h[r,a]!=h[r-1,a])))
    return rows

def simulate(task):
    kind,fold,support,record,rollouts,simple_fit=task;seed=2026103000+support
    baseline_policy = simple_mle if simple_fit == "mle" else simple
    rng=np.random.default_rng(seed);v=np.zeros((rollouts,10),dtype=int);v[:,0]=1
    if support>1:
        ix=np.argsort(rng.random((rollouts,9)),axis=1)[:,:support-1];v[np.arange(rollouts)[:,None],ix+1]=1
    hist=[v.copy()];unidentified=Counter()
    is_simple=kind in baseline_policy.KINDS
    if not is_simple:state=canonical.State(rollouts,record['reduction'])
    slots={'locked':0,'follower':1,'tie':2,'explore':3,'settling':4,'committed':5}
    for r in range(1,16):
        nxt=v.copy()
        if is_simple:
            total=v.sum(axis=1,keepdims=True);agree=np.where(v==1,total,10-total)-1
            p=baseline_policy.probabilities(agree[:,1:],r,record)
            if kind=='markov' and r>1:
                for a in range(9):
                    if not record['states'][str(a)]['identified']:unidentified[str(a)]+=int((agree[:,1:]==a).sum())
            nxt[:,1:]^=rng.random((rollouts,9))<p
        else:
            ctx=state.observe(v,r);p=canonical.probabilities(ctx,state,record)
            for agent in range(1,10):
                draws=rng.random((8,rollouts));u=np.zeros(rollouts)
                for phase in (*canonical.phases(record['reduction']),'locked'):
                    selected=ctx['phase'][:,agent]==phase
                    if phase=='initial':slot=np.where(ctx['own'][:,agent]<5,1,4);candidate=draws[slot,np.arange(rollouts)]
                    elif phase=='pooled':slot=np.where(state.activation[:,agent]<0,4,3);candidate=draws[slot,np.arange(rollouts)]
                    else:candidate=draws[slots[phase]]
                    u[selected]=candidate[selected]
                    if phase!='locked' and not record['models'][phase]['identified']:unidentified[phase]+=int(selected.sum())
                nxt[:,agent]^=u<p[:,agent]
            state.advance(ctx,nxt)
        v=nxt;hist.append(v.copy())
    h=np.stack(hist,axis=1)
    assert h.shape==(rollouts,16,10) and np.all(h[:,:,0]==1) and np.all(h[:,0].sum(axis=1)==support)
    cumulative=100*np.cumsum(h[:,1:,1:].mean(axis=2),axis=1)/np.arange(1,16)
    return [dict(series=kind,fold=fold,support=support,round=r,mean_pct=float(cumulative[:,r-1].mean()),conditional_mcse_percent=float(cumulative[:,r-1].std(ddof=1)/math.sqrt(rollouts)),rollouts=rollouts,seed=seed) for r in range(1,16)],dict(series=kind,fold=fold,support=support,unidentified_exposure=dict(unidentified))

def main():
    global OUT, simple
    parser = ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--manifest", type=Path, help="native V8 baseline cohort manifest")
    inputs.add_argument("--v10-native-audit", type=Path, help="native V10 Gemma baseline audit")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--simple-fit", choices=("map", "mle"),
                        help="simple-model estimation (default: MAP for V8, MLE for V10)")
    parser.add_argument("--rollouts", type=int, default=5000, help="simulations per support and fitted fold")
    parser.add_argument("--workers", type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', '1')))
    options = parser.parse_args()
    if options.rollouts < 2 or options.workers < 1:
        parser.error("require at least two rollouts and one worker")
    version = "v10" if options.v10_native_audit else "v8"
    options.simple_fit = options.simple_fit or ("mle" if version == "v10" else "map")
    if options.simple_fit == "mle":
        simple = simple_mle
    OUT = options.output_root.resolve()
    started = time.time()
    records = baseline_v10(options.v10_native_audit) if version == "v10" else baseline(options.manifest)
    OUT.mkdir(parents=True, exist_ok=False)
    previous = None if version == "v10" else PREVIOUS_TRAINING_REPLICATES
    split = select_split(records, previous=previous)
    train, test = split["train_replicates"], split["test_replicates"]
    write('games.csv',[{k:v for k,v in r.items() if k!='h'}|dict(cc_percent=100*float(r['h'][1:,1:].mean()),split='train' if r['replicate'] in train else 'test') for r in records])
    fits={};coef=[];losses=[];tasks=[];heldout=[r for r in records if r['replicate'] in test]
    for deleted in (0,*train):
        selected=[r for r in records if r['replicate'] in train and r['replicate']!=deleted]
        fold='point' if not deleted else f'delete-{deleted}';fits[fold]={}
        for kind in (*canonical.REDUCTIONS,*simple.KINDS):
            if kind in simple.KINDS:f=simple.fit(simple_rows(selected),kind)
            else:
                rows=replay(selected,kind);f=clock.fit(rows,'linear_only',kind)
            fits[fold][kind]=f
            if kind not in simple.KINDS:
                for phase,m in f['models'].items():
                    for n,b in zip(m['names'],m['beta']):coef.append(dict(fold=fold,policy=kind,phase=phase,feature=n,coefficient=b,fixed_zero=n in m.get('fixed_zero',[]),identified=m['identified']))
            tasks.extend((kind,fold,s,f,options.rollouts,options.simple_fit) for s in range(1,5))
            if not deleted:
                if kind in simple.KINDS:
                    pred=[dict(p_switch=float(simple.probabilities(r['agree'],r['round'],f)),**r) for r in simple_rows(heldout)]
                    pred=[r|dict(log_loss=simple.log_loss(r['p_switch'],r['switch']),brier=(r['p_switch']-r['switch'])**2) for r in pred]
                else:pred=canonical.predict(replay(heldout,kind),f)
                losses.append(dict(policy=kind,heldout_games=20,heldout_actions=len(pred),log_loss=sum(r['log_loss'] for r in pred)/len(pred),brier=sum(r['brier'] for r in pred)/len(pred),deterministic_contradictions=sum(math.isinf(r['log_loss']) for r in pred)))
        print('FIT_COMPLETE '+fold,flush=True)
    assert fits['point']['full']['free_coefficients']==7
    save('fitted-policy.json',dict(status='complete',prompt_version=version,family='gemma4_single_clock_policy_v1',clock='linear_only',regularization='none',train_replicates=train,evaluation_replicates=test,training_games=20,evaluation_games=20,training_actions=2700,heldout_actions=2700,split_sha256=sha(OUT/'split.json'),fits=fits));write('coefficients.csv',coef);write('heldout-losses.csv',losses)
    curves=[];exposure=[]
    with ProcessPoolExecutor(max_workers=options.workers) as pool:
        for i,(rows,e) in enumerate(pool.map(simulate,tasks),1):
            curves.extend(rows);exposure.append(e)
            if i%24==0:print(f'SIMULATIONS {i}/{len(tasks)}',flush=True)
    write('simulation-curves.csv',curves);save('simulation-exposure.json',exposure)
    policycurves=[]
    for kind in (*canonical.REDUCTIONS,*simple.KINDS):
        for r in range(1,16):
            def avg(fold):return statistics.fmean(x['mean_pct'] for x in curves if x['series']==kind and x['fold']==fold and x['round']==r)
            point=avg('point');leave=[avg(f'delete-{s}') for s in train];center=statistics.fmean(leave)
            se=math.sqrt(4/5*sum((v-center)**2 for v in leave))
            policycurves.append(dict(series=kind,round=r,mean_pct=point,sem_pct=se,uncertainty='delete-one-training-seed jackknife SE; omitted in main layout',status='available'))
    for r in range(1,16):
        blocks=[statistics.fmean(100*float(x['h'][1:r+1,1:].mean()) for x in heldout if x['replicate']==rep) for rep in test]
        policycurves.append(dict(series='gemma',round=r,mean_pct=statistics.fmean(blocks),sem_pct=statistics.stdev(blocks)/math.sqrt(5),uncertainty='SEM across five held-out seed blocks',status='available'))
    write('policy-curves.csv',policycurves)
    sources={str(p):sha(p) for p in map(Path, (__file__, canonical.__file__, clock.__file__, simple.__file__))}
    save('input-hashes.json',INPUTS);save('completion.json',dict(status='complete',cpu_job_id=os.environ.get('SLURM_JOB_ID'),elapsed_seconds=time.time()-started,point_fits=7,training_seed_deletion_fits=35,simulation_cells=len(tasks),rollouts_per_cell=options.rollouts,simulation_games=len(tasks)*options.rollouts,api_calls=0,model_calls=0,sources=sources,outputs={p.name:sha(p) for p in OUT.iterdir() if p.suffix in ('.json','.csv') and p.name!='completion.json'}))
    print('COMPLETE',flush=True)
if __name__=='__main__':main()
