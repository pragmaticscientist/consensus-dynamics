"""Owner-authorized V8 Figure 5 additions; frozen old schedules remain unchanged."""
from pathlib import Path
import hashlib,json,os
EXTENSIONS={
 'pnas_v8_scripted_supports5to9_extension_v1':('scripted',tuple(range(5,10))),
 'pnas_v8_disclosed_supports5to9_extension_v1':('disclosed',tuple(range(5,10))),
 'pnas_v8_risk_random_supports5to9_extension_v1':('risk_random',tuple(range(5,10))),
 'pnas_v8_risk_majority_supports1to9_extension_v1':('risk_majority',tuple(range(1,10))),
 'pnas_v8_caution_supports5to9_extension_v1':('caution',tuple(range(5,10))),
}
def register(d):
 if getattr(d,'FIGURE5_EXTENSION_REGISTERED',False):return
 d.FIGURE5_EXTENSION_REGISTERED=True
 old_protocol=d.protocol_id;old_validate=d.validate_settings;old_supports=d.supports_for_design
 def mapped(f):
  kind=EXTENSIONS[f][0]
  return {'scripted':d.MIXTURE_DESIGN,'disclosed':d.DISCLOSED_DESIGN,'risk_random':d.RISK_RANDOM_DESIGN,'risk_majority':d.RISK_RANDOM_DESIGN,'caution':d.BASELINE_DESIGN}[kind]
 def supports(f):return EXTENSIONS[f][1] if f in EXTENSIONS else old_supports(f)
 def protocol(condition=None,family=None,population_size=10,memory_condition=None,role_disclosure=None):
  if family not in EXTENSIONS:return old_protocol(condition,family,population_size,memory_condition,role_disclosure)
  base=old_protocol(condition,mapped(family),population_size,memory_condition,role_disclosure)
  return base+'_'+family.removeprefix('pnas_v8_')
 def validate(**kw):
  family=kw.get('family')
  if family not in EXTENSIONS:return old_validate(**kw)
  kind,schedule=EXTENSIONS[family]
  if kw['support'] not in schedule or kw['seed'] not in d.SEEDS[:5]:raise ValueError('extension support/seed differs')
  # Reuse all original scientific/role guards on a representative admitted
  # support; the actual support was checked above and is never changed in play.
  checked=dict(kw,family=mapped(family),support=1)
  if kind=='risk_majority':
   if kw['random_count']!=0 or not 1<=kw['majority_count']<=8:raise ValueError('majority-caution grid differs')
   checked.update(random_count=kw['majority_count'],majority_count=0)
  return old_validate(**checked)
 d.supports_for_design=supports;d.protocol_id=protocol;d.validate_settings=validate
 d.DESIGNS=(*d.DESIGNS,*EXTENSIONS)
 d.FIGURE5_MIXTURE_EXTENSION_DESIGNS=tuple(f for f,(kind,_) in EXTENSIONS.items() if kind!='caution')
 d.FIGURE5_UNDISCLOSED_EXTENSION_DESIGNS=tuple(f for f,(kind,_) in EXTENSIONS.items() if kind in ('scripted','risk_random','risk_majority'))
 d.FIGURE5_DISCLOSED_EXTENSION_DESIGNS=tuple(f for f,(kind,_) in EXTENSIONS.items() if kind=='disclosed')
 d.FIGURE5_EXTENSION_FAMILIES=(d.Family('risk-majority-mixtures',1,('gemma4-31b',),tuple(range(1,10)),5,conditions=('v8_caution',),compositions=8),)
 d.FAMILY_BY_KEY.update({f.key:f for f in d.FIGURE5_EXTENSION_FAMILIES})

SCHEMA = "pnas_v8_figure5_exact_extension_plan_v1"

def read_plan(path, *, expected_sha256=None):
    payload = Path(path).read_bytes()
    if expected_sha256 is not None and hashlib.sha256(payload).hexdigest() != expected_sha256:
        raise ValueError("extension plan hash differs")
    value = json.loads(payload)
    if value["schema_version"] != SCHEMA or value["api_calls_authorized"] != 0:
        raise ValueError("invalid extension plan")
    return value

def plan():
    path = os.environ.get("AMOS_V8_EXTENSION_PLAN")
    if path:
        fingerprint = os.environ.get("AMOS_V8_EXTENSION_SHA256")
        if not fingerprint:
            raise ValueError("extension plan requires its SHA-256")
        return read_plan(path, expected_sha256=fingerprint)

def configure(local):
 p=plan()
 if not p:return
 from dataclasses import asdict
 from . import pnas_individual_v8 as d
 register(d)
 original_selection=local._validate_selection;original_design=local._design_for_family
 def selection(family,model,condition):
  if (family,model,condition)!=(p['family'],'gemma4-31b',p['condition']):raise ValueError('plan/CLI mismatch')
 def tasks(family,model,condition,tag):
  selection(family,model,condition)
  if tag!=p['tag']:raise ValueError('campaign tag differs from plan')
  values=tuple(local.LocalTask(**row) for row in p['tasks'])
  if not values or len({t.task_id for t in values})!=len(values):raise ValueError('duplicate/empty selection')
  for t in values:
   d.validate_settings(seed=t.seed,model=local.VLLM_MODEL_SPECS[model].served_model,family=t.design_id,population_size=10,initialization='exact_correct_support',support=t.support,num_rounds=16,post_consensus_rounds=None,majority_count=t.majority_follower_count,random_count=t.random_agent_count,role_disclosure=t.role_disclosure,role_disclosure_count=t.role_disclosure_count,correct_bit_override=None,prompt_condition=t.prompt_condition)
  return values
 def selected(family,values,index,count):
  if (index,count)!=(0,1):raise ValueError('exact extension plans are already partitioned')
  return values
 local._validate_selection=selection;local._all_tasks=tasks;local._selected_tasks=selected
 local._design_for_family=lambda f:p['design'] if f==p['family'] else original_design(f)
 local.LOCAL_FAMILIES=local.LOCAL_FAMILIES|{'risk-majority-mixtures'}
 local.SOURCE_FILES=(*local.SOURCE_FILES,'consensus_dynamics/pnas_v8_figure5_extension.py')
