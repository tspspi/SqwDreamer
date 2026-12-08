"""Bounded strand scheduling; completed slots and their model references are immutable."""
import copy
import json
import secrets
import time
from pathlib import Path
from .util import atomic,canonical,digest,file_hash,seed
from . import workers
from .engine import Halt
from .config import load


def identifier(cfg):
    seeding=dict(cfg['seeding'])
    # Default additions must not hide an unfinished study from saved-source recovery.
    for key in ('supplied_offset','supplied_round_stride'):
        if not seeding.get(key):seeding.pop(key,None)
    base=digest([cfg['experiment'],cfg['master_seed'],cfg['backend'],cfg['purpose'],cfg['study']['family'],cfg['study']['class'],
                   cfg['study']['conditions'],seeding,cfg['sampling'],cfg['roles'],
                   {name:model['fingerprint'] for name,model in cfg['models'].items()},
                   cfg['training']['mode'],cfg['training']['target']])[:20]
    if cfg['study'].get('manage_initial_worker'):
        server=cfg['training']['recipe']['candidate_server']
        base=digest([base,'managed_initial_worker',server,{p:cfg['_input_hashes'].get(p) for p in server.values()}])[:20]
    selection=dict(cfg['selection'])
    if selection['policy']=='v2':selection.pop('vote_fraction',None)
    if cfg['branches']!=4 or selection['policy']!='v2':base=digest([base,'ensemble',cfg['branches'],selection])[:20]
    elif selection.get('review_all') or selection['support']!=3:
        base=digest([base,'selection',selection])[:20]
    if cfg['evaluation'].get('overlap_policy','exact')!='exact':
        boundary={key:cfg['evaluation'][key] for key in ('overlap_policy','overlap_threshold','overlap_min_tokens')}
        protected={field:cfg['_input_hashes'].get(cfg['evaluation'].get(field)) for field in ('suite','quarantine','approval_questions')}
        base=digest([base,'quarantine',boundary,protected])[:20]
    if cfg['evaluation']['decision']=='self_approval':
        from .approval import policy
        return digest([base,'self_approval',policy(cfg),cfg['_input_hashes'].get(cfg['evaluation'].get('approval_questions') or cfg['evaluation']['suite'])])[:20]
    return base


def frozen_pending(cfg,store):
    """An unfinished study resumes under its original coordinator, before locking."""
    from .config import implementation
    row=store.db.execute('SELECT value FROM meta WHERE key=?',('study:'+identifier(cfg),)).fetchone()
    if not row:return None
    pending=[]
    for slot in json.loads(row[0])['slots'].values():
        if slot['status']=='closed':continue
        expected=json.loads(store.run(slot['run'])['config']).get('_implementation')
        if expected and expected!=implementation():pending.append((slot['run'],expected))
    if len({expected for _,expected in pending})>1:
        raise Halt('unfinished study spans different coordinator versions; reconcile its runs individually')
    return pending[0] if pending else None


def persist(store,key,state):
    with store.db:
        store.db.execute('INSERT INTO meta VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value',(key,canonical(state)))
    atomic(store.root/state['id']/'study-state.json',state)


def charges(store,state):
    generation=evaluation=0
    for slot in state['slots'].values():
        run=store.run(slot['run'])
        generation+=run['used']+run['reserved']
        evaluation+=run['eval_used']+run['eval_reserved']
    return generation,evaluation


def explorer_spec(cfg,parent,directory):
    server=cfg['training']['recipe'].get('candidate_server')
    if not server:raise Halt('iterated exploration requires an owned native candidate_server template')
    directory.mkdir(parents=True,exist_ok=True)
    base_name=cfg['roles']['solver']['model']
    base=cfg['models'][base_name]
    config=directory/'server.json'
    if not config.exists():
        value=json.loads(Path(server['config']).read_text())
        value.update(model=base['package'],model_id='dreamer-explorer-'+digest(str(directory))[:20],bearer_token=secrets.token_urlsafe(32))
        for key in ('lora','ara','steering'):value.pop(key,None)
        if value.get('prompt_cache_dir'):value['prompt_cache_dir']=str(directory/'prompt-cache')
        atomic(config,value)
    value=json.loads(config.read_text())
    host=value.get('host','127.0.0.1')
    if host in ('0.0.0.0','::'):host='127.0.0.1'
    state=directory/'state'
    model=dict(base,url=f'http://{host}:{value["port"]}',model=value['model_id'],variant=base.get('variant',base['model']),fingerprint=parent['fingerprint'],
               base_fingerprint=base.get('base_fingerprint',base['fingerprint']),lora_options=parent['options'],
               bearer_token_file=str(state/'owned-worker.token'))
    model.pop('bearer_token_env',None)
    cfg['models']['__strand_explorer__']=model
    for role in ('proposer','solver','consolidator'):
        if cfg['roles'][role]['model']==base_name:cfg['roles'][role]['model']='__strand_explorer__'
    return {'binary':server['binary'],'binary_sha256':file_hash(server['binary']),'config':str(config),'config_sha256':file_hash(config),
            'state':str(state),'options':parent['options']}


def start_explorer(spec):
    if file_hash(spec['config'])!=spec['config_sha256']:raise Halt('frozen explorer configuration changed')
    if spec.get('binary_sha256') and file_hash(spec['binary'])!=spec['binary_sha256']:raise Halt('frozen explorer binary changed')
    state=Path(spec['state'])
    pointer=state.parent/'active-state.json'
    if pointer.exists():state=Path(json.loads(pointer.read_text())['path'])
    if (state/'owner.json').exists() and not workers.verify_owner(json.loads((state/'owner.json').read_text())):
        number=1
        while (state.parent/f'state-{number}').exists():number+=1
        state=state.parent/f'state-{number}'
    atomic(pointer,{'path':str(state)})
    return workers.start(spec['binary'],spec['config'],state,60,spec['options'])


def candidate(store,rid,cfg):
    root=store.root/rid
    manifest=store.read(rid,'native-output-manifest.json')
    for path,expected in manifest['files'].items():
        if file_hash(path)!=expected:raise Halt('candidate artifact changed')
    base=cfg['models'][cfg['roles']['solver']['model']]
    mode=cfg['training']['mode']
    path=root/'native-output/adapters/lora-options.json' if mode=='lora' else Path(manifest['projection'])
    if not path.is_file():raise Halt('native candidate application asset is missing')
    return {'run':rid,'mode':mode,'options':str(path) if mode=='lora' else None,'ara_projection':str(path) if mode=='ara' else None,
            'files':manifest['files'],'fingerprint':digest([base.get('base_fingerprint',base['fingerprint']),manifest['files']]),
            'dataset':str(root/'dataset.jsonl'),'manifest':str(root/'dataset-manifest.json')}


def run(cfg,store,allocation_seconds=None,until='evaluate'):
    from .__main__ import execute
    from .config import verify_inputs
    verify_inputs(cfg)
    if cfg['evaluation']['decision']=='self_approval' and cfg['purpose']!='learning':
        raise Halt('self-approval requires a learning study')
    if cfg['purpose']=='learning':
        if not cfg['training']['recipe'].get('validate') or not cfg['training']['recipe'].get('train'):
            raise Halt('learning study requires actual native validate/train recipes')
        if cfg['training']['mode']!='lora':raise Halt('strand runner currently supports native LoRA; other modes remain standalone')
        assessment=cfg['evaluation']['suite'] or (cfg['evaluation'].get('approval_questions') if cfg['evaluation']['decision']=='self_approval' else None)
        if until=='evaluate' and (not assessment or not cfg['training']['recipe'].get('candidate_server')):
            raise Halt('learning strand handoff requires an independent suite and owned cold-evaluation server recipe')
        if cfg['study']['iterations']>1 and (cfg['study']['policy'] not in ('fixed_lineage','self_approval') or cfg['study']['continuation']!='cumulative_refit'):
            raise Halt('multi-round learning requires explicit lineage policy and cumulative_refit until native new-data continuation is qualified')
        if (cfg['study']['policy']=='self_approval')!=(cfg['evaluation']['decision']=='self_approval'):
            raise Halt('self-approval studies require matching explicit study and evaluation policies')
    elif cfg['purpose']!='observation':
        raise Halt('diagnostic banks are not study training strands')
    seconds=cfg['limits']['wall_seconds'] if allocation_seconds is None else allocation_seconds
    if type(seconds) is not int or seconds<1:raise ValueError('allocation seconds must be positive')
    sid=identifier(cfg);key='study:'+sid
    row=store.db.execute('SELECT value FROM meta WHERE key=?',(key,)).fetchone()
    state=json.loads(row[0]) if row else {'id':sid,'slots':{},'allocations':[]}
    start_generation,start_evaluation=charges(store,state)
    deadline=time.time()+seconds
    state['allocations'].append({'started':time.time(),'deadline':deadline,'generation_budget':cfg['limits']['generated_tokens'],
                                'evaluation_budget':cfg['limits']['evaluation_tokens'],'config_digest':digest(cfg)})
    state['status']='running';state['reason']=None
    state.pop('requested_stop',None)
    persist(store,key,state)
    for strand in range(cfg['study']['strands']):
        for condition,overrides in sorted(cfg['study']['conditions'].items()):
            parent=None
            for generation in range(cfg['study']['iterations']):
                slot_key=f'{strand}/{condition}/{generation}'
                slot=state['slots'].get(slot_key)
                if slot and slot['status']=='closed':
                    parent=slot.get('candidate')
                    if slot.get('continue_lineage') is False:break
                    continue
                spent_generation,spent_evaluation=charges(store,state)
                remaining_generation=cfg['limits']['generated_tokens']-(spent_generation-start_generation)
                remaining_evaluation=cfg['limits']['evaluation_tokens']-(spent_evaluation-start_evaluation)
                if time.time()>=deadline or min(remaining_generation,remaining_evaluation)<1:
                    state['status']='interrupted';state['reason']='execution allocation exhausted';persist(store,key,state);return state
                if slot is None:
                    current=copy.deepcopy(cfg)
                    current['generation']=generation;current['generations']=1
                    current['master_seed']=seed(cfg['master_seed'],cfg['experiment'],'independent-strand',strand)
                    current['study'].update(strand=strand,condition=condition,strands=1,iterations=1,cumulative_datasets=[])
                    if not isinstance(overrides,dict) or set(overrides)-{'sampling','seeding','roles'}:raise ValueError('unsupported condition override')
                    for section,values in overrides.items():
                        if section=='roles':
                            for role,settings in values.items():current['roles'].setdefault(role,{}).update(settings)
                        else:current[section].update(values)
                    current['limits']['generated_tokens']=remaining_generation
                    current['limits']['evaluation_tokens']=remaining_evaluation
                    spec=None
                    if current['purpose']=='learning':
                        if generation:
                            if not parent:raise Halt('previous round has no verified candidate')
                            for path,expected in parent['files'].items():
                                if file_hash(path)!=expected:raise Halt('previous candidate changed')
                            current['study']['cumulative_datasets']=[{'dataset':parent['dataset'],'manifest':parent['manifest']}]
                            for path in (parent['dataset'],parent['manifest']):current['_input_hashes'][path]=file_hash(path)
                        if generation or current['study']['manage_initial_worker']:
                            base=current['models'][current['roles']['solver']['model']]
                            reference=parent if generation else {'fingerprint':base['fingerprint'],'options':base.get('lora_options')}
                            spec=explorer_spec(current,reference,store.root/sid/'workers'/digest(slot_key)[:20])
                    profile=store.root/sid/'profiles'/(digest([slot_key,current])+'.json')
                    atomic(profile,{key:value for key,value in current.items() if not key.startswith('_')})
                    current=load(profile)
                    rid=store.create(current)
                    slot={'run':rid,'status':'planned','parent':parent,'explorer':spec,'candidate':None}
                    state['slots'][slot_key]=slot
                    persist(store,key,state)
                rid=slot['run']
                store.allocate_time(rid,min(deadline,time.time()+cfg['limits']['wall_seconds']),'bounded study execution allocation')
                owner=None
                try:
                    stage=store.run(rid)['stage']
                    if stage in ('planned','collecting'):
                        if slot.get('explorer'):owner=start_explorer(slot['explorer'])
                        result=execute(store,rid,'select')
                    else:result=None
                finally:
                    if owner:workers.stop(owner['state'])
                if result and result['status']=='interrupted':
                    slot['status']='interrupted';state['status']='interrupted';state['reason']=result['reason'];persist(store,key,state);return state
                if cfg['purpose']=='observation':
                    store.state(rid,'selected','closed','frozen-model observation; no training')
                elif until=='select':
                    slot['status']='selected';state['status']='interrupted';state['reason']='requested selection stop';state['requested_stop']='select';persist(store,key,state);return state
                else:
                    result=execute(store,rid,until)
                    if result['status']=='interrupted':
                        slot['status']='interrupted';state['status']='interrupted';state['reason']=result['reason'];persist(store,key,state);return state
                    if until!='evaluate':
                        slot['status']=result['stage'];state['status']='interrupted';state['reason']='requested stage stop';state['requested_stop']=until;persist(store,key,state);return state
                    assessment=store.read(rid,'evaluation.json')
                    if assessment.get('cold_reload_verified') is not True:
                        raise Halt('learning strand cannot advance without verified cold candidate evaluation')
                    if cfg['evaluation']['decision']=='self_approval' and not store.read(rid,'decision.json').get('experimental_advanced'):
                        slot.update(status='closed',candidate=None,continue_lineage=False,reason='self-approval did not advance this strand')
                        persist(store,key,state)
                        break
                    slot['candidate']=candidate(store,rid,json.loads(store.run(rid)['config']))
                slot['status']='closed';parent=slot.get('candidate')
                persist(store,key,state)
    state['reason']='requested slots completed or strands stopped by their recorded policy; study may be extended'
    state['status']='closed'
    persist(store,key,state)
    return state
