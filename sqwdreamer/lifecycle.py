"""Cold evaluation with separately owned, identically configured native workers."""
import json
import secrets
from pathlib import Path
from .util import atomic, digest, file_hash
from . import workers
from .engine import Halt


def prepare_evaluation(engine,roles=('parent','candidate')):
    cfg,store,rid=engine.cfg,engine.store,engine.rid
    native=cfg['training']['recipe'].get('candidate_server')
    if not native:return None
    model=cfg['models'][cfg['roles']['solver']['model']]
    mode=cfg['training']['mode']
    if cfg.get('purpose')=='evaluation':
        from .reassessment import candidate_options
        options=candidate_options(engine)
    elif mode=='ara':
        manifest=store.read(rid,'native-output-manifest.json')
        options=Path(manifest['projection'])
        if manifest.get('mode')!='ara' or manifest.get('files')!={str(options):file_hash(options)}:
            raise Halt('native ARA output identity changed')
    else:options=store.root/rid/'native-output/adapters/lora-options.json'
    if not options.is_file():raise Halt('candidate options missing before cold evaluation')
    base=json.loads(Path(native['config']).read_text())
    # These are new worker configs; the source template and every deployed config stay untouched.
    if not isinstance(base.get('port'),int) or not 1<=base['port']<65535:
        raise Halt('evaluation template must reserve two adjacent unused ports')
    owners=[]
    references={}
    root=store.root/rid/'evaluation-workers'
    root.mkdir(exist_ok=True)
    for role in roles:
        offset=1 if role=='candidate' else 0
        role_root=root/role;role_root.mkdir(exist_ok=True)
        native_config=role_root/'server.json'
        if not native_config.exists():
            value=dict(base,model=model['package'],model_id=f'dreamer-{role}-{rid}',port=base['port']+offset,
                       bearer_token=secrets.token_urlsafe(32))
            # Adapter selection belongs to the explicit native options argument, exactly once.
            for key in ('lora','ara','steering'):value.pop(key,None)
            if value.get('prompt_cache_dir'):value['prompt_cache_dir']=str(role_root/'prompt-cache')
            atomic(native_config,value)
        value=json.loads(native_config.read_text())
        pointer=role_root/'active-state.json'
        state=Path(json.loads(pointer.read_text())['path']) if pointer.exists() else role_root/'state'
        if (state/'owner.json').exists():
            previous=json.loads((state/'owner.json').read_text())
            if not workers.verify_owner(previous):
                # Retain old owner/logs and use a new session directory rather than replacing evidence.
                number=1
                while (role_root/f'state-{number}').exists():number+=1
                state=role_root/f'state-{number}'
        atomic(pointer,{'path':str(state)})
        selected_options=options if role=='candidate' else (model.get('lora_options' if mode=='lora' else 'ara_projection') if role=='parent' else None)
        store.payload(rid,'evaluation-worker-launch.json',{'owners':owners+[{'state':str(state),'pending':True}]})
        if mode=='ara':owner=workers.start(native['binary'],native_config,state,60,ara_projection=selected_options)
        else:owner=workers.start(native['binary'],native_config,state,60,selected_options)
        owners.append(owner)
        store.payload(rid,'evaluation-worker-launch.json',{'owners':owners})
        host=value.get('host','127.0.0.1')
        if host in ('0.0.0.0','::'):host='127.0.0.1'
        effective_settings={key:item for key,item in value.items() if key not in ('bearer_token','host','port','model_id')}
        references[role]={'url':f'http://{host}:{value["port"]}','model':value['model_id'],
                          'variant':model.get('variant'),'fingerprint':digest([model['fingerprint'],owner['adapter_files'],owner['binary_sha256']]),
                          'bearer_token_file':str(Path(owner['state'])/'owned-worker.token')}
        references[role]['fingerprint']=digest([model.get('base_fingerprint',model['fingerprint']),owner['adapter_files'],owner['binary_sha256'],effective_settings])
    result={'references':references,'owners':owners,'cold_reload_verified':True,'native_options_sha256':file_hash(options),'adaptation_mode':mode,
            'scope':'native startup admitted the full adapter list on an isolated candidate; this is not evidence of improvement'}
    store.payload(rid,'evaluation-worker-receipt.json',result)
    store.event(rid,'evaluation_workers_ready',result)
    return result


def close_evaluation(engine,receipt):
    outcomes=[]
    for owner in reversed(receipt['owners']):
        try:
            state=Path(owner['state'])
            if owner.get('pending') and not (state/'owner.json').exists() and not (state/'launch-intent.json').exists():
                outcomes.append({'stopped':True,'state':str(state),'never_started':True})
                continue
            outcomes.append(workers.stop(owner['state']))
        except (OSError,ValueError,RuntimeError) as error:
            outcomes.append({'stopped':False,'state':owner['state'],'error':str(error)})
    engine.store.payload(engine.rid,'evaluation-worker-cleanup.json',outcomes)
    engine.store.event(engine.rid,'evaluation_workers_cleanup',outcomes)
    if any(not outcome.get('stopped') for outcome in outcomes):
        raise Halt('owned evaluation worker cleanup needs reconciliation; shared services were not signalled')
