"""A new evaluation trial references an immutable native update, never retrains it."""
from pathlib import Path
from .config import load
from .engine import Halt
from .native import adapter_manifest,native_events,exported_pause,ara_export
from .util import atomic,digest,file_hash,strict_json


def prepare(store,source,template,trial=0,allocation_seconds=1800):
    if type(trial) is not int or trial<0:raise ValueError('trial must be nonnegative')
    if type(allocation_seconds) is not int or allocation_seconds<1:raise ValueError('allocation seconds must be positive')
    run=store.run(source)
    cfg=strict_json(run['config'])
    mode=cfg['training']['mode']
    if cfg['purpose']!='learning' or cfg['backend']=='fake' or mode not in ('lora','ara') or run['stage'] not in ('trained','evaluated','decided'):
        raise Halt('reevaluation requires an existing completed native LoRA or ARA update')
    if any(file_hash(path)!=expected for path,expected in cfg.get('_input_hashes',{}).items()):
        raise Halt('source update inputs changed; no reevaluation prepared')
    root=store.root/source
    training=store.read(source,'training.json')
    if training.get('native_job_completed') is not True or training.get('simulated'):
        raise Halt('source has no completed native update')
    if strict_json((root/'config.json').read_text())!=cfg:raise Halt('source configuration export changed')
    jobs=list(store.db.execute("SELECT key FROM jobs WHERE run_id=? AND stage='train'",(source,)))
    if len(jobs)!=1:raise Halt('source native update needs unambiguous receipt reconciliation')
    job=root/'jobs'/jobs[0]['key']
    receipt=strict_json((job/'receipt.json').read_text())
    if receipt.get('key')!=jobs[0]['key'] or file_hash(job/'stdout.log')!=receipt.get('stdout_sha256') or file_hash(job/'stderr.log')!=receipt.get('stderr_sha256') or receipt.get('returncode')!=training.get('native_exit'):
        raise Halt('source native update receipt/log changed')
    if receipt.get('returncode')!=0 and not (mode=='lora' and receipt.get('returncode')==75 and exported_pause(native_events(job/'stdout.log'))):
        raise Halt('source native update did not publish a completed candidate')
    manifest=store.read(source,'native-output-manifest.json')
    if mode=='ara':
        if manifest.get('mode')!='ara':raise Halt('source ARA manifest mode changed')
        options=Path(manifest['projection'])
        files,fit=ara_export(native_events(job/'stdout.log'),options.parent,root/'native-output')
        if store.read(source,'native-ara-fit.json')!=fit:raise Halt('source native ARA fit evidence changed')
    else:
        options=root/'native-output/adapters/lora-options.json'
        value=strict_json(options.read_text())
        if value.get('path_base')!='options' and any(not Path(item['path']).is_absolute() for item in value.get('lora',[])):
            raise Halt('reevaluation requires options-relative or absolute native asset paths')
        files=adapter_manifest(options,options.parent)
    if files!=manifest.get('files'):raise Halt('source candidate artifact manifest changed')
    model=cfg['models'][cfg['roles']['solver']['model']]
    if manifest.get('parent_fingerprint')!=model.get('base_fingerprint',model['fingerprint']):
        raise Halt('source native candidate belongs to a different base model')
    native=cfg['training']['recipe'].get('candidate_server')
    if not native:raise Halt('reevaluation requires an owned native evaluation-server recipe')
    template=Path(template).resolve()
    controls=strict_json(template.read_text())
    pins={str(path):file_hash(path) for path in (root/'config.json',root/'training.json',root/'native-output-manifest.json',job/'receipt.json',job/'stdout.log',job/'stderr.log',template)}
    pins.update(files)
    if mode=='ara':pins[str(root/'native-ara-fit.json')]=file_hash(root/'native-ara-fit.json')
    pins.update(training.get('source_metadata_after',{}))
    if model.get('lora_options'):
        parent=Path(model['lora_options'])
        parent_files=adapter_manifest(parent,parent.parent)
        if digest([model.get('base_fingerprint',model['fingerprint']),parent_files])!=model['fingerprint']:
            raise Halt('source parent adapter identity changed or is not qualified')
        pins.update(parent_files)
    if model.get('ara_projection'):
        parent=Path(model['ara_projection']);parent_files={str(parent):file_hash(parent)}
        if digest([model.get('base_fingerprint',model['fingerprint']),parent_files])!=model['fingerprint']:
            raise Halt('source parent projection identity changed or is not qualified')
        pins.update(parent_files)
    if any(file_hash(path)!=expected for path,expected in pins.items()):raise Halt('source model metadata or artifacts changed')
    original_hash=digest(cfg)
    raw={key:value for key,value in cfg.items() if not key.startswith('_')}
    raw.update(purpose='evaluation',experiment=cfg['experiment']+'-reevaluate-'+digest([source,pins,trial])[:12],storage=str(store.root),generations=1)
    raw['limits']['wall_seconds']=allocation_seconds
    raw['evaluation'].update(source_run=source,decision='report_only',suite=cfg['evaluation']['suite'] or cfg['evaluation'].get('approval_questions'))
    if not raw['evaluation']['suite']:raise Halt('source update has no assessment questions')
    raw['training']['recipe']['candidate_server']=dict(native,config=str(template))
    profile=store.root/'reevaluation-profiles'/(digest([raw,trial])+'.json')
    atomic(profile,raw)
    resolved=load(profile)
    resolved['_input_hashes'].update(pins)
    evidence={'source_run':source,'source_config_hash':original_hash,'trial':trial,'pins':pins,
              'candidate_options':str(options),'candidate_files':files,'adaptation_mode':mode,'template_sha256':pins[str(template)],
              'resource_policy':{key:controls.get(key) for key in ('max_rss_mib','min_available_mib','max_pageout_mib','request_timeout_seconds')},
              'training_executed_in_this_run':False,'policy':'report_only'}
    resolved['_source_update_hash']=digest(evidence)
    rid=store.create(resolved)
    path=store.root/rid/'source-update.json'
    if path.exists() and store.read(rid,'source-update.json')!=evidence:raise Halt('prepared reevaluation provenance changed')
    store.payload(rid,'source-update.json',evidence)
    if store.run(rid)['stage']=='planned':
        store.event(rid,'evaluation_prepared',evidence)
        store.state(rid,'ready_for_evaluation')
    return rid


def candidate_options(engine):
    record=engine.store.read(engine.rid,'source-update.json')
    if record['source_run']!=engine.cfg['evaluation']['source_run'] or digest(record)!=engine.cfg.get('_source_update_hash'):
        raise Halt('reevaluation source binding changed')
    for path,expected in record['pins'].items():
        if file_hash(path)!=expected:raise Halt('reevaluation source or policy changed')
    options=Path(record['candidate_options'])
    mode=record.get('adaptation_mode','lora')
    if mode!=engine.cfg['training']['mode']:raise Halt('reevaluation adaptation mode changed')
    files={str(options):file_hash(options)} if mode=='ara' else adapter_manifest(options,options.parent)
    if files!=record['candidate_files']:
        raise Halt('reevaluation candidate changed')
    return options
