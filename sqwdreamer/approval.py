"""Opt-in model judgments and a separate, never independently qualified lineage."""
import json
import time
from .util import canonical,digest,file_hash
from .engine import Halt,INSTRUCTIONS


def policy(cfg):
    role=cfg['roles']['reviewer']
    model=cfg['models'][role['model']]
    return {'version':'self-approval-v1','rubric':cfg['evaluation']['approval_rubric'],
            'adaptation_mode':cfg['training']['mode'],'training_target':cfg['training']['target'],
            'source':cfg['evaluation']['approval_source'],
            'assessment_questions':cfg['_input_hashes'].get(cfg['evaluation'].get('approval_questions') or cfg['evaluation']['suite']),
            'threshold':cfg['evaluation']['approval_threshold'],'repeats':cfg['evaluation']['approval_repeats'],
            'model':model['fingerprint'],'role':dict(role),'top_p':cfg['sampling']['top_p'],
            'temperature':role.get('temperature',cfg['sampling']['temperature']),
            'instruction':role.get('instruction',INSTRUCTIONS['reviewer'])}


def assess(engine,evaluation):
    cfg,store,rid=engine.cfg,engine.store,engine.rid
    if cfg['evaluation']['decision']!='self_approval':raise ValueError('self-approval is not enabled')
    rubric=policy(cfg)
    if rubric['source']=='configured':return votes(engine,evaluation,rubric)
    from .lifecycle import prepare_evaluation,close_evaluation
    from .backend import HTTPBackend
    if not cfg['training']['recipe'].get('candidate_server'):
        raise Halt('native approval source requires an owned candidate_server recipe')
    original=cfg['roles']['reviewer']['model']
    reference='__approval_reviewer__'
    managed=None
    try:
        try:managed=prepare_evaluation(engine,roles=(rubric['source'],))
        except BaseException:
            partial=store.root/rid/'evaluation-worker-launch.json'
            if partial.exists():close_evaluation(engine,json.loads(partial.read_text()))
            raise
        model=managed['references'][rubric['source']]
        cfg['models'][reference]=model
        cfg['roles']['reviewer']['model']=reference
        engine.clients[reference]=HTTPBackend(model,cfg['limits']['timeout_seconds'])
        engine.clients[reference].probe()
        return votes(engine,evaluation,rubric)
    finally:
        cfg['roles']['reviewer']['model']=original
        cfg['models'].pop(reference,None);engine.clients.pop(reference,None)
        if managed:close_evaluation(engine,managed)


def votes(engine,evaluation,rubric):
    cfg,store,rid=engine.cfg,engine.store,engine.rid
    judgments=[]
    for number,item in enumerate(evaluation.get('pairs',[])):
        for repeat in range(rubric['repeats']):
            record={'item':item['id'],'repeat':repeat,'verdict':'unavailable','request_keys':[]}
            if item.get('parent_prediction') and item.get('candidate_prediction'):
                episode=-2000000-number
                verdict=engine.control(episode,'reviewer',canonical({
                    'question':item['question'],'parent_response':item['parent_prediction'],
                    'candidate_response':item['candidate_prediction'],'rubric':rubric['rubric']}),repeat,bucket='evaluation')
                record['request_keys']=[row[0] for row in store.db.execute(
                    "SELECT key FROM requests WHERE run_id=? AND episode=? AND role='reviewer' AND branch BETWEEN ? AND ? ORDER BY branch",
                    (rid,episode,repeat*10,repeat*10+cfg['selection']['control_repairs']))]
                if verdict:record.update(verdict)
            judgments.append(record)
    passed=sum(row['verdict']=='pass' and row.get('severity')=='none' and not row.get('objection','').strip() for row in judgments)
    complete=bool(judgments) and all(row['verdict'] in ('pass','fail','uncertain') for row in judgments)
    rate=passed/len(judgments) if judgments else None
    approved=complete and rate>=rubric['threshold']
    result={'policy':rubric,'policy_hash':digest(rubric),'judgments':judgments,'complete':complete,
            'bound_approval_model':cfg['models'][cfg['roles']['reviewer']['model']]['fingerprint'],
            'passed':passed,'total':len(judgments),'approval_rate':rate,
            'approved':approved,'self_assessed_improvement':approved,'independent_improvement':None,
            'simulated':cfg['backend']=='fake','scope':'model judgment only; no independently qualified improvement or Stable promotion'}
    store.payload(rid,'self-approval.json',result)
    return result


def advance(engine,assessment):
    """Publish only an artifact-verified experimental pointer, with parent checks."""
    cfg,store,rid=engine.cfg,engine.store,engine.rid
    if cfg['evaluation']['decision']!='self_approval':raise ValueError('self-approval is not enabled')
    if assessment.get('policy_hash')!=digest(policy(cfg)) or store.read(rid,'self-approval.json')!=assessment:
        raise Halt('experimental assessment is not the recorded result for this policy')
    if not assessment['approved']:return {'experimental_advanced':False,'reason':'model approval threshold not met or assessment incomplete'}
    if cfg['backend']=='fake' or assessment.get('simulated'):return {'experimental_advanced':False,'reason':'simulated judgments cannot advance a native lineage'}
    if store.read(rid,'evaluation.json').get('cold_reload_verified') is not True:
        raise Halt('experimental advancement requires verified native cold reload')
    training=store.read(rid,'training.json')
    if training.get('native_job_completed') is not True or training.get('simulated'):
        raise Halt('experimental advancement requires a completed native update')
    from .study_runner import candidate
    reference=candidate(store,rid,cfg)
    if not reference['files'] or any(file_hash(path)!=expected for path,expected in reference['files'].items()):
        raise Halt('experimental candidate lacks verified native artifacts')
    model=cfg['models'][cfg['roles']['solver']['model']]
    base=model.get('base_fingerprint',model['fingerprint'])
    study=cfg['study']
    key='self-approved:'+digest([cfg['experiment'],cfg['master_seed'],study['family'],study['class'],
                               study['strand'],study['condition'],base,assessment['policy_hash']])
    value=dict(reference,generation=cfg['generation'],parent=model['fingerprint'],policy_hash=assessment['policy_hash'],
               independently_qualified=False,assessment_sha256=file_hash(store.root/rid/'self-approval.json'))
    with store.db:
        row=store.db.execute('SELECT value FROM meta WHERE key=?',(key,)).fetchone()
        previous=json.loads(row[0]) if row else None
        if previous and previous['run']==rid:
            if previous!=value:raise Halt('experimental reference changed for an already recorded run')
            return {'experimental_advanced':True,'reference_key':key,'reference':previous,'idempotent':True}
        if previous:
            if previous['fingerprint']!=model['fingerprint'] or previous['generation']+1!=cfg['generation']:
                raise Halt('stale experimental parent; no reference changed')
        elif cfg['generation']!=0 or model['fingerprint']!=base:
            raise Halt('experimental lineage must start from a clean generation zero')
        store.db.execute('INSERT INTO meta VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value',(key,canonical(value)))
        store.db.execute('INSERT INTO events(run_id,time,kind,payload) VALUES(?,?,?,?)',
                         (rid,time.time(),'self_approved_reference',canonical({'key':key,'previous':previous,'candidate':value})))
    return {'experimental_advanced':True,'reference_key':key,'reference':value,'idempotent':False}
