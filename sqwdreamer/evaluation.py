import json
import random
from collections import defaultdict
from pathlib import Path
from .selection import normalize
from .util import digest, seed, strict_json


def paired(items,draws=10000,random_seed=1):
    """Paired family resampling within domains; macro average across domains."""
    grouped = defaultdict(lambda:defaultdict(list))
    for item in items:
        grouped[item['domain']][item['family']].append(item['candidate']-item['parent'])
    if not grouped:
        return {'items':0,'gain':None,'interval':None,'reason':'no independently scored pairs'}
    def macro(groups):
        return sum(sum(x for family in families for x in family)/sum(len(f) for f in families) for families in groups)/len(groups)
    domains = [list(families.values()) for families in grouped.values()]
    point = macro(domains)
    rng = random.Random(random_seed)
    samples = sorted(macro([[rng.choice(families) for _ in families] for families in domains]) for _ in range(draws))
    families=sum(len(f) for f in grouped.values())
    interval=[samples[int(draws*.025)],samples[min(draws-1,int(draws*.975))]] if families>=2 else None
    return {'items':len(items),'families':families,'domains':len(grouped),'gain':point,
            'interval':interval,'uncertainty_limit':'fewer than two families' if families<2 else None,
            'wins':sum(i['candidate']>i['parent'] for i in items),'losses':sum(i['candidate']<i['parent'] for i in items),
            'scope':'within-run paired families; does not measure training-seed variation'}


def selector_diagnostics(episodes,labels,branches=4):
    total=len(labels)
    result={'items':total,'branches_per_question':branches,'branch_slots':total*branches,'accepted':0,'first_correct':0,'branch_correct':0,'any_correct':0,'majority_correct':0,
            'selected_correct':0,'unanimous_wrong':0,'matched_subset_lift':None}
    lift=[]
    for ep,label in zip(episodes,labels):
        kind=label['answer_kind']
        expected=normalize(label['answer'],kind)
        values=[]
        for item in ep.get('solutions',[]):
            try:
                value=normalize(item['solution']['answer'],kind) if item['finish_reason']=='stop' else None
            except (ValueError,KeyError,TypeError,ZeroDivisionError):
                value=None
            values.append(value)
        values=(values+[None]*branches)[:branches]
        correct=[v==expected for v in values]
        result['first_correct']+=int(correct[0]);result['branch_correct']+=sum(correct)
        result['any_correct']+=int(any(correct))
        result['majority_correct']+=int(values.count(expected)>=branches//2+1)
        result['unanimous_wrong']+=int(all(v is not None for v in values) and len(set(values))==1 and not any(correct))
        selected=(ep.get('decision') or {}).get('selected')
        if selected is not None:
            result['accepted']+=1
            result['selected_correct']+=int(correct[selected])
            lift.append(int(correct[selected])-sum(correct)/branches)
    result['matched_subset_lift']=sum(lift)/len(lift) if lift else None
    result['coverage']=result['accepted']/total if total else None
    result['conditional_accuracy']=result['selected_correct']/result['accepted'] if result['accepted'] else None
    result['correct_selections_per_question']=result['selected_correct']/total if total else None
    return result


def diagnose(engine,labels_path):
    if engine.cfg.get('purpose')!='diagnostic':
        raise ValueError('selector diagnostics require a training-ineligible diagnostic run')
    episodes=engine.store.episodes(engine.rid)
    if len(episodes)!=engine.cfg['episodes'] or any(not ep.get('decision') for ep in episodes):
        raise ValueError('diagnostic predictions are incomplete')
    # Seal before opening the independent answer file. No labels enter generation/replay storage.
    engine.store.payload(engine.rid,'diagnostic-seal.json',{'episodes_digest':digest(episodes),'episodes':len(episodes)})
    labels=[json.loads(line) for line in Path(labels_path).read_text().splitlines() if line.strip()]
    if len(labels)!=len(episodes):raise ValueError('diagnostic label count mismatch')
    for ep,label in zip(episodes,labels):
        if ep['question']['question']!=label['question'] or ep['question']['answer_kind']!=label['answer_kind']:
            raise ValueError('diagnostic question/answer contract mismatch')
    result=selector_diagnostics(episodes,labels,engine.cfg['branches'])
    result.update(labels_digest=digest(labels),predictions_digest=digest(episodes),training_eligible=False)
    engine.store.payload(engine.rid,'selector-diagnostics.json',result)
    return result


def evaluate(engine):
    cfg,store,rid=engine.cfg,engine.store,engine.rid
    suite=cfg['evaluation']['suite'] or (cfg['evaluation'].get('approval_questions') if cfg['evaluation']['decision']=='self_approval' else None)
    if not suite:
        result={'independent_improvement':None,'reason':'no independent suite configured','simulated':cfg['backend']=='fake'}
        store.payload(rid,'evaluation.json',result)
        return result
    model=cfg['models'][cfg['roles']['solver']['model']]
    managed_mode=bool(cfg['training']['recipe'].get('candidate_server'))
    if not managed_mode and not (model.get('candidate_url') and model.get('candidate_model')):
        result={'independent_improvement':None,'reason':'candidate needs a separately cold-loaded resident endpoint; current explorer is not the candidate'}
        store.payload(rid,'evaluation.json',result)
        return result
    # Existing services remain untouched; managed references belong to isolated owned processes.
    from .backend import HTTPBackend
    from .lifecycle import prepare_evaluation,close_evaluation
    labels=[strict_json(line) for line in Path(suite).read_text().splitlines() if line.strip()]
    scored=all('answer' in item and 'answer_kind' in item for item in labels)
    results=[{'id':item.get('id',number),'question':item['question'],'domain':item.get('domain','unknown'),'family':item.get('family',str(number))} for number,item in enumerate(labels)]
    references={}
    original_model=cfg['roles']['blind_solver']['model']
    original_cap=cfg['roles']['blind_solver']['max_tokens']
    original_instruction=cfg['roles']['blind_solver'].get('instruction')
    from .engine import target_instruction
    cfg['roles']['blind_solver']['instruction']=target_instruction(cfg)
    parent_model='__parent_evaluation__'
    candidate_name='__candidate_evaluation__'
    original_name='__original_evaluation__'
    cfg['roles']['blind_solver']['max_tokens']=cfg['evaluation']['max_tokens']
    try:
        passes=(('parent',parent_model),('candidate',candidate_name),('original',original_name)) if managed_mode else (('parent',parent_model),('candidate',candidate_name))
        for name,reference in passes:
            managed=None
            try:
                if managed_mode:
                    try:
                        managed=prepare_evaluation(engine,roles=(name,))
                    except BaseException:
                        partial=store.root/rid/'evaluation-worker-launch.json'
                        if partial.exists():
                            try:close_evaluation(engine,json.loads(partial.read_text()))
                            except Exception as error:store.event(rid,'cleanup_needs_reconciliation',{'error':str(error)})
                        raise
                    selected=managed['references'][name]
                else:
                    selected=model if name=='parent' else dict(model,url=model['candidate_url'],model=model['candidate_model'])
                references[name]=selected['fingerprint']
                cfg['models'][reference]=selected
                client=HTTPBackend(selected,cfg['limits']['timeout_seconds'])
                client.probe()
                engine.clients[reference]=client
                cfg['roles']['blind_solver']['model']=reference
                for number,item in enumerate(labels):
                    reply=engine.request(-number-1,'blind_solver',json.dumps({'question':item['question']}),bucket='evaluation')
                    results[number][name+'_metadata']={'finish_reason':reply['finish_reason'],'generated_tokens':reply['generated_tokens'],
                                                       'request_key':reply['request_key'],'seconds':reply['seconds']}
                    try:
                        final=strict_json(reply['final'])
                        if not isinstance(final,dict) or 'answer' not in final:raise ValueError('invalid prediction')
                        results[number][name+'_prediction']=final if reply['finish_reason']=='stop' else None
                        results[number][name]=int(reply['finish_reason']=='stop' and normalize(final['answer'],item['answer_kind'])==normalize(item['answer'],item['answer_kind'])) if scored else None
                    except (ValueError,KeyError,TypeError,ZeroDivisionError):
                        results[number][name]=0 if scored else None
                        results[number][name+'_prediction']=None
                        results[number][name+'_metadata']['invalid_answer']=True
            finally:
                if managed:close_evaluation(engine,managed)
    finally:
        cfg['roles']['blind_solver']['model']=original_model
        cfg['roles']['blind_solver']['max_tokens']=original_cap
        if original_instruction is None:cfg['roles']['blind_solver'].pop('instruction',None)
        else:cfg['roles']['blind_solver']['instruction']=original_instruction
        for name in (candidate_name,parent_model,original_name):
            cfg['models'].pop(name,None);engine.clients.pop(name,None)
    result=paired(results,cfg['evaluation']['bootstrap_draws'],seed(cfg['master_seed'],'evaluation')) if scored else {'items':len(results),'gain':None,'interval':None,'independent_improvement':None,'reason':'unlabelled assessment; no independent accuracy scores'}
    result.update(pairs=results,suite_hash=digest(labels),cold_endpoint_contacted=True,automatic_promotion=False,
                  cold_reload_verified=managed_mode,references=references,independently_scored=scored)
    if managed_mode and scored:
        result['candidate_vs_original']=paired([dict(row,parent=row['original']) for row in results],cfg['evaluation']['bootstrap_draws'],seed(cfg['master_seed'],'original-evaluation'))
    store.payload(rid,'evaluation.json',result)
    store.state(rid,'evaluated')
    return result
