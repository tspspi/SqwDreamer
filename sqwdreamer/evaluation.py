import json
import random
from collections import defaultdict
from pathlib import Path
from .selection import normalize
from .util import digest, seed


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
    return {'items':len(items),'families':sum(len(f) for f in grouped.values()),'domains':len(grouped),'gain':point,
            'interval':[samples[int(draws*.025)],samples[min(draws-1,int(draws*.975))]],
            'wins':sum(i['candidate']>i['parent'] for i in items),'losses':sum(i['candidate']<i['parent'] for i in items),
            'scope':'within-run paired families; does not measure training-seed variation'}


def selector_diagnostics(episodes,labels):
    total=len(labels)
    result={'items':total,'accepted':0,'first_correct':0,'branch_correct':0,'any_correct':0,'majority_correct':0,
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
        values=(values+[None]*4)[:4]
        correct=[v==expected for v in values]
        result['first_correct']+=int(correct[0]);result['branch_correct']+=sum(correct)
        result['any_correct']+=int(any(correct))
        result['majority_correct']+=int(values.count(expected)>=3)
        result['unanimous_wrong']+=int(all(v is not None for v in values) and len(set(values))==1 and not any(correct))
        selected=(ep.get('decision') or {}).get('selected')
        if selected is not None:
            result['accepted']+=1
            result['selected_correct']+=int(correct[selected])
            lift.append(int(correct[selected])-sum(correct)/4)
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
    result=selector_diagnostics(episodes,labels)
    result.update(labels_digest=digest(labels),predictions_digest=digest(episodes),training_eligible=False)
    engine.store.payload(engine.rid,'selector-diagnostics.json',result)
    return result


def evaluate(engine):
    cfg,store,rid=engine.cfg,engine.store,engine.rid
    suite=cfg['evaluation']['suite']
    if not suite:
        result={'independent_improvement':None,'reason':'no independent suite configured','simulated':cfg['backend']=='fake'}
        store.payload(rid,'evaluation.json',result)
        return result
    model=cfg['models'][cfg['roles']['solver']['model']]
    if not model.get('candidate_url') or not model.get('candidate_model'):
        result={'independent_improvement':None,'reason':'candidate needs a separately cold-loaded resident endpoint; current explorer is not the candidate'}
        store.payload(rid,'evaluation.json',result)
        return result
    # Candidate must be a distinct, explicitly configured native endpoint. No service is mutated here.
    from .backend import HTTPBackend
    candidate=dict(model,url=model['candidate_url'],model=model['candidate_model'])
    parent_client=HTTPBackend(model,cfg['limits']['timeout_seconds'])
    candidate_client=HTTPBackend(candidate,cfg['limits']['timeout_seconds'])
    candidate_client.probe();parent_client.probe()
    labels=[json.loads(line) for line in Path(suite).read_text().splitlines() if line.strip()]
    results=[]
    # Reuse the durable request/budget layer with separate role keys/model identities.
    original_model=cfg['roles']['blind_solver']['model']
    parent_model=cfg['roles']['solver']['model']
    candidate_name='__candidate_evaluation__'
    cfg['models'][candidate_name]=candidate
    try:
        for number,item in enumerate(labels):
            scores={}
            for name,reference,client in [('parent',parent_model,parent_client),('candidate',candidate_name,candidate_client)]:
                cfg['roles']['blind_solver']['model']=reference
                engine.clients[reference]=client
                reply=engine.request(-number-1,'blind_solver',json.dumps({'question':item['question']}),bucket='evaluation')
                try:
                    final=json.loads(reply['final'])
                    scores[name]=int(reply['finish_reason']=='stop' and normalize(final['answer'],item['answer_kind'])==normalize(item['answer'],item['answer_kind']))
                except (ValueError,KeyError,TypeError,ZeroDivisionError):
                    scores[name]=0
            results.append(dict(scores,id=item.get('id',number),domain=item.get('domain','unknown'),family=item.get('family',str(number))))
    finally:
        cfg['roles']['blind_solver']['model']=original_model
        del cfg['models'][candidate_name]
        engine.clients.pop(original_model,None);engine.clients.pop(candidate_name,None)
    result=paired(results,cfg['evaluation']['bootstrap_draws'],seed(cfg['master_seed'],'evaluation'))
    result.update(pairs=results,suite_hash=digest(labels),cold_endpoint_contacted=True,automatic_promotion=False)
    store.payload(rid,'evaluation.json',result)
    store.state(rid,'evaluated')
    return result
