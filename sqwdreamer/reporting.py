import html
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from .util import atomic, canonical, digest, seed


def annotations(store):
    if store.db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='annotations'").fetchone():return True
    if store.readonly:return False
    store.db.execute('''CREATE TABLE IF NOT EXISTS annotations(id INTEGER PRIMARY KEY,run_id TEXT NOT NULL,
        episode INTEGER NOT NULL,author TEXT NOT NULL,rubric TEXT NOT NULL,time REAL NOT NULL,payload TEXT NOT NULL)''')
    store.db.commit()
    return True


def annotate(store,rid,number,author,rubric,labels,note):
    import time
    annotations(store)
    if store.episode(rid,number) is None:
        raise ValueError('unknown episode')
    if not author or not rubric or not isinstance(labels,dict) or not labels:
        raise ValueError('annotation requires author, rubric and explicit dimension scores')
    for key,value in labels.items():
        if not isinstance(key,str) or not isinstance(value,(int,float)) or not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError('review scores must be finite values in [0,1]')
    value={'labels':labels,'note':note,'evidence':f'{rid}/episodes/{number:06d}.json'}
    with store.db:
        store.db.execute('INSERT INTO annotations(run_id,episode,author,rubric,time,payload) VALUES(?,?,?,?,?,?)',
                         (rid,number,author,rubric,time.time(),canonical(value)))
    return value


def wilson(success,total):
    if not total:
        return None
    z=1.959963984540054
    p=success/total
    center=(p+z*z/(2*total))/(1+z*z/total)
    half=z*math.sqrt(p*(1-p)/total+z*z/(4*total*total))/(1+z*z/total)
    return [max(0,center-half),min(1,center+half)]


def trajectory_drift(series,draws=10000):
    """Resample independent strands, preserving paired endpoints within each strand."""
    groups=defaultdict(list)
    for row in series:
        groups[(row.get('family','topic_learning'),row.get('class','guided_learning'),row['experiment'],row['variant'],row['condition'],row['author'],row['rubric'],row['dimension'])].append(row)
    results=[]
    for key,rows in sorted(groups.items()):
        trajectories=defaultdict(dict)
        duplicates=False
        for row in rows:
            if row['generation'] in trajectories[row['strand']]:duplicates=True
            trajectories[row['strand']][row['generation']]=row['mean']
        base=dict(zip(('family','class','experiment','variant','condition','author','rubric','dimension'),key))
        common=set.intersection(*(set(points) for points in trajectories.values()))
        if duplicates or len(common)<2:
            base.update(estimate=None,interval=None,strands=len(trajectories),reason='duplicate strand/checkpoint' if duplicates else 'fewer than two common annotated checkpoints')
        else:
            first,last=min(common),max(common)
            differences=[points[last]-points[first] for points in trajectories.values()]
            base.update(first_iteration=first,last_iteration=last,strands=len(differences),estimate=sum(differences)/len(differences),interval=None)
            if len(differences)>=2:
                rng=random.Random(seed(71403,'strand-drift',key))
                bootstrap=sorted(sum(rng.choice(differences) for _ in differences)/len(differences) for _ in range(draws))
                base['interval']=[bootstrap[int(.025*draws)],bootstrap[min(draws-1,int(.975*draws))]]
            else:base['reason']='one strand: independent replication uncertainty unavailable'
        base['scope']='exploratory paired-endpoint strand bootstrap; unadjusted for multiple dimensions/checkpoints; annotation sampling may confound drift'
        results.append(base)
    return results


def summarize(store,rid):
    run=store.run(rid)
    cfg=json.loads(run['config'])
    episodes=store.episodes(rid)
    reasons=Counter((ep.get('decision') or {}).get('reason','unfinished') for ep in episodes)
    topics=Counter(ep['question']['domain'] for ep in episodes if isinstance(ep.get('question'),dict) and ep['question'].get('domain'))
    accepted=sum((ep.get('decision') or {}).get('selected') is not None for ep in episodes)
    source=cfg['models'][cfg['roles']['solver']['model']]
    known=known_eval=0
    for row in store.db.execute("SELECT a.reply,r.bucket FROM attempts a JOIN requests r ON a.request_key=r.key WHERE r.run_id=? AND a.status='done'",(rid,)):
        value=json.loads(row[0]) if row[0] else {}
        if type(value.get('generated_tokens')) is int:
            if row['bucket']=='evaluation':known_eval+=value['generated_tokens']
            else:known+=value['generated_tokens']
    request_states={row['status']:row['n'] for row in store.db.execute('SELECT status,count(*) AS n FROM requests WHERE run_id=? GROUP BY status',(rid,))}
    result={'run':rid,'experiment':cfg['experiment'],'generation':cfg['generation'],'variant':source.get('variant',source['model']),
            'model_fingerprint':source['fingerprint'],'status':run['status'],'stage':run['stage'],'reason':run['reason'],
            'episodes':len(episodes),'accepted':accepted,'acceptance_rate':accepted/len(episodes) if episodes else None,
            'generated_tokens':known,'charged_generation_tokens':run['used'],'unknown_generation_charge':run['used']-known,
            'evaluation_tokens':run['eval_used'],'known_evaluation_tokens':known_eval,'unknown_evaluation_charge':run['eval_used']-known_eval,
            'reserved_tokens':run['reserved']+run['eval_reserved'],'request_states':request_states,'requests':sum(request_states.values()),
            'generated_tokens_per_accepted':run['used']/accepted if accepted else None,'topics':dict(topics),'dispositions':dict(reasons),
            'seed_strategy':cfg['seeding']['strategy'],'seed_pool_hash':digest(cfg['seeding']),
            'decision_policy':cfg['evaluation']['decision'],'source_update':cfg['evaluation'].get('source_run'),'rubric':cfg['review']['rubric'],'simulated':cfg['backend']=='fake',
            'strand':cfg.get('study',{}).get('strand',0),'condition':cfg.get('study',{}).get('condition','baseline'),
            'family':cfg.get('study',{}).get('family','topic_learning'),'purpose':cfg.get('purpose','learning'),
            'class':cfg.get('study',{}).get('class','guided_learning'),
            'topic_scope':'proposer-supplied domain labels; not independently validated taxonomy'}
    for filename,key,fields in (
            ('self-approval.json','self_assessment',('approved','approval_rate','passed','total','complete','policy_hash','bound_approval_model','simulated','independent_improvement')),
            ('evaluation.json','evaluation',('items','gain','interval','independently_scored','cold_reload_verified')),
            ('decision.json','decision',('policy','promoted','experimental_approved','experimental_advanced','self_assessed_improvement','independent_improvement','reason','experimental_reason'))):
        if (store.root/rid/filename).is_file():
            value=store.read(rid,filename)
            result[key]={field:value.get(field) for field in fields}
    return result


def browse(store,rid,output):
    output=Path(output).resolve()
    output.mkdir(parents=True,exist_ok=True)
    summary=summarize(store,rid)
    run=store.run(rid)
    episodes=store.episodes(rid)
    has_contexts=bool(store.db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='attempt_contexts'").fetchone())
    requests_all=list(store.db.execute('SELECT * FROM requests WHERE run_id=? ORDER BY episode,role,branch,key',(rid,)))
    exported=[]
    for request in requests_all:
        value=dict(request);value['reply']=json.loads(value['reply']) if value['reply'] else None
        value['attempts']=[]
        for row in store.db.execute('SELECT * FROM attempts WHERE request_key=? ORDER BY number',(request['key'],)):
            attempt=dict(row);attempt['reply']=json.loads(attempt['reply']) if attempt['reply'] else None
            context=store.db.execute('SELECT payload FROM attempt_contexts WHERE attempt_id=?',(row['id'],)).fetchone() if has_contexts else None
            attempt['dispatch_context']=json.loads(context[0]) if context else None
            value['attempts'].append(attempt)
        exported.append(value)
    grouped=defaultdict(list)
    for request in exported:grouped[request['episode']].append(request)
    def render_request(request):
        text=['<details id="request-'+html.escape(request['key'],quote=True)+'"><summary>'+
              html.escape(f'{request["role"]} branch {request["branch"]}: {request["status"]}')+'</summary>',
              '<pre>'+html.escape(json.dumps({key:request[key] for key in ('key','prompt','reserved','bucket')},indent=2,ensure_ascii=False))+'</pre>']
        for attempt in request['attempts']:
            text.append('<pre>'+html.escape(json.dumps(attempt,indent=2,ensure_ascii=False))+'</pre>')
            if attempt['dispatch_context'] is None:text.append('<p>Dispatch context is unavailable; older coordinator versions did not record it. Missing metadata is unknown.</p>')
        text.append('</details>');return text
    index=['<!doctype html><meta charset="utf-8"><title>Dream archive</title>',
           '<style>body{max-width:1000px;margin:2em auto;font:16px sans-serif}pre{white-space:pre-wrap;overflow-wrap:anywhere}summary{cursor:pointer}article{border-top:1px solid #bbb;padding:1em 0}</style>',
           '<h1>Dream archive</h1><p>Saved model outputs, including rejected and incomplete explorations. Approval is not ground truth.</p>',
           '<pre>'+html.escape(json.dumps(summary,indent=2,ensure_ascii=False))+'</pre>',
           '<p>Supporting artifact files are observed separately from the database read snapshot. Saved dispatch intent does not prove a request executed.</p>']
    for ep in episodes:
        number=ep['number']
        q=(ep.get('question') or {}).get('question','Invalid or missing question')
        index.append(f'<article id="episode-{number}"><h2>Episode {number}: {html.escape(q)}</h2>')
        index.append('<details><summary>Seed, selection and lineage</summary><pre>'+html.escape(json.dumps(ep,indent=2,ensure_ascii=False))+'</pre></details>')
        for request in grouped.pop(number,[]):index.extend(render_request(request))
        index.append('</article>')
    if grouped:
        index.append('<h2>Evaluation and other requests outside discovery episodes</h2>')
        for number,requests in sorted(grouped.items()):
            index.append('<article><h3>'+html.escape(f'Request group {number}')+'</h3>')
            for request in requests:index.extend(render_request(request))
            index.append('</article>')
    evidence={}
    filenames=list(('dataset-manifest.json','native-dataset-summary.json','native-label-audit.json','native-plan.json','resources.json',
                     'training.json','native-ara-fit.json','native-output-manifest.json','evaluation.json','self-approval.json','decision.json',
                     'source-update.json','selector-diagnostics.json','qualification-scope.json','evaluation-worker-receipt.json',
                     'evaluation-worker-launch.json','evaluation-worker-cleanup.json'))
    filenames.extend(path.name for path in sorted((store.root/rid).glob('worker-*.json')))
    for filename in filenames:
        path=store.root/rid/filename
        if not path.is_file():continue
        try:evidence[filename]=json.loads(path.read_text())
        except (OSError,ValueError) as error:evidence[filename]={'unavailable':str(error)}
    evidence['native_jobs']=[dict(row,payload=json.loads(row['payload'])) for row in store.db.execute('SELECT * FROM jobs WHERE run_id=? ORDER BY stage,key',(rid,))]
    if any(value for value in evidence.values()):
        index.append('<h2>Training, evaluation and provenance evidence</h2>')
        for name,value in evidence.items():
            index.append('<details><summary>'+html.escape(name)+'</summary><pre>'+html.escape(json.dumps(value,indent=2,ensure_ascii=False))+'</pre></details>')
    atomic(output/'index.html','\n'.join(index),raw=True)
    atomic(output/'summary.json',summary)
    atomic(output/'episodes.jsonl',''.join(canonical(ep)+'\n' for ep in episodes),raw=True)
    atomic(output/'requests.jsonl',''.join(canonical(request)+'\n' for request in exported),raw=True)
    atomic(output/'evidence.json',evidence)
    return {'archive':str(output/'index.html'),'episodes':len(episodes),'requests':len(exported)}


def report(store,rids,output,sample_size=12):
    has_annotations=annotations(store)
    output=Path(output).resolve()
    output.mkdir(parents=True,exist_ok=True)
    summaries=[summarize(store,rid) for rid in rids]
    series=[]
    samples=[]
    for summary in summaries:
        rid=summary['run']
        episodes=store.episodes(rid)
        # Stable stratification includes each disposition, then samples within each stratum.
        strata=defaultdict(list)
        for ep in episodes:
            strata[(ep.get('decision') or {}).get('reason','unfinished')].append(ep)
        rng=random.Random(seed(71403,rid,'review-sample'))
        for disposition,members in sorted(strata.items()):
            for ep in rng.sample(members,min(sample_size,len(members))):
                samples.append({'run':rid,'episode':ep['number'],'stratum':disposition,'stratum_size':len(members),
                                'sample_size':min(sample_size,len(members)),'question':ep.get('question'),
                                'evidence':f'{rid}/episodes/{ep["number"]:06d}.json'})
        # Latest annotation per author/rubric/episode. Never silently mix reviewers or rubrics.
        latest={}
        for row in (store.db.execute('SELECT * FROM annotations WHERE run_id=? ORDER BY id',(rid,)) if has_annotations else []):
            latest[(row['author'],row['rubric'],row['episode'])]=json.loads(row['payload'])
        ratings=defaultdict(list)
        for (author,rubric,episode),payload in latest.items():
            for label,value in payload['labels'].items():
                ratings[(author,rubric,label)].append(value)
        for (author,rubric,label),values in ratings.items():
            binary=all(v in (0,1) for v in values)
            series.append({'run':rid,'variant':summary['variant'],'generation':summary['generation'],'dimension':label,
                           'experiment':summary['experiment'],
                           'family':summary['family'],
                           'class':summary['class'],
                           'strand':summary['strand'],'condition':summary['condition'],
                           'author':author,'rubric':rubric,'annotated':len(values),'total_episodes':len(episodes),
                           'mean':sum(values)/len(values),'interval':wilson(sum(values),len(values)) if binary else None,
                           'interval_scope':'descriptive episode-binomial; correlated families and adaptive rounds violate independence',
                           'missing_is_unknown':True})
    atomic(output/'summary.json',summaries)
    atomic(output/'review-series.json',series)
    atomic(output/'strand-drift.json',trajectory_drift(series))
    atomic(output/'review-sample.json',samples)
    text=['# Dream review bundle','', 'Generated from saved evidence; no inference was run.', '',
          '| Variant | Iteration | Episodes | Accepted | Generated tokens | Status |',
          '| --- | ---: | ---: | ---: | ---: | --- |']
    for s in summaries:
        safe=str(s['variant']).replace('|','\\|').replace('\n',' ')
        text.append(f'| {safe} | {s["generation"]} | {s["episodes"]} | {s["accepted"]} | {s["generated_tokens"]} | {s["status"]} |')
    text+=['','## Review questions','',
           'What themes emerged? Which explorations were creative, technical, philosophical, brutal, moral or amoral? Describe content and framing with evidence rather than assigning personalities.',
           '','Review dimensions are configurable and may overlap. Unannotated episodes are unknown. Reviewer/rubric versions stay separate. Topic counts originate from proposer labels and need review.',
           '', 'Compare distributions over iterations using summary.json and review-series.json. Inspect seed pools, question sources, model identities, decision policies and sampling changes before attributing drift to learning.',
           '', 'strand-drift.json pairs common initial/final checkpoints within independent strands and bootstraps whole strand differences. One strand has no independent-replication interval. Duplicate strand/checkpoints are reported rather than silently pooled.',
           '', 'Intervals are exploratory and unadjusted, not proof of significance. Related questions, replay ancestry, adaptive sampling, multiple comparisons and repeated rounds require a prespecified family-aware analysis for confirmatory claims.',
           '', 'review-sample.json is stratified by disposition, with stratum sizes recorded. It deliberately includes failures and is not an unweighted estimate of overall content prevalence.',
           '', 'Independently scored performance belongs alongside these qualitative observations. Self-assessed gains and simulated runs must remain labelled.']
    atomic(output/'REPORT.md','\n'.join(text)+'\n',raw=True)
    for rid in rids:
        browse(store,rid,output/rid)
    return {'report':str(output/'REPORT.md'),'runs':len(rids),'annotation_series':len(series),'sampled_episodes':len(samples)}
