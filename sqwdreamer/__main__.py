import argparse
import json
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from . import __version__
from .config import load, identity
from .store import Store
from .engine import Engine, Halt
from .util import canonical, atomic
from . import backend, reporting, native


def execute(store,rid,until):
    engine=Engine(store,rid)
    try:
        stage=store.run(rid)['stage']
        if engine.cfg['evaluation']['decision']=='self_approval' and engine.cfg['purpose']!='learning':
            raise Halt('self-approval is a learning policy; observation and diagnostics remain training-ineligible')
        if until=='evaluate' and engine.cfg['evaluation']['decision']=='self_approval' and not (engine.cfg['evaluation']['suite'] or engine.cfg['evaluation'].get('approval_questions')):
            raise Halt('self-approval needs explicit assessment questions or an evaluation suite before collection')
        if until=='evaluate' and engine.cfg['evaluation']['decision']=='self_approval' and engine.cfg['evaluation']['approval_source']!='configured' and not engine.cfg['training']['recipe'].get('candidate_server'):
            raise Halt('native approval source requires an owned candidate_server recipe before collection')
        if until in ('train','evaluate') and engine.cfg['backend']!='fake' and engine.cfg['purpose']!='evaluation':
            recipe=engine.cfg['training']['recipe']
            if not recipe.get('validate') or not recipe.get('train'):
                raise Halt('native validate/train recipe required before allocating collection for a training run; use --until select for collection only')
            if engine.cfg['training']['mode']=='full':
                raise Halt('full fine-tuning binding is not qualified; no collection dispatched')
            expected='streamyqwen-train-'+engine.cfg['training']['mode']
            if any(not Path(recipe[phase][0]).name.startswith(expected) for phase in ('validate','train')):
                raise Halt('native recipe executable differs from the selected adaptation mode; no collection dispatched')
            if engine.cfg['training']['mode']=='lora' and engine.cfg['training'].get('require_mask_audit',True) and not engine.cfg['training'].get('label_inspector'):
                raise Halt('native label_inspector required before training allocation; collection-only mode remains available')
        if stage in ('planned','collecting'):
            if engine.cfg['purpose']=='evaluation':raise Halt('evaluation-only run needs a verified source update before execution')
            engine.collect()
        if until=='select':
            return reporting.summarize(store,rid)
        if store.run(rid)['stage']=='selected':
            engine.export()
        if until=='export':
            return reporting.summarize(store,rid)
        if store.run(rid)['stage'] in ('exported','training'):
            native.train(engine)
        if until=='train':
            return reporting.summarize(store,rid)
        if store.run(rid)['stage'] in ('trained','ready_for_evaluation'):
            from .evaluation import evaluate
            evaluate(engine)
            store.state(rid,'evaluated')
        if store.run(rid)['stage']=='evaluated':
            decision={'policy':engine.cfg['evaluation']['decision'],'promoted':False,'independent_improvement':None,
                      'reason':'report only; no qualified automatic promotion'}
            if decision['policy']=='self_approval':
                from .approval import assess,advance
                assessment=assess(engine,store.read(rid,'evaluation.json'))
                decision.update(experimental_approved=assessment['approved'],self_assessed_approval_rate=assessment['approval_rate'],
                                assessment_policy_hash=assessment['policy_hash'],self_assessed_improvement=assessment['self_assessed_improvement'])
                outcome=advance(engine,assessment)
                if 'reason' in outcome:decision['experimental_reason']=outcome.pop('reason')
                decision.update(outcome)
                decision['reason']='opt-in model assessment; experimental reference only, no independently qualified promotion'
            store.payload(rid,'decision.json',decision)
            store.state(rid,'decided','closed')
        return reporting.summarize(store,rid)
    except Halt as error:
        current=store.run(rid)
        store.state(rid,current['stage'],'interrupted',str(error))
        return reporting.summarize(store,rid)
    except KeyboardInterrupt:
        current=store.run(rid)
        store.state(rid,current['stage'],'interrupted','operator interrupt; reconcile native receipts before resume')
        raise


def main(argv=None):
    parser=argparse.ArgumentParser(description='Resumable native StreamyQwen experiments')
    parser.add_argument('--version',action='version',version=__version__)
    sub=parser.add_subparsers(dest='command',required=True)
    for name in ('dry-run','probe','run','smoke','plan','study-run'):
        p=sub.add_parser(name);p.add_argument('--config',required=True)
        if name=='plan':p.add_argument('--output')
        if name=='study-run':p.add_argument('--allocation-seconds',type=int)
        if name in ('run','smoke','study-run'):
            p.add_argument('--until',choices=('select','export','train','evaluate'),default='evaluate')
            p.add_argument('--self-approval',action='store_true')
            p.add_argument('--mode',choices=('lora','ara','full'))
    for name in ('resume','reevaluate','inspect','browse','report','compare','snapshot','export-dataset','replay-selection','annotate','diagnose','search','estimate'):
        p=sub.add_parser(name);p.add_argument('--storage',default='runs')
        if name=='snapshot':
            source=p.add_mutually_exclusive_group(required=True)
            source.add_argument('--runs',nargs='+');source.add_argument('--study')
        elif name in ('report','compare'):
            p.add_argument('--runs',nargs='+',required=True)
        else:
            p.add_argument('--run',required=True)
        if name=='resume':
            p.add_argument('--until',choices=('select','export','train','evaluate'),default='evaluate')
            p.add_argument('--allocation-seconds',type=int,help='explicit new wall-time allocation; preserves token charges and frozen inputs')
        if name=='reevaluate':
            p.add_argument('--template',required=True,help='explicit native server template for a new report-only evaluation')
            p.add_argument('--trial',type=int,default=0)
            p.add_argument('--allocation-seconds',type=int,default=1800)
        if name in ('inspect','annotate'):p.add_argument('--episode',type=int)
        if name in ('browse','report'):p.add_argument('--output')
        if name=='snapshot':p.add_argument('--output',required=True)
        if name=='annotate':
            p.add_argument('--author',required=True);p.add_argument('--rubric',required=True)
            p.add_argument('--labels',required=True,help='JSON object of review dimension scores in [0,1]')
            p.add_argument('--note',default='')
        if name=='diagnose':p.add_argument('--labels',required=True)
        if name=='search':
            p.add_argument('--query',required=True);p.add_argument('--limit',type=int,default=100);p.add_argument('--role')
        if name=='estimate':
            p.add_argument('--deadline',required=True);p.add_argument('--episodes',type=int);p.add_argument('--accepted',type=int)
            p.add_argument('--supervised-tokens',type=int);p.add_argument('--native-log')
            p.add_argument('--evaluation-seconds',type=float,default=1800);p.add_argument('--cleanup-seconds',type=float,default=900)
            p.add_argument('--margin',type=float,default=2)
    args=parser.parse_args(argv)
    store=None
    try:
        if hasattr(args,'config'):
            cfg=load(args.config)
            if getattr(args,'self_approval',False):
                cfg['evaluation']['decision']='self_approval'
                if args.command=='study-run':cfg['study']['policy']='self_approval'
            if getattr(args,'mode',None):cfg['training']['mode']=args.mode
            if args.command=='study-run':
                from .study_runner import run,frozen_pending
                store=Store(cfg['storage'])
                pending=frozen_pending(cfg,store)
                if pending:
                    from .recovery import resume_saved
                    store.close();store=None
                    return resume_saved(cfg['storage'],pending[0],pending[1],argv if argv is not None else sys.argv[1:])
                with store.lock():result=run(cfg,store,args.allocation_seconds,args.until)
            elif args.command=='plan':
                from .study import plan
                result=plan(cfg,args.output or str(Path(cfg['storage'])/'study'))
            elif args.command=='dry-run':
                result={'configuration':cfg,'run_id':identity(cfg)[:20],'resources':native.resources(cfg['execution']),
                        'inference_executed':False,'training_executed':False,'native_fit_qualified':False}
            elif args.command=='probe':
                results={}
                for role in cfg['roles']:
                    name=cfg['roles'][role]['model']
                    if name not in results:results[name]=backend.backend(cfg,role).probe()
                output=Path(cfg['storage'])/'capabilities'/f'{identity(cfg)}.json'
                atomic(output,results)
                result={'capabilities':str(output),'profiles':list(results),'training_qualified':False}
            else:
                if cfg['generations']!=1:
                    raise ValueError('automatic multi-round model transitions are not yet qualified; use explicit generation profiles')
                store=Store(cfg['storage'])
                with store.lock():
                    rid=store.create(cfg)
                    result=execute(store,rid,args.until)
        else:
            read_only=args.command in ('inspect','browse','report','compare','snapshot','search','estimate')
            store=Store(args.storage,readonly=read_only)
            if args.command in ('resume','export-dataset','replay-selection','diagnose'):
                from .config import implementation
                saved=json.loads(store.run(args.run)['config']).get('_implementation')
                if saved and saved!=implementation():
                    from .recovery import resume_saved
                    store.close();store=None
                    return resume_saved(Path(args.storage).resolve(),args.run,saved,argv if argv is not None else sys.argv[1:])
            with (nullcontext() if read_only else store.lock()):
                if args.command=='resume':
                    if args.allocation_seconds is not None:
                        if args.allocation_seconds<1:raise ValueError('allocation seconds must be positive')
                        store.allocate_time(args.run,time.time()+args.allocation_seconds,'explicit operator resume allocation')
                    result=execute(store,args.run,args.until)
                elif args.command=='reevaluate':
                    from .reassessment import prepare
                    rid=prepare(store,args.run,args.template,args.trial,args.allocation_seconds)
                    result=execute(store,rid,'evaluate')
                elif args.command=='diagnose':
                    from .evaluation import diagnose
                    result=diagnose(Engine(store,args.run),args.labels)
                elif args.command=='inspect':
                    result=store.episode(args.run,args.episode) if args.episode is not None else reporting.summarize(store,args.run)
                elif args.command=='search':result=store.search(args.run,args.query,args.limit,args.role)
                elif args.command=='estimate':
                    from .capacity import estimate
                    result=estimate(store,args.run,args.deadline,args.episodes,args.accepted,args.supervised_tokens,args.native_log,
                                    args.evaluation_seconds,args.cleanup_seconds,args.margin)
                elif args.command=='browse':result=reporting.browse(store,args.run,args.output or str(store.root/args.run/'archive'))
                elif args.command=='report':result=reporting.report(store,args.runs,args.output or str(store.root/'review'))
                elif args.command=='compare':result=[reporting.summarize(store,rid) for rid in args.runs]
                elif args.command=='snapshot':
                    from .snapshot import capture,study_runs
                    result=capture(store,study_runs(store,args.study) if args.study else args.runs,args.output)
                elif args.command=='export-dataset':result=Engine(store,args.run).export()
                elif args.command=='replay-selection':
                    from .selection import decide
                    engine=Engine(store,args.run)
                    values=[]
                    for ep in store.episodes(args.run):
                        if ep.get('question') and ep.get('solutions'):
                            fraction=engine.cfg['selection'].get('vote_fraction') if engine.cfg['selection']['policy']=='v3' else None
                            values.append({'episode':ep['number'],'decision':decide(ep['question'],ep['solutions'],engine.cfg['selection']['support'],ep.get('reformulation'),ep.get('blind'),ep.get('critics',{}),ep.get('reformulation_review'),fraction)})
                    store.payload(args.run,'replayed-selection.json',values)
                    result=values
                elif args.command=='annotate':result=reporting.annotate(store,args.run,args.episode,args.author,args.rubric,json.loads(args.labels),args.note)
        print(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))
        if isinstance(result,dict) and result.get('status')=='interrupted':
            if args.command=='study-run' and result.get('requested_stop')==args.until:return 0
            return 2
        return 0
    except (ValueError,RuntimeError,OSError) as error:
        print(type(error).__name__+': '+str(error),file=sys.stderr)
        return 1
    finally:
        if store:store.close()


if __name__=='__main__':
    sys.exit(main())
