"""Supervise a detached sampling phase and take periodic data-only snapshots."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import sqlite3
import subprocess
import sys
import time
import uuid
from .config import load
from .study_runner import identifier
from .store import Store
from .snapshot import capture,study_runs
from .util import atomic,digest
from .workers import process_identity


def checkpoint(storage,study,output):
    store=Store(storage,readonly=True)
    try:
        runs=study_runs(store,study)
        return capture(store,runs,Path(output)/('snapshot-'+str(int(time.time()))+'-'+uuid.uuid4().hex[:8]))
    finally:store.close()


def progress(storage,study):
    store=Store(storage,readonly=True)
    try:
        result=[]
        for rid in study_runs(store,study):
            run=store.run(rid)
            result.append({'run':rid,'stage':run['stage'],'status':run['status'],'used_tokens':run['used'],'reserved_tokens':run['reserved'],
                'episodes':{row['status']:row['n'] for row in store.db.execute('SELECT status,count(*) AS n FROM episodes WHERE run_id=? GROUP BY status',(rid,))},
                'completed_candidate_answers':store.db.execute("SELECT count(*) FROM requests WHERE run_id=? AND role='solver' AND status='done'",(rid,)).fetchone()[0]})
        return result
    finally:store.close()


def supervise(config,state,interval=3600,allocation_seconds=86400):
    if type(interval) is not int or interval<1 or type(allocation_seconds) is not int or allocation_seconds<1:raise ValueError('positive interval/allocation required')
    config=Path(config).resolve();cfg=load(config);study=identifier(cfg)
    state=Path(state).resolve();state.mkdir(parents=True,exist_ok=True,mode=0o700)
    status_path=state/'sampling-supervisor.json'
    with open(state/'supervisor.lock','a+b') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if status_path.exists():raise RuntimeError('supervisor state already exists; inspect it and use a fresh state for an explicit new allocation')
        record={'phase':'launch_intent','study':study,'config_hash':digest(cfg),'supervisor_pid':os.getpid(),
                'supervisor_identity':process_identity(os.getpid()),'started':time.time(),'interval_seconds':interval,
                'allocation_seconds':allocation_seconds,'scope':'sampling only; no native update or promotion',
                'snapshots':[],'checkpoint_error':None}
        atomic(status_path,record)
        command=[sys.executable,'-m','sqwdreamer','study-run','--config',str(config),'--until','select','--allocation-seconds',str(allocation_seconds)]
        source=str(Path(__file__).resolve().parent.parent)
        env=dict(os.environ,PYTHONPATH=source,PYTHONSAFEPATH='1')
        with open(state/'coordinator.stdout.log','ab') as out,open(state/'coordinator.stderr.log','ab') as err:
            child=subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=out,stderr=err,env=env)
            record.update(phase='sampling',coordinator_pid=child.pid,coordinator_identity=process_identity(child.pid))
            atomic(status_path,record)
            next_checkpoint=time.monotonic();next_heartbeat=0
            try:
                while True:
                    code=child.poll();now=time.monotonic()
                    if now>=next_checkpoint or code is not None:
                        try:
                            result=checkpoint(cfg['storage'],study,state/'snapshots')
                            record['snapshots'].append(result);record['checkpoint_error']=None
                            next_checkpoint=now+interval
                        except (OSError,ValueError,RuntimeError,sqlite3.Error) as error:
                            record['checkpoint_error']=str(error);next_checkpoint=now+min(30,interval)
                        record['next_checkpoint_epoch']=time.time()+max(0,next_checkpoint-time.monotonic())
                        atomic(status_path,record)
                    if code is not None:
                        try:record['progress']=progress(cfg['storage'],study);record.pop('progress_error',None)
                        except (OSError,ValueError,RuntimeError,sqlite3.Error) as error:record['progress_error']=str(error)
                        record.update(phase='collection_complete' if code==0 else 'interrupted',coordinator_exit=code,finished=time.time())
                        atomic(status_path,record);return record
                    if now>=next_heartbeat:
                        try:record['progress']=progress(cfg['storage'],study);record.pop('progress_error',None)
                        except (OSError,ValueError,RuntimeError,sqlite3.Error) as error:record['progress_error']=str(error)
                        record['heartbeat']=time.time();atomic(status_path,record);next_heartbeat=now+30
                    time.sleep(min(1,interval))
            except KeyboardInterrupt:
                if child.poll() is None:child.send_signal(signal.SIGINT)
                record.update(phase='interrupt_requested',heartbeat=time.time());atomic(status_path,record)
                raise


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',required=True);parser.add_argument('--state',required=True)
    parser.add_argument('--interval',type=int,default=3600);parser.add_argument('--allocation-seconds',type=int,default=86400)
    args=parser.parse_args(argv)
    return supervise(args.config,args.state,args.interval,args.allocation_seconds)


if __name__=='__main__':
    try:print(json.dumps(main(),indent=2))
    except (OSError,ValueError,RuntimeError) as error:raise SystemExit(str(error))
