"""Explicit, journalled exclusive windows for an operator-supplied guardian deployment."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import urllib.request
import uuid
from .util import atomic, canonical, digest, file_hash, strict_json
from . import workers


def alive(pid):
    value=workers.process_identity(pid)
    return value if value and '<defunct>' not in value else None


def processes():
    rows=[]
    for line in subprocess.check_output(['ps','-eo','pid=,args='],text=True).splitlines():
        parts=line.strip().split(None,1)
        if len(parts)==2:rows.append((int(parts[0]),parts[1]))
    return rows


class Window:
    def __init__(self,plan,state):
        self.plan=strict_json(Path(plan).read_text())
        required={'production','pins','work_root','native_roots','lease_files','workers','commands','maximum_seconds','cleanup_seconds'}
        if not isinstance(self.plan,dict) or set(self.plan)!=required:raise ValueError('unsupported exclusive-window plan keys')
        self.root=Path(self.plan['production']).resolve()
        self.state=Path(state).resolve()
        if self.root==self.state or self.root in self.state.parents:raise ValueError('window state must be outside production')
        if Path(self.plan['work_root']).resolve() not in self.state.parents:raise ValueError('window state must be inside the isolated work root')
        for key in ('maximum_seconds','cleanup_seconds'):
            if type(self.plan[key]) is not int or self.plan[key]<1:raise ValueError('window durations must be positive integers')
        if self.plan['cleanup_seconds']>=self.plan['maximum_seconds']:raise ValueError('window needs a positive work allocation')
        if not self.plan['lease_files'] or not self.plan['commands']:raise ValueError('window needs explicit leases and commands')
        for key in ('lease_files','native_roots'):
            if not isinstance(self.plan[key],list) or not self.plan[key] or any(not isinstance(p,str) or not Path(p).is_absolute() for p in self.plan[key]):
                raise ValueError('window '+key+' must be nonempty absolute path lists')
        for path in self.plan['native_roots']:
            root=Path(path).resolve()
            if root==self.root or root in self.root.parents or self.root in root.parents:raise ValueError('experiment and production trees must be disjoint')
        if not isinstance(self.plan['workers'],list):raise ValueError('window workers must be a list')
        for spec in self.plan['workers']:
            if not isinstance(spec,dict) or set(spec)!={'binary','config','state'} or any(not isinstance(p,str) or not Path(p).is_absolute() for p in spec.values()):
                raise ValueError('worker entries require absolute binary, config and state paths')
            if any(spec[key] not in self.plan['pins'] for key in ('binary','config')):raise ValueError('worker inputs must be pinned')
        for command in self.plan['commands']:
            if not isinstance(command,list) or not command or any(not isinstance(x,str) or not x for x in command):raise ValueError('window commands must be argument arrays')
        required_pins={str(self.root/name) for name in ('guardian.py','supervisor_pages.py','run-service.sh','server.json','source/bin/streamyqwen-serve')}
        if not required_pins<=set(self.plan['pins']):raise ValueError('production executable/configuration pins are incomplete')
        self.leases=[];self.children=[];self.record=None

    def pins(self):
        if any(file_hash(path)!=pin for path,pin in self.plan['pins'].items()):raise RuntimeError('pinned production or experiment input changed')

    def native_processes(self):
        result=[]
        for pid,args in processes():
            if pid==os.getpid():continue
            native=Path(args.split()[0]).name.startswith('streamyqwen-') or '-m sqwdreamer.native ' in args
            native=native or any('-m sqwdreamer '+command+' ' in args for command in ('run','study-run','resume','reevaluate'))
            if native and any(str(Path(root).resolve()) in args for root in self.plan['native_roots']):result.append(pid)
        return result

    def identities(self):
        owner=strict_json((self.root/'owner.json').read_text())
        guardian=owner['guardian_pid'];native=owner['server_pid']
        launcher=int(subprocess.check_output(['ps','-p',str(guardian),'-o','ppid='],text=True).strip())
        identities={str(pid):alive(pid) for pid in (guardian,native,launcher)}
        if not all(identities.values()):raise RuntimeError('production owner is not fully live')
        if 'guardian.py' not in identities[str(guardian)]:raise RuntimeError('unexpected production guardian')
        if str(self.root/'run-service.sh') not in identities[str(launcher)]:raise RuntimeError('unexpected production launcher')
        if str(self.root/'source/bin/streamyqwen-serve') not in identities[str(native)]:raise RuntimeError('unexpected production native process')
        if Path('/proc',str(guardian),'cwd').resolve()!=self.root:raise RuntimeError('guardian working directory differs')
        return {'guardian':guardian,'native':native,'launcher':launcher,'identities':identities}

    def health(self):
        cfg=strict_json((self.root/'server.json').read_text());host=cfg.get('host','127.0.0.1')
        if host in ('0.0.0.0','::'):host='127.0.0.1'
        headers={'Authorization':'Bearer '+cfg['bearer_token']} if cfg.get('bearer_token') else {}
        request=urllib.request.Request('http://'+host+':'+str(cfg.get('port',8080))+'/v1/models',headers=headers)
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request,timeout=5) as response:value=json.load(response)
        if not any(item.get('id')==cfg['model_id'] for item in value.get('data',[])):raise RuntimeError('production model is not advertised')
        return True

    def preflight(self):
        if not sys.platform.startswith('linux'):raise RuntimeError('guardian-window process qualification currently requires Linux')
        self.pins()
        for spec in self.plan['workers']:
            if Path(spec['state']).exists():raise RuntimeError('planned worker state already exists; choose a fresh state directory')
            cfg=strict_json(Path(spec['config']).read_text())
            if not isinstance(cfg,dict) or not cfg.get('model') or not cfg.get('model_id') or type(cfg.get('port')) is not int:
                raise ValueError('owned worker requires an explicit model, model_id and port')
        if (self.root/'STOP').exists():raise RuntimeError('production STOP already exists; no ownership assumed')
        if self.native_processes():raise RuntimeError('native experiment already active; no window prepared')
        owner=self.identities();self.health()
        return {'preflight':True,'production_healthy':True,'production_owner':owner,'model_processes_started':False,
                'maximum_seconds':self.plan['maximum_seconds'],'requires_explicit_downtime_approval':True}

    def save(self,phase,**values):
        self.record.update(phase=phase,updated=time.time(),**values)
        atomic(self.state/'window.json',self.record)

    def environment(self,launcher):
        raw=Path('/proc',str(launcher),'environ').read_bytes()
        return dict(item.decode().split('=',1) for item in raw.split(b'\0') if item)

    def wait_original_exit(self,timeout=90):
        deadline=time.monotonic()+timeout
        while time.monotonic()<deadline:
            remaining=[pid for pid,identity in self.record['production_owner']['identities'].items() if alive(int(pid))==identity]
            if not remaining:return
            time.sleep(.25)
        raise RuntimeError('original production processes have not exited; reconcile before restoration')

    def release(self):
        for handle in reversed(self.leases):handle.close()
        self.leases=[]

    def acquire(self):
        try:
            for path in sorted(set(self.plan['lease_files'])):
                handle=open(path,'a+b')
                try:fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BaseException:handle.close();raise
                self.leases.append(handle)
        except BaseException:self.release();raise

    def stop_new_workers(self):
        prior=set(self.record['prior_owner_files'])
        for root in self.plan['native_roots']:
            for path in Path(root).rglob('owner.json'):
                if str(path) in prior:continue
                owner=strict_json(path.read_text())
                if owner.get('owned') is True:workers.stop(path.parent)

    def restore(self):
        if self.record is None:self.record=strict_json((self.state/'window.json').read_text())
        if self.record['plan_hash']!=digest(self.plan):raise RuntimeError('window plan changed before restoration')
        self.pins()
        if self.record['phase']=='restored':self.health();return
        self.stop_new_workers()
        if self.native_processes() or any(child.poll() is None for child in self.children):
            self.save('needs_reconciliation',reason='native job or coordinator still active; production remains stopped')
            raise RuntimeError('live native work prevents production restoration')
        if self.record.get('stop_intent'):self.wait_original_exit()
        stop=self.root/'STOP'
        if not stop.exists() and not self.record.get('stop_intent'):
            self.health();self.save('restored',production_was_not_stopped=True);return
        if (stop.exists() and stop.read_text()!=self.record['stop_token']) or (not stop.exists() and not self.record.get('restore_intent')):
            self.save('needs_reconciliation',reason='STOP sentinel is missing or belongs to another operator')
            raise RuntimeError('STOP ownership changed; no production state modified')
        self.release()
        self.save('restore_intent',restore_intent=True)
        if stop.exists():stop.unlink()
        launchers=[pid for pid,args in processes() if str(self.root/'run-service.sh') in args]
        if not launchers:
            env=strict_json((self.state/'production-environment.json').read_text())
            with open(self.state/'production-restore.log','ab') as log:
                child=subprocess.Popen(['/bin/sh',str(self.root/'run-service.sh')],cwd=self.root,env=env,
                    stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
            self.save('production_starting',restore_launcher=child.pid)
        deadline=time.monotonic()+180
        while time.monotonic()<deadline:
            try:
                self.health();owner=self.identities()
                self.save('restored',restored_owner=owner);return
            except (OSError,ValueError,RuntimeError,subprocess.SubprocessError):time.sleep(.5)
        self.save('needs_reconciliation',reason='production launcher started but endpoint readiness is unverified')
        raise RuntimeError('production readiness timeout; inspect existing launcher, never launch a duplicate')

    def execute(self):
        preflight=self.preflight()
        deadline=time.monotonic()+self.plan['maximum_seconds']-self.plan['cleanup_seconds']
        self.state.mkdir(parents=True,exist_ok=False,mode=0o700)
        owner=preflight['production_owner']
        # Retain exact launcher environment privately; never print or include it in review exports.
        env=self.environment(owner['launcher'])
        atomic(self.state/'production-environment.json',env)
        self.record={'plan_hash':digest(self.plan),'production_owner':owner,'stop_token':'SqwDreamer window '+uuid.uuid4().hex+'\n',
            'started':time.time(),'prior_owner_files':[str(p) for root in self.plan['native_roots'] for p in Path(root).rglob('owner.json')]}
        self.save('prepared')
        created=False
        try:
            with (self.root/'STOP').open('x') as out:
                out.write(self.record['stop_token']);out.flush();os.fsync(out.fileno())
            created=True;self.save('stop_intent',stop_intent=True)
            guardian=owner['guardian']
            if alive(guardian)!=owner['identities'][str(guardian)]:raise RuntimeError('guardian identity changed; no signal sent')
            os.kill(guardian,signal.SIGTERM)
            self.wait_original_exit()
            self.acquire();self.save('exclusive')
            for spec in self.plan['workers']:
                workers.start(spec['binary'],spec['config'],spec['state'],60)
            for number,command in enumerate(self.plan['commands']):
                remaining=int(deadline-time.monotonic())
                if remaining<1:raise RuntimeError('exclusive work allocation exhausted')
                argv=[item.replace('{remaining_seconds}',str(remaining)) for item in command]
                environment=dict(os.environ,PYTHONPATH=self.plan['work_root'],PYTHONSAFEPATH='1')
                with open(self.state/f'phase-{number}.stdout.log','ab') as out,open(self.state/f'phase-{number}.stderr.log','ab') as err:
                    child=subprocess.Popen(argv,cwd=self.plan['work_root'],env=environment,stdin=subprocess.DEVNULL,stdout=out,stderr=err)
                    self.children.append(child);self.save('running',command=number,coordinator_pid=child.pid)
                    try:code=child.wait(timeout=max(1,int(deadline-time.monotonic())))
                    except (subprocess.TimeoutExpired,KeyboardInterrupt):
                        child.send_signal(signal.SIGINT)
                        try:child.wait(timeout=60)
                        except subprocess.TimeoutExpired:pass
                        raise
                self.save('phase_finished',command=number,returncode=code)
                if code:raise RuntimeError('experiment phase did not complete; evidence retained')
        finally:
            if created:self.restore()
            else:self.release()


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',required=True);parser.add_argument('--state',required=True)
    action=parser.add_mutually_exclusive_group()
    action.add_argument('--execute',action='store_true');action.add_argument('--restore',action='store_true')
    parser.add_argument('--approve-production-downtime',action='store_true')
    args=parser.parse_args(argv);window=Window(args.plan,args.state)
    if args.execute and not args.approve_production_downtime:parser.error('execution requires explicit production-downtime approval')
    if args.execute or args.restore:
        window.state.parent.mkdir(parents=True,exist_ok=True)
        with open(window.state.parent/(window.state.name+'.controller.lock'),'a+b') as handle:
            fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if args.execute:window.execute()
            else:window.restore()
            return window.record
    return window.preflight()


if __name__=='__main__':
    try:print(json.dumps(main(),indent=2))
    except (OSError,ValueError,RuntimeError,subprocess.SubprocessError) as error:raise SystemExit(str(error))
