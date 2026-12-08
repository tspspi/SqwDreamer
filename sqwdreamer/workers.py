"""Manage only explicitly owned native resident workers; never shared services."""
import argparse
import json
import os
import signal
import socket
import subprocess
import time
from pathlib import Path
from .util import atomic, file_hash
from .backend import HTTPBackend


def process_identity(pid):
    result=subprocess.run(['ps','-p',str(pid),'-o','lstart=','-o','args='],capture_output=True,text=True)
    return result.stdout.strip() if result.returncode==0 else None


def verify_owner(owner):
    identity=process_identity(owner['pid'])
    if identity is None:return False
    if identity!=owner['process_identity']:
        raise RuntimeError('worker PID identity changed; refusing to signal or adopt it')
    if file_hash(owner['binary'])!=owner['binary_sha256']:
        raise RuntimeError('worker executable changed; inspect ownership manually')
    if file_hash(owner['config'])!=owner['config_sha256']:
        raise RuntimeError('worker configuration changed; inspect ownership manually')
    for path,expected in owner.get('adapter_files',{}).items():
        if file_hash(path)!=expected:
            raise RuntimeError('owned worker adapter identity changed')
    return True


def start(binary,config,state,timeout=60,lora_options=None,ara_projection=None):
    import fcntl
    if lora_options and ara_projection:raise ValueError('select one native adaptation mode per owned worker')
    state=Path(state).resolve();state.mkdir(parents=True,exist_ok=True)
    with open(state/'control.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        owner_file=state/'owner.json'
        if owner_file.exists():
            owner=json.loads(owner_file.read_text())
            if str(Path(binary).resolve())!=owner['binary'] or str(Path(config).resolve())!=owner['config']:
                raise RuntimeError('owned worker does not match the requested binary/configuration')
            expected_options=str(Path(lora_options).resolve()) if lora_options else None
            if owner.get('lora_options')!=expected_options:
                raise RuntimeError('owned worker adapter selection differs')
            expected_projection=str(Path(ara_projection).resolve()) if ara_projection else None
            if owner.get('ara_projection')!=expected_projection:
                raise RuntimeError('owned worker ARA selection differs')
            if verify_owner(owner):return dict(owner,reused=True)
            raise RuntimeError('previous owned worker exited; retain its evidence and use a new state directory')
        if (state/'launch-intent.json').exists():
            raise RuntimeError('worker launch intent has no owner receipt; reconcile before launching another process')
        binary=Path(binary).resolve();config=Path(config).resolve()
        if not binary.is_file() or not binary.name.startswith('streamyqwen-serve'):
            raise ValueError('worker must invoke an explicit native server executable')
        native=json.loads(config.read_text())
        argv=[str(binary),'--config',str(config)]
        adapter_files={}
        if lora_options:
            from .native import adapter_manifest
            lora_options=Path(lora_options).resolve()
            adapter_files=adapter_manifest(lora_options,lora_options.parent)
            argv+=['--lora-options',str(lora_options)]
        if ara_projection:
            ara_projection=Path(ara_projection).resolve()
            pin=file_hash(ara_projection)
            adapter_files={str(ara_projection):pin}
            argv+=['--ara',str(ara_projection),'--ara-sha256',pin]
        check=subprocess.run(argv+['--check-config'],capture_output=True,text=True,timeout=30)
        atomic(state/'check-config.json',{'returncode':check.returncode,'stdout':check.stdout,'stderr':check.stderr})
        if check.returncode:raise ValueError('native server configuration refused; inspect check-config receipt')
        host=native.get('host','127.0.0.1')
        if host in ('0.0.0.0','::'):host='127.0.0.1'
        if not isinstance(native.get('model_id'),str) or not native['model_id']:
            raise ValueError('owned worker requires an explicit model_id for identity checks')
        try:
            connection=socket.create_connection((host,native.get('port',8080)),timeout=1)
        except OSError:
            pass
        else:
            connection.close()
            raise RuntimeError('requested worker endpoint is already occupied; refusing to adopt another server')
        model={'url':f'http://{host}:{native.get("port",8080)}','model':native.get('model_id'),
               'fingerprint':'operator-owned-worker'}
        # Authentication is read only from this owned worker's native config.
        client=HTTPBackend(model,timeout=2)
        secret=native.get('bearer_token')
        if secret:
            secret_path=state/'owned-worker.token'
            atomic(secret_path,secret,raw=True)
            secret_path.chmod(0o600)
            model['bearer_token_file']=str(secret_path)
        atomic(state/'launch-intent.json',{'argv':argv,'binary_sha256':file_hash(binary),'config_sha256':file_hash(config),'time':time.time()})
        with open(state/'stdout.log','ab') as out,open(state/'stderr.log','ab') as err:
            child=subprocess.Popen(argv,stdin=subprocess.DEVNULL,stdout=out,stderr=err,start_new_session=True)
        identity=None
        for _ in range(20):
            identity=process_identity(child.pid)
            if identity:break
            if child.poll() is not None:break
            time.sleep(.05)
        if not identity:raise RuntimeError('native worker exited before ownership could be recorded')
        owner={'pid':child.pid,'process_identity':identity,'binary':str(binary),'config':str(config),
               'binary_sha256':file_hash(binary),'config_sha256':file_hash(config),'started':time.time(),
               'state':str(state),'owned':True,'ready':False,'adapter_files':adapter_files,
               'lora_options':str(lora_options) if lora_options else None,
               'ara_projection':str(ara_projection) if ara_projection else None}
        atomic(owner_file,owner)
        deadline=time.monotonic()+timeout
        while time.monotonic()<deadline:
            if child.poll() is not None:
                raise RuntimeError('native worker exited during startup; retained logs and ownership receipt')
            try:
                probe=client.probe()
                owner['ready']=True
                atomic(state/'discovery.json',probe)
                atomic(owner_file,owner)
                return owner
            except (OSError,ValueError,RuntimeError):
                time.sleep(.2)
        raise RuntimeError('native readiness timeout; worker may still be alive, inspect saved owner before retrying')


def stop(state,timeout=30):
    import fcntl
    state=Path(state).resolve()
    with open(state/'control.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        owner=json.loads((state/'owner.json').read_text())
        if owner.get('owned') is not True:raise RuntimeError('worker is not owned')
        if not verify_owner(owner):return {'stopped':True,'already_absent':True}
        os.kill(owner['pid'],signal.SIGTERM)
        deadline=time.monotonic()+timeout
        changed=False
        while time.monotonic()<deadline:
            current=process_identity(owner['pid'])
            if current is None or '<defunct>' in current:
                atomic(state/'stopped.json',{'pid':owner['pid'],'stopped':True,'time':time.time()})
                return {'stopped':True,'pid':owner['pid']}
            if current!=owner['process_identity']:
                # Exiting processes can briefly lose their argv before disappearing.
                # Observe only: a changed/reused PID is never signalled again.
                changed=True
            time.sleep(.2)
        if changed:raise RuntimeError('PID changed while stopping; no further signal sent')
        raise RuntimeError('owned worker did not exit; no kill escalation performed')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    begin=sub.add_parser('start');begin.add_argument('--binary',required=True);begin.add_argument('--config',required=True)
    begin.add_argument('--state',required=True);begin.add_argument('--timeout',type=int,default=60)
    begin.add_argument('--lora-options')
    end=sub.add_parser('stop');end.add_argument('--state',required=True)
    args=parser.parse_args()
    value=start(args.binary,args.config,args.state,args.timeout,args.lora_options) if args.command=='start' else stop(args.state)
    print(json.dumps(value))


if __name__=='__main__':main()
