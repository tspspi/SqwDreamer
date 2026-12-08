"""Opaque native jobs. No tensor, adapter or checkpoint implementation lives here."""
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path
from .util import atomic, canonical, digest, file_hash
from .engine import Halt


def resources(execution):
    available = None
    if sys.platform.startswith('linux'):
        values = dict(line.split(':',1) for line in Path('/proc/meminfo').read_text().splitlines())
        available = int(values['MemAvailable'].split()[0]) // 1024
    elif sys.platform.startswith('freebsd'):
        values = subprocess.check_output(['sysctl','-n','vm.stats.vm.v_free_count','vm.stats.vm.v_inactive_count','hw.pagesize'],text=True).split()
        available = (int(values[0])+int(values[1]))*int(values[2])//1048576
    gpu = []
    if shutil.which('nvidia-smi'):
        try:
            rows = subprocess.check_output(['nvidia-smi','--query-gpu=uuid,name,memory.free','--format=csv,noheader,nounits'],text=True,timeout=10).splitlines()
            gpu = [row.split(',') for row in rows]
        except (OSError,subprocess.SubprocessError):
            pass
    reserve = execution['reserve_mib']
    allowance = max(0,available-reserve) if available is not None else None
    if allowance is not None and execution['max_memory_mib'] is not None:
        allowance = min(allowance,execution['max_memory_mib'])
    return {'host_available_mib':available,'native_memory_mib':allowance,'reserve_mib':reserve,'gpu_inventory':gpu,
            'gpu_qualified':False,'placement':'requires_native_capability_plan','host_platform':platform.system()}


def expand(argv, values):
    result = []
    for arg in argv:
        for key,value in values.items():
            arg = arg.replace('{'+key+'}',str(value))
        if '{' in arg or '}' in arg:
            raise ValueError('unresolved native command placeholder')
        result.append(arg)
    binary = Path(result[0]).resolve()
    if not binary.is_file() or 'streamyqwen-' not in binary.name:
        raise ValueError('native job must invoke an explicit existing StreamyQwen executable')
    result[0] = str(binary)
    return result


def run_job(store,rid,stage,argv,timeout):
    key = digest([rid,stage,argv])
    root = store.root/rid/'jobs'/key
    root.mkdir(parents=True,exist_ok=True)
    spec = root/'job.json'
    receipt = root/'receipt.json'
    row = store.db.execute('SELECT * FROM jobs WHERE key=?',(key,)).fetchone()
    if receipt.exists():
        result = json.loads(receipt.read_text())
        if result['key'] != key:
            raise Halt('native job receipt identity mismatch')
        with store.db:
            store.db.execute("UPDATE jobs SET status=?,payload=? WHERE key=?",('done' if result['returncode']==0 else 'failed',canonical(result),key))
        return result
    if row:
        # A receipt is the authoritative completion evidence. Unknown ownership is never an auto-retry.
        raise Halt('native job may still be active or requires reconciliation: '+key)
    payload = {'key':key,'argv':argv,'timeout':timeout,'root':str(root), 'binary_sha256':file_hash(argv[0])}
    atomic(spec,payload)
    with store.db:
        store.db.execute("INSERT INTO jobs VALUES(?,?,?,'launching',?)",(key,rid,stage,canonical(payload)))
    process = subprocess.Popen([sys.executable,'-m','sqwdreamer.native',str(spec)],stdin=subprocess.DEVNULL,
                               stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,start_new_session=True)
    payload['worker_pid'] = process.pid
    with store.db:
        store.db.execute("UPDATE jobs SET status='running',payload=? WHERE key=?",(canonical(payload),key))
    while process.poll() is None:
        time.sleep(0.25)
    if not receipt.exists():
        raise Halt('native worker exited without a receipt; inspect logs, never relaunch blindly')
    return run_job(store,rid,stage,argv,timeout)


def worker(spec_path):
    import fcntl
    spec = json.loads(Path(spec_path).read_text())
    root = Path(spec['root'])
    with open(root/'owner.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (root/'receipt.json').exists():
            return
        started = time.time()
        try:
            if file_hash(spec['argv'][0]) != spec['binary_sha256']:
                raise ValueError('native executable changed before launch')
            with open(root/'stdout.log','w') as out, open(root/'stderr.log','w') as err:
                child = subprocess.Popen(spec['argv'],stdin=subprocess.DEVNULL,stdout=out,stderr=err)
                atomic(root/'owner.json',{'worker_pid':os.getpid(),'native_pid':child.pid,'key':spec['key'],'started':started})
                try:
                    code = child.wait(timeout=spec['timeout'])
                except subprocess.TimeoutExpired:
                    child.terminate()
                    try:
                        child.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        # Do not publish a terminal receipt while an unresponsive native process lives.
                        atomic(root/'needs-reconciliation.json',{'reason':'native process did not stop','pid':child.pid})
                        return
                    code = 124
            result = {'key':spec['key'],'returncode':code,'started':started,'finished':time.time(),
                      'binary_sha256':spec['binary_sha256'],'stdout_sha256':file_hash(root/'stdout.log'),
                      'stderr_sha256':file_hash(root/'stderr.log')}
        except Exception as error:
            result = {'key':spec['key'],'returncode':125,'error':str(error),'started':started,'finished':time.time()}
        atomic(root/'receipt.json',result)


def train(engine):
    cfg,store,rid = engine.cfg,engine.store,engine.rid
    recipe = cfg['training']['recipe']
    if cfg['backend']=='fake':
        result = {'simulated':True,'trained':False,'reason':'fake backend cannot establish native training'}
        store.payload(rid,'training.json',result)
        raise Halt('native training not performed with simulated collection')
    if not recipe.get('validate') or not recipe.get('train'):
        raise Halt('native recipe must provide actual validate and train argument arrays')
    model = cfg['models'][cfg['roles']['solver']['model']]
    package = Path(model.get('package','')).resolve()
    if not model.get('package') or not package.is_dir():
        raise Halt('native training requires a locally accessible immutable package')
    output = store.root/rid/'native-output'
    if output == package or package in output.parents or output in package.parents:
        raise Halt('model and training output paths overlap')
    frozen_path=store.root/rid/'native-plan.json'
    info = json.loads(frozen_path.read_text())['resources'] if frozen_path.exists() else resources(cfg['execution'])
    store.payload(rid,'resources.json',info)
    if not info['native_memory_mib']:
        raise Halt('no native memory allowance after reserve')
    if cfg['training']['mode']=='full':
        raise Halt('full fine-tuning requires separately qualified native GPU training support')
    values = {'model':package,'dataset':store.root/rid/'dataset.jsonl','run':output/'run','export':output/'adapters',
              'memory_mib':info['native_memory_mib'],'reserve_mib':info['reserve_mib']}
    if not frozen_path.exists():
        atomic(frozen_path,{'resources':info,'commands':{phase:expand(recipe[phase],values) for phase in ('validate','plan','train') if phase in recipe}})
    commands=json.loads(frozen_path.read_text())['commands']
    manifest=store.read(rid,'dataset-manifest.json')
    if file_hash(values['dataset'])!=manifest['sha256']:
        raise Halt('frozen native dataset changed')
    expected_binary='streamyqwen-train-'+cfg['training']['mode']
    for phase,argv in commands.items():
        if not Path(argv[0]).name.startswith(expected_binary):
            raise Halt('recipe executable does not match the requested native training mode')
        for flag in ('--run','--export','--output-dir','--export-only'):
            positions=[i for i,arg in enumerate(argv) if arg==flag]
            if len(positions)>1:
                raise Halt('duplicate native output argument')
            for position in positions:
                if phase!='train' or position+1>=len(argv):
                    raise Halt('unexpected output argument in native preflight')
                destination=Path(argv[position+1]).resolve()
                if output.resolve() not in destination.parents:
                    raise Halt('native output escapes the isolated run directory')
    # Native metadata fingerprints are checked before and after the operation; payloads are never edited.
    files = [Path(p) for p in model.get('metadata_files',[])]
    before = {str(p):file_hash(p) for p in files}
    for phase in ('validate','plan','train'):
        if phase not in recipe:
            continue
        argv = commands[phase]
        if recipe.get('native_binary_sha256') and file_hash(argv[0]) != recipe['native_binary_sha256']:
            raise Halt('native binary does not match pinned recipe')
        if phase=='train':
            store.state(rid,'training')
        receipt = run_job(store,rid,phase,argv,cfg['limits']['wall_seconds'])
        if receipt['returncode'] != 0:
            raise Halt(f'native {phase} did not complete successfully; inspect saved receipt/logs')
        if phase=='validate':
            logs = [store.root/rid/'jobs'/digest([rid,phase,argv])/'stdout.log']
            summaries = []
            for path in logs:
                for line in path.read_text().splitlines():
                    try:
                        value = json.loads(line)
                        if value.get('event')=='data_validated':
                            summaries.append(value)
                    except (ValueError,AttributeError):
                        continue
            if not summaries:
                raise Halt('native validation produced no recognized data_validated receipt')
            summary = summaries[-1]
            count = summary.get('supervised_tokens')
            if cfg['training']['mode']=='lora' and (type(count) is not int or count<1):
                raise Halt('native LoRA validation did not report positive supervised-token count')
            if count is not None and count > cfg['training']['max_supervised_tokens']:
                raise Halt('native supervised-token count exceeds batch ceiling')
            store.payload(rid,'native-dataset-summary.json',summary)
    after = {str(p):file_hash(p) for p in files}
    if before != after:
        raise Halt('source package metadata changed during native job')
    result = {'simulated':False,'native_job_completed':True,'cold_reload_verified':False,
              'source_metadata_before':before,'source_metadata_after':after,'source_bytes_verified':False,'output':str(output)}
    store.payload(rid,'training.json',result)
    store.state(rid,'trained')
    return result


if __name__ == '__main__':
    worker(sys.argv[1])
