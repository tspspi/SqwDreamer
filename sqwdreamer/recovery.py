"""Keep the coordinator implementation needed to resume a frozen run."""
import json
import os
import subprocess
import sys
from pathlib import Path
from .util import atomic, digest, file_hash


def freeze(root,cfg):
    expected=cfg.get('_implementation')
    if not expected:return
    source=Path(__file__).parent
    contents={p.name:p.read_bytes() for p in source.glob('*.py')}
    import hashlib
    hashes={name:hashlib.sha256(value).hexdigest() for name,value in contents.items()}
    if digest(hashes)!=expected:
        raise ValueError('implementation changed before run creation; reload configuration')
    target=Path(root)/'implementation'
    manifest=target/'implementation-manifest.json'
    if manifest.exists():
        verify(root,expected)
        return
    for name,value in contents.items():atomic(target/'sqwdreamer'/name,value.decode('utf-8'),raw=True)
    atomic(manifest,{'implementation':expected,'files':hashes})
    verify(root,expected)


def verify(root,expected):
    target=Path(root)/'implementation'
    manifest=json.loads((target/'implementation-manifest.json').read_text())
    hashes={p.name:file_hash(p) for p in (target/'sqwdreamer').glob('*.py')}
    if manifest.get('implementation')!=expected or manifest.get('files')!=hashes or digest(hashes)!=expected:
        raise ValueError('saved coordinator implementation failed integrity verification')
    return target.resolve()


def resume_saved(root,rid,expected,arguments):
    """Use an intact saved package; its own workers inherit the same package root."""
    target=verify(Path(root)/rid,expected)
    cfg=json.loads((Path(root)/rid/'config.json').read_text())
    if digest(cfg)[:20]!=rid or cfg.get('_implementation')!=expected:
        raise ValueError('saved coordinator configuration failed identity verification')
    working=Path(cfg.get('_working_directory',str(Path.cwd())))
    if not working.is_dir():raise ValueError('saved coordinator working directory is unavailable; explicit relocation is required')
    arguments=list(arguments)
    for flag in ('--storage','--labels','--config'):
        present=False
        for i,value in enumerate(arguments):
            if value==flag:
                arguments[i+1]=str(Path(arguments[i+1]).resolve());present=True
            elif value.startswith(flag+'='):
                arguments[i]=flag+'='+str(Path(value.split('=',1)[1]).resolve());present=True
        if flag=='--storage' and not present and arguments[0]!='study-run':
            arguments.extend(['--storage',str(Path(root).resolve())])
    print('Resuming with the verified saved coordinator implementation.',file=sys.stderr)
    environment=dict(os.environ)
    environment['PYTHONPATH']=str(target)+(os.pathsep+environment['PYTHONPATH'] if environment.get('PYTHONPATH') else '')
    environment['PYTHONSAFEPATH']='1'
    return subprocess.run([sys.executable,'-m','sqwdreamer',*arguments],cwd=working,env=environment).returncode
