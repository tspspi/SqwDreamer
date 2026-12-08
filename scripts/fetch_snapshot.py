#!/usr/bin/env python3
"""Fetch an immutable data-only review snapshot through existing SSH access."""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shlex
import shutil
import subprocess
import tarfile
import tempfile
import uuid


def command(config,args):
    argv=['env','PYTHONPATH='+config['checkout'],'PYTHONSAFEPATH=1',config.get('python','python3'),'-m','sqwdreamer']+args
    return ['ssh',config['host'],shlex.join(argv)]


def fetch(config_path,runs=None,study=None):
    config_path=Path(config_path).resolve()
    config=json.loads(config_path.read_text())
    required={'host','checkout','storage','remote_exports','local_exports'}
    if not isinstance(config,dict) or required-set(config) or set(config)-required-{'python'}:
        raise ValueError('fetch configuration requires host, checkout, storage, remote_exports, local_exports; optional python')
    if any(not isinstance(value,str) or not value or '\n' in value for value in config.values()) or config['host'].startswith('-'):
        raise ValueError('fetch configuration values must be nonempty strings')
    if bool(runs)==bool(study):raise ValueError('select runs or one study')
    name='snapshot-'+uuid.uuid4().hex
    remote=str(PurePosixPath(config['remote_exports'])/name)
    parent=(config_path.parent/config['local_exports']).resolve();parent.mkdir(parents=True,exist_ok=True)
    output=parent/name
    selection=['--study',study] if study else ['--runs']+runs
    result=subprocess.run(command(config,['snapshot','--storage',config['storage']]+selection+['--output',remote]),
                          check=True,text=True,capture_output=True)
    receipt=json.loads(result.stdout)
    if receipt.get('snapshot')!=remote or receipt.get('inspection_only') is not True:
        raise ValueError('remote response did not confirm the requested inspection snapshot')
    staging=Path(tempfile.mkdtemp(prefix='.fetch-',dir=parent))
    try:
        # Fixed argv quoted for the remote shell; no model package is transferred.
        with tempfile.TemporaryFile() as archive:
            subprocess.run(['ssh',config['host'],shlex.join(['tar','-C',remote,'-cf','-','.'])],stdout=archive,check=True)
            archive.seek(0)
            with tarfile.open(fileobj=archive,mode='r:') as source:
                for member in source:
                    path=PurePosixPath(member.name)
                    if path.is_absolute() or '..' in path.parts or not (member.isfile() or member.isdir()):
                        raise ValueError('snapshot transfer contains an unsafe archive member')
                    destination=staging/Path(*path.parts)
                    if member.isdir():destination.mkdir(parents=True,exist_ok=True)
                    else:
                        destination.parent.mkdir(parents=True,exist_ok=True)
                        with source.extractfile(member) as src,destination.open('xb') as dst:shutil.copyfileobj(src,dst)
        manifest=json.loads((staging/'snapshot.json').read_text())
        if manifest.get('inspection_only') is not True:raise ValueError('download is not an inspection snapshot')
        expected=set(manifest['files'])|{'snapshot.json'}
        actual={str(path.relative_to(staging)) for path in staging.rglob('*') if path.is_file()}
        if actual!=expected:raise ValueError('downloaded file set differs from snapshot manifest')
        for name,pin in manifest['files'].items():
            path=PurePosixPath(name)
            if path.is_absolute() or '..' in path.parts:raise ValueError('unsafe manifest path')
            digest=hashlib.sha256()
            with (staging/name).open('rb') as src:
                for chunk in iter(lambda:src.read(1048576),b''):digest.update(chunk)
            if digest.hexdigest()!=pin:raise ValueError('snapshot checksum mismatch: '+name)
        os.rename(staging,output)
        return {'snapshot':str(output),'remote_snapshot':remote,'runs':manifest['runs'],'verified_files':len(manifest['files'])}
    except BaseException:
        shutil.rmtree(staging)
        raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',required=True)
    source=parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--runs',nargs='+');source.add_argument('--study')
    args=parser.parse_args()
    try:print(json.dumps(fetch(args.config,args.runs,args.study),indent=2))
    except (OSError,ValueError,subprocess.SubprocessError) as error:parser.exit(1,str(error)+'\n')
