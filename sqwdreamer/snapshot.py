"""Portable inspection snapshots; never a model or runtime backup."""
import json
import os
import shutil
import sqlite3
import tempfile
import time
from pathlib import Path
from .util import atomic, canonical, file_hash
from .store import Store
from . import reporting


def redact(value):
    if isinstance(value,dict):
        return {key:('[redacted]' if key.lower() in ('bearer_token','authorization','api_key','password') else redact(item)) for key,item in value.items()}
    if isinstance(value,list):return [redact(item) for item in value]
    return value


def study_runs(store,study):
    row=store.db.execute('SELECT value FROM meta WHERE key=?',('study:'+study,)).fetchone()
    if not row:raise ValueError('unknown study: '+study)
    runs=list(dict.fromkeys(slot['run'] for slot in json.loads(row[0])['slots'].values()))
    if not runs:raise ValueError('study has no allocated runs yet')
    return runs


def capture(store,rids,output,max_artifact_bytes=536870912):
    if not store.readonly:raise ValueError('snapshots require a read-only store transaction')
    rids=list(dict.fromkeys(rids))
    if not rids:raise ValueError('snapshot requires at least one run')
    for rid in rids:store.run(rid)
    output=Path(output).resolve()
    if output.exists():raise ValueError('snapshot output already exists; choose a fresh destination')
    if output==store.root or store.root in output.parents or output in store.root.parents:
        raise ValueError('snapshot destination must be disjoint from source storage')
    if type(max_artifact_bytes) is not int or max_artifact_bytes<1:raise ValueError('artifact budget must be positive')
    output.parent.mkdir(parents=True,exist_ok=True)
    staging=Path(tempfile.mkdtemp(prefix='.snapshot-',dir=output.parent))
    manifest={'schema':1,'runs':rids,'started':time.time(),'inspection_only':True,'resumable_model_backup':False,
              'database_consistency':'one read transaction; pending requests remain pending',
              'artifact_consistency':'observed separately; logs are bounded prefixes, not an atomic filesystem snapshot',
              'excluded':['model weights','adapters and projections','owned worker credentials','external model and input trees'],
              'artifacts':{},'skipped':[]}
    try:
        target=sqlite3.connect(staging/'state.sqlite')
        try:
            marks=','.join('?' for _ in rids)
            for name in ('meta','runs','requests','attempts','attempt_contexts','episodes','events','jobs','annotations'):
                schema=store.db.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name=?",(name,)).fetchone()
                if not schema:continue
                target.execute(schema[0])
                if name=='meta':
                    keys=['schema','extension:attempt_contexts']+['allocation:'+rid for rid in rids]
                    rows=store.db.execute('SELECT * FROM meta WHERE key IN ('+','.join('?' for _ in keys)+')',keys)
                elif name=='attempts':
                    rows=store.db.execute('SELECT a.* FROM attempts a JOIN requests r ON a.request_key=r.key WHERE r.run_id IN ('+marks+')',rids)
                elif name=='attempt_contexts':
                    rows=store.db.execute('SELECT c.* FROM attempt_contexts c JOIN attempts a ON c.attempt_id=a.id JOIN requests r ON a.request_key=r.key WHERE r.run_id IN ('+marks+')',rids)
                else:
                    rows=store.db.execute('SELECT * FROM '+name+' WHERE '+('id' if name=='runs' else 'run_id')+' IN ('+marks+')',rids)
                for row in rows:
                    value=dict(row)
                    for key in ('config','payload','reply'):
                        if value.get(key):
                            value[key]=canonical(redact(json.loads(value[key])))
                    target.execute('INSERT INTO '+name+' VALUES('+','.join('?' for _ in value)+')',list(value.values()))
            manifest['studies']={}
            for row in store.db.execute("SELECT key,value FROM meta WHERE key LIKE 'study:%'"):
                value=json.loads(row['value'])
                selected={key:slot for key,slot in value.get('slots',{}).items() if slot['run'] in rids}
                if not selected:continue
                partial=len(selected)!=len(value['slots'])
                value.update(slots=selected,snapshot_partial_study=partial)
                target.execute('INSERT INTO meta VALUES(?,?)',(row['key'],canonical(redact(value))))
                manifest['studies'][row['key'][6:]]={'partial':partial,'allocated_slots':len(selected)}
            target.commit()
        finally:target.close()
        used=0
        for rid in rids:
            root=store.root/rid
            # Database records are authoritative. Copy only supporting text, never native outputs.
            paths=list(root.glob('*.json'))+list(root.glob('*.jsonl'))
            paths+=list((root/'jobs').glob('*/*.json'))+list((root/'jobs').glob('*/*.log'))
            paths+=list((root/'requests').glob('*.json'))
            for path in sorted(paths):
                relative=path.relative_to(store.root)
                if path.name=='config.json' or path.is_symlink() or any(parent.is_symlink() for parent in path.parents if parent!=store.root and store.root in parent.parents):continue
                remaining=max_artifact_bytes-used
                if remaining<=0:
                    manifest['skipped'].append({'path':str(relative),'reason':'artifact byte budget'});continue
                try:
                    before=path.stat()
                    limit=min(remaining,16777216)
                    with path.open('rb') as source:data=source.read(limit+1)
                    partial=len(data)>limit
                    data=data[:limit]
                    text=data.decode('utf-8')
                    if path.suffix=='.json':
                        if partial:raise ValueError('JSON exceeds copy limit')
                        text=canonical(redact(json.loads(text)))+'\n'
                    elif path.suffix=='.jsonl':
                        if partial:raise ValueError('JSONL exceeds copy limit')
                        text=''.join(canonical(redact(json.loads(line)))+'\n' for line in text.splitlines() if line.strip())
                    atomic(staging/relative,text,raw=True)
                    after=path.stat()
                    used+=len(text.encode())
                    manifest['artifacts'][str(relative)]={'source_bytes_observed':before.st_size,'copied_bytes':len(text.encode()),
                        'prefix_only':partial,'changed_during_copy':(before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns)}
                except (OSError,ValueError,UnicodeError) as error:
                    manifest['skipped'].append({'path':str(relative),'reason':str(error)})
        # Render against the copied database, not the advancing live store.
        copied=Store(staging,readonly=True)
        try:
            for rid in rids:
                atomic(staging/rid/'config.json',json.loads(copied.run(rid)['config']))
                for episode in copied.episodes(rid):atomic(staging/rid/'episodes'/f'{episode["number"]:06d}.json',episode)
                reporting.browse(copied,rid,staging/rid/'archive')
            reporting.report(copied,rids,staging/'review')
        finally:copied.close()
        manifest['finished']=time.time()
        manifest['files']={str(path.relative_to(staging)):file_hash(path) for path in staging.rglob('*') if path.is_file()}
        atomic(staging/'snapshot.json',manifest)
        os.rename(staging,output)
        directory=os.open(output.parent,os.O_RDONLY)
        try:os.fsync(directory)
        finally:os.close(directory)
        return {'snapshot':str(output),'runs':rids,'inspection_only':True,'skipped_artifacts':len(manifest['skipped'])}
    except BaseException:
        shutil.rmtree(staging)
        raise
