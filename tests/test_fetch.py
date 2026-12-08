import hashlib
import importlib.util
import io
import json
from pathlib import Path
import shlex
import subprocess
import tarfile
import tempfile
import unittest
from unittest.mock import patch

spec=importlib.util.spec_from_file_location('fetch_snapshot',Path(__file__).parents[1]/'scripts/fetch_snapshot.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


class FetchTests(unittest.TestCase):
    def test_download_checks_integrity_before_publication_and_quotes_remote_paths(self):
        for damaged in (False,True):
            with self.subTest(damaged=damaged),tempfile.TemporaryDirectory() as directory:
                root=Path(directory);config=root/'fetch.json'
                config.write_text(json.dumps({'host':'fixture-host','checkout':'/tool directory; literal','storage':'/private/store',
                    'remote_exports':'/private/exports','local_exports':'download'}))
                def run(argv,**kwargs):
                    remote=shlex.split(argv[-1])
                    if remote[0]=='env':
                        self.assertIn('PYTHONPATH=/tool directory; literal',remote)
                        self.assertIn('--study',remote)
                        output=remote[remote.index('--output')+1]
                        return subprocess.CompletedProcess(argv,0,json.dumps({'snapshot':output,'inspection_only':True}), '')
                    self.assertEqual(remote[:3],['tar','-C',remote[2]])
                    data=b'captured answer'
                    manifest={'inspection_only':True,'runs':['fixture-run'],'files':{'answer.txt':hashlib.sha256(data).hexdigest()}}
                    with tarfile.open(fileobj=kwargs['stdout'],mode='w:') as archive:
                        for name,content in [('snapshot.json',json.dumps(manifest).encode()),('answer.txt',b'tampered' if damaged else data)]:
                            entry=tarfile.TarInfo(name);entry.size=len(content);archive.addfile(entry,io.BytesIO(content))
                    return subprocess.CompletedProcess(argv,0)
                with patch.object(module.subprocess,'run',side_effect=run):
                    if damaged:
                        with self.assertRaisesRegex(ValueError,'checksum mismatch'):module.fetch(config,study='fixture-study')
                        self.assertEqual(list((root/'download').iterdir()),[])
                    else:
                        result=module.fetch(config,study='fixture-study')
                        self.assertEqual((Path(result['snapshot'])/'answer.txt').read_bytes(),b'captured answer')
                        self.assertEqual(result['verified_files'],1)
