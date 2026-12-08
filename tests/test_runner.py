import json
from pathlib import Path
import tempfile
import unittest
from sqwdreamer.runner import supervise
from sqwdreamer.util import atomic


class SamplingSupervisorTests(unittest.TestCase):
    def test_detached_sampling_protocol_exports_final_snapshot_and_never_trains(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);config=root/'profile.json'
            atomic(config,{'backend':'fake','storage':'runs','episodes':1,'branches':30,'selection':{'policy':'v3'},
                'models':{'fixture':{'model':'fixture','fingerprint':'authored-fixture'}},
                'training':{'min_examples':1,'recipe':{'validate':['not-invoked'],'train':['not-invoked']}}})
            result=supervise(config,root/'supervisor',interval=1,allocation_seconds=60)
            self.assertEqual(result['phase'],'collection_complete')
            self.assertEqual(result['coordinator_exit'],0)
            self.assertTrue(result['snapshots'])
            final=Path(result['snapshots'][-1]['snapshot'])
            manifest=json.loads((final/'snapshot.json').read_text())
            self.assertTrue(manifest['inspection_only'])
            self.assertFalse(any(final.rglob('training.json')))
            rows=[json.loads(line) for line in (final/manifest['runs'][0]/'archive/requests.jsonl').read_text().splitlines()]
            self.assertEqual(sum(row['role']=='solver' for row in rows),30)
            with self.assertRaisesRegex(RuntimeError,'already exists'):
                supervise(config,root/'supervisor',interval=1,allocation_seconds=60)
