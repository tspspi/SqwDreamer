import contextlib
import io
import fcntl
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch,Mock
from sqwdreamer.maintenance import Window,main
from sqwdreamer.util import atomic,file_hash,digest


class WindowTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);self.production=self.root/'production';self.work=self.root/'isolated'
        self.production.mkdir();self.work.mkdir()
        pins={}
        for name in ('guardian.py','supervisor_pages.py','run-service.sh','server.json','source/bin/streamyqwen-serve'):
            path=self.production/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(b'authored deployment fixture')
            pins[str(path)]=file_hash(path)
        self.plan=self.root/'plan.json'
        control=self.work/'control.json';atomic(control,{'model':'immutable-package','model_id':'fixture-control','port':18000})
        pins[str(control)]=file_hash(control)
        atomic(self.plan,{'production':str(self.production),'pins':pins,'work_root':str(self.work),
            'native_roots':[str(self.work)],'lease_files':[str(self.root/'device.lock')],
            'workers':[{'binary':str(self.production/'source/bin/streamyqwen-serve'),'config':str(control),'state':str(self.work/'owned')}],
            'commands':[['never-launched','{remaining_seconds}']],'maximum_seconds':90,'cleanup_seconds':10})
        self.window=Window(self.plan,self.work/'state')
        self.owner={'guardian':111,'native':112,'launcher':110,'identities':{'111':'guardian identity','112':'native identity','110':'launcher identity'}}

    @contextlib.contextmanager
    def host(self):
        with contextlib.ExitStack() as stack:
            stack.enter_context(patch.object(self.window,'preflight',return_value={'production_owner':self.owner}))
            stack.enter_context(patch.object(self.window,'environment',return_value={'PATH':'preserved launcher environment'}))
            stack.enter_context(patch.object(self.window,'wait_original_exit'))
            stack.enter_context(patch.object(self.window,'health',return_value=True))
            stack.enter_context(patch.object(self.window,'identities',return_value=self.owner))
            stack.enter_context(patch('sqwdreamer.maintenance.alive',return_value='guardian identity'))
            stack.enter_context(patch('sqwdreamer.maintenance.processes',return_value=[]))
            stack.enter_context(patch.object(self.window,'native_processes',return_value=[]))
            signals=stack.enter_context(patch('sqwdreamer.maintenance.os.kill'))
            launch=stack.enter_context(patch('sqwdreamer.maintenance.subprocess.Popen',return_value=Mock(pid=999)))
            yield signals,launch

    def test_default_preflight_does_not_create_state_or_signal(self):
        with (patch('sqwdreamer.maintenance.sys.platform','linux'),patch.object(self.window,'identities',return_value=self.owner),
              patch.object(self.window,'health',return_value=True),patch.object(self.window,'native_processes',return_value=[]),
              patch('sqwdreamer.maintenance.os.kill') as signal,patch('sqwdreamer.maintenance.subprocess.Popen') as launch):
            result=self.window.preflight()
        self.assertTrue(result['preflight']);self.assertFalse(self.window.state.exists())
        signal.assert_not_called();launch.assert_not_called()
        self.assertFalse((self.production/'STOP').exists())

    def test_execution_flag_does_not_imply_downtime_authorization(self):
        with self.assertRaises(SystemExit),patch.object(Window,'execute') as execute,contextlib.redirect_stderr(io.StringIO()):
            main(['--plan',str(self.plan),'--state',str(self.window.state),'--execute'])
        execute.assert_not_called();self.assertFalse(self.window.state.exists())

    def test_worker_failure_restores_pinned_deployment_and_environment(self):
        before={str(p):file_hash(p) for p in self.production.rglob('*') if p.is_file()}
        with self.host() as (signals,launch),patch('sqwdreamer.maintenance.workers.start',side_effect=RuntimeError('worker refused')):
            with self.assertRaisesRegex(RuntimeError,'worker refused'):self.window.execute()
        signals.assert_called_once();launch.assert_called_once()
        self.assertEqual(launch.call_args.kwargs['env'],{'PATH':'preserved launcher environment'})
        self.assertEqual(self.window.record['phase'],'restored')
        self.assertFalse((self.production/'STOP').exists())
        self.assertEqual(before,{str(p):file_hash(p) for p in self.production.rglob('*') if p.is_file()})

    def test_foreign_stop_marker_is_never_removed(self):
        (self.production/'STOP').write_text('another operator')
        with self.host() as (signals,launch):
            with self.assertRaises(FileExistsError):self.window.execute()
        signals.assert_not_called();launch.assert_not_called()
        self.assertEqual((self.production/'STOP').read_text(),'another operator')

    def test_changed_guardian_identity_is_not_signalled(self):
        with self.host() as (signals,_),patch('sqwdreamer.maintenance.alive',return_value='foreign identity'):
            with self.assertRaisesRegex(RuntimeError,'identity changed'):self.window.execute()
        signals.assert_not_called()

    def test_busy_device_lease_restores_service_before_any_worker_launch(self):
        with open(self.root/'device.lock','a+b') as handle:
            fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
            with self.host(),patch('sqwdreamer.maintenance.workers.start') as start:
                with self.assertRaises(BlockingIOError):self.window.execute()
            start.assert_not_called()
        self.assertEqual(self.window.record['phase'],'restored')

    def interrupted_record(self):
        self.window.state.mkdir()
        self.window.record={'plan_hash':digest(self.window.plan),'production_owner':self.owner,'prior_owner_files':[],
            'stop_token':'our marker','stop_intent':True,'phase':'exclusive'}
        atomic(self.window.state/'production-environment.json',{'PATH':'original'})
        (self.production/'STOP').write_text('our marker')

    def test_live_native_job_prevents_restoration(self):
        self.interrupted_record()
        with self.host() as (_,launch),patch.object(self.window,'native_processes',return_value=[333]):
            with self.assertRaisesRegex(RuntimeError,'live native'):self.window.restore()
        launch.assert_not_called();self.assertEqual((self.production/'STOP').read_text(),'our marker')
        self.assertEqual(self.window.record['phase'],'needs_reconciliation')

    def test_restore_can_recover_after_stop_removal_and_failed_launcher_spawn(self):
        self.interrupted_record()
        with self.host(),patch('sqwdreamer.maintenance.subprocess.Popen',side_effect=OSError('spawn failed')):
            with self.assertRaisesRegex(OSError,'spawn failed'):self.window.restore()
        self.assertFalse((self.production/'STOP').exists())
        saved=json.loads((self.window.state/'window.json').read_text())
        self.assertTrue(saved['restore_intent'])
        self.window.record=None
        with self.host() as (_,launch):self.window.restore()
        launch.assert_called_once();self.assertEqual(self.window.record['phase'],'restored')

    def test_changed_production_file_prevents_suspension(self):
        (self.production/'guardian.py').write_text('changed')
        with patch('sqwdreamer.maintenance.os.kill') as signal,patch('sqwdreamer.maintenance.sys.platform','linux'):
            with self.assertRaisesRegex(RuntimeError,'pinned production'):self.window.preflight()
        signal.assert_not_called()
