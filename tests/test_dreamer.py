import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from sqwdreamer.config import load, verify_inputs
from sqwdreamer.util import atomic, canonical, digest, seed, strict_json, file_hash
from sqwdreamer.store import Store
from sqwdreamer.engine import Engine, Halt
from sqwdreamer.backend import FakeBackend, HTTPBackend
from sqwdreamer.selection import normalize, decide
from sqwdreamer.evaluation import paired, selector_diagnostics
from sqwdreamer import reporting


class Workspace(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.path=self.root/'profile.json'
        self.base={'backend':'fake','storage':'runs','episodes':4,'models':{'fixture':{'model':'fixture','fingerprint':'fixture-v1'}},'training':{'min_examples':1}}

    def config(self,changes=None):
        value=dict(self.base)
        value.update(changes or {})
        self.path.write_text(json.dumps(value))
        return load(self.path)

    def engine(self,changes=None):
        cfg=self.config(changes)
        store=Store(cfg['storage'])
        self.addCleanup(store.close)
        return Engine(store,store.create(cfg))


class ConfigTests(Workspace):
    def test_retry_waits_and_rediscovers_the_same_binding_after_transport_failure(self):
        from sqwdreamer.backend import NativeFailure
        engine=self.engine({'backend':'http','limits':{'max_attempts':2,'retry_delay_seconds':10},
            'models':{'fixture':{'model':'fixture','fingerprint':'fixture-v1','url':'http://localhost:12345'}}})
        calls=0
        def generate(client,*args):
            nonlocal calls
            calls+=1
            if calls==1:raise NativeFailure('temporary transport failure',{'fixture':True})
            return FakeBackend.generate(client,*args)
        with patch.object(HTTPBackend,'probe',return_value={'fixture':True}) as probe,patch.object(HTTPBackend,'generate',generate),patch('sqwdreamer.engine.time.sleep') as wait:
            reply=engine.request(0,'solver',canonical({'question':'What is 2 + 3?'}))
        self.assertEqual(reply['finish_reason'],'stop');self.assertEqual(probe.call_count,2)
        wait.assert_called_once_with(10)

    def test_large_ensemble_requires_explicit_policy_and_has_distinct_study_identity(self):
        from sqwdreamer.study_runner import identifier
        first=self.config({'branches':30,'selection':{'policy':'v3'}})
        self.assertEqual(first['selection']['vote_fraction'],0.75)
        second=self.config({'branches':40,'selection':{'policy':'v3'}})
        self.assertNotEqual(identifier(first),identifier(second))
        self.assertEqual(self.config({'purpose':'observation','branches':100})['branches'],100)
        with self.assertRaisesRegex(ValueError,'four branches'):self.config({'branches':30})
        with self.assertRaisesRegex(ValueError,'vote_fraction'):self.config({'branches':30,'selection':{'policy':'v3','vote_fraction':0.5}})

    def test_unsupported_store_is_rejected_before_schema_or_journal_mutation(self):
        import sqlite3
        root=self.root/'foreign';root.mkdir();path=root/'state.sqlite'
        connection=sqlite3.connect(path)
        connection.execute('CREATE TABLE meta(key TEXT PRIMARY KEY,value TEXT NOT NULL)')
        connection.execute("INSERT INTO meta VALUES('schema','unsupported-fixture')")
        connection.commit();connection.close()
        before=path.read_bytes()
        with self.assertRaisesRegex(ValueError,'unsupported database schema'):Store(root)
        self.assertEqual(path.read_bytes(),before)
        self.assertEqual(list(root.iterdir()),[path])

    def test_requested_study_pause_succeeds_but_next_real_interruption_does_not(self):
        from sqwdreamer.__main__ import main
        self.config({'episodes':1,'training':{'min_examples':1,'recipe':{'validate':['streamyqwen-train-lora'],'train':['streamyqwen-train-lora']}}})
        output=io.StringIO()
        with contextlib.redirect_stdout(output):code=main(['study-run','--config',str(self.path),'--until','select'])
        self.assertEqual(code,0)
        state=json.loads(output.getvalue());self.assertEqual(state['requested_stop'],'select')
        store=Store(self.root/'runs');self.addCleanup(store.close)
        count=store.db.execute('SELECT count(*) FROM requests').fetchone()[0]
        output=io.StringIO()
        with contextlib.redirect_stdout(output):code=main(['study-run','--config',str(self.path),'--until','train'])
        self.assertEqual(code,2)  # Simulated data cannot establish a native update.
        self.assertNotIn('requested_stop',json.loads(output.getvalue()))
        self.assertEqual(store.db.execute('SELECT count(*) FROM requests').fetchone()[0],count)

    def test_quarantine_blocks_numeric_templates_and_declared_ancestry_without_disclosing_text(self):
        from sqwdreamer.quarantine import Boundary
        protected='An ideal ohmic resistor of 8 ohms has a constant voltage of 24 volts across it. What is the steady current through it, in amperes?'
        candidate=protected.replace('8 ohms','9 ohms').replace('24 volts','27 volts')
        boundary=Boundary('template_similarity')
        boundary.add({'question':protected,'id':0,'family':'protected-family','answer':'DO_NOT_DISCLOSE'})
        result=boundary.check(candidate)
        self.assertFalse(result['allow']);self.assertEqual(result['reason'],'numeric_template')
        self.assertNotIn(protected,canonical(result));self.assertNotIn('DO_NOT_DISCLOSE',canonical(result))
        self.assertFalse(boundary.check('An otherwise unrelated question',{'ancestors':['0']})['allow'])
        self.assertTrue(boundary.check('An ideal capacitor stores charge. How much energy is stored?')['allow'])
        exact=Boundary();exact.add({'question':protected})
        self.assertTrue(exact.check(candidate)['allow'])

    def test_supplied_origin_is_quarantined_before_any_model_call(self):
        from sqwdreamer.study_runner import identifier
        questions=self.root/'questions.jsonl';suite=self.root/'protected.jsonl'
        atomic(questions,canonical({'question':'What is 4 + 8?','domain':'fixture','answer_kind':'integer','abstain':False,'id':'child','ancestors':['protected-parent']})+'\n',raw=True)
        atomic(suite,canonical({'question':'PROTECTED TEXT MUST NOT ENTER REQUESTS','answer':'DO_NOT_DISCLOSE','answer_kind':'integer','id':'protected-parent'})+'\n',raw=True)
        engine=self.engine({'episodes':1,'seeding':{'strategy':'supplied','questions_file':str(questions)},'evaluation':{'suite':str(suite),'overlap_policy':'template_similarity'}})
        legacy=json.loads(canonical(engine.cfg));legacy['evaluation']['overlap_policy']='exact'
        self.assertNotEqual(identifier(engine.cfg),identifier(legacy))
        with patch.object(FakeBackend,'generate') as calls:engine.collect()
        calls.assert_not_called()
        episode=engine.store.episode(engine.rid,0)
        self.assertEqual(episode['seed']['origin']['ancestors'],['protected-parent'])
        self.assertFalse(episode['eligibility']['allow'])
        self.assertNotIn('PROTECTED TEXT',canonical(episode))
        self.assertEqual(engine.store.db.execute('SELECT count(*) FROM requests').fetchone()[0],0)

    def test_snapshot_while_writer_active_preserves_transaction_and_excludes_assets(self):
        from sqwdreamer.snapshot import capture
        engine=self.engine({'episodes':1});engine.collect()
        other=engine.store.create(self.config({'experiment':'unrelated'}))
        state={'id':'fixture-study','slots':{'0':{'run':engine.rid},'1':{'run':other}}}
        with engine.store.db:engine.store.db.execute('INSERT INTO meta VALUES(?,?)',('study:fixture-study',canonical(state)))
        from sqwdreamer.snapshot import study_runs
        self.assertEqual(study_runs(engine.store,'fixture-study'),[engine.rid,other])
        root=engine.store.root/engine.rid
        (root/'native-output').mkdir();(root/'native-output/weights.sqw').write_bytes(b'NEVER COPY MODEL DATA')
        (root/'native-output/disguised.json').write_text('{"weight":"NEVER COPY MODEL DATA"}')
        (root/'owned-worker.token').write_text('NEVER COPY CREDENTIAL')
        atomic(root/'receipt.json',{'bearer_token':'NEVER COPY CREDENTIAL','completed':False})
        with engine.store.db:
            engine.store.db.execute('INSERT INTO requests VALUES(?,?,?,?,?,?,?,?,?,?)',('pending',engine.rid,1,'solver',0,'unfinished','running',10,'collection',None))
            engine.store.db.execute("UPDATE runs SET reserved=10 WHERE id=?",(engine.rid,))
        output=self.root/'download'
        with engine.store.lock():
            reader=Store(engine.store.root,readonly=True)
            try:
                engine.store.state(engine.rid,'later','interrupted','after read snapshot')
                result=capture(reader,[engine.rid],output)
            finally:reader.close()
        copied=Store(output,readonly=True)
        try:
            self.assertNotEqual(copied.run(engine.rid)['stage'],'later')
            self.assertEqual(copied.run(engine.rid)['reserved'],10)
            self.assertEqual(copied.db.execute("SELECT status FROM requests WHERE key='pending'").fetchone()[0],'running')
            with self.assertRaises(ValueError):copied.run(other)
            state=json.loads(copied.db.execute("SELECT value FROM meta WHERE key='study:fixture-study'").fetchone()[0])
            self.assertTrue(state['snapshot_partial_study'])
            self.assertEqual(list(state['slots']),['0'])
        finally:copied.close()
        self.assertTrue(result['inspection_only'])
        self.assertEqual(engine.store.run(engine.rid)['stage'],'later')
        self.assertTrue((output/engine.rid/'archive/index.html').is_file())
        manifest=json.loads((output/'snapshot.json').read_text())
        self.assertFalse(manifest['resumable_model_backup'])
        for path,expected in manifest['files'].items():self.assertEqual(file_hash(output/path),expected)
        for path in output.rglob('*'):
            if path.is_file():
                self.assertNotIn(b'NEVER COPY',path.read_bytes())
        with self.assertRaisesRegex(ValueError,'already exists'):
            reader=Store(engine.store.root,readonly=True)
            try:capture(reader,[engine.rid],output)
            finally:reader.close()

    def test_supplied_round_schedule_preserves_fresh_questions_and_legacy_identity(self):
        from sqwdreamer.study_runner import identifier
        questions=self.root/'questions.jsonl'
        questions.write_text(''.join(canonical({'question':f'Question {i}','domain':'fixture','answer_kind':'integer','abstain':False})+'\n' for i in range(6)))
        engine=self.engine({'episodes':2,'generation':1,'seeding':{'strategy':'supplied','questions_file':str(questions),'supplied_offset':1,'supplied_round_stride':2}})
        evidence,question=engine.question(1)
        self.assertEqual(question['question'],'Question 4')
        self.assertEqual(evidence['source_index'],4)
        with self.assertRaises(Halt):engine.question(3)
        with self.assertRaisesRegex(ValueError,'whole batch'):
            self.config({'episodes':2,'seeding':{'strategy':'supplied','questions_file':str(questions),'supplied_round_stride':1}})
        current=self.config();legacy=json.loads(canonical(current))
        for key in ('supplied_offset','supplied_round_stride'):legacy['seeding'].pop(key)
        legacy['study'].pop('manage_initial_worker')
        self.assertEqual(identifier(current),identifier(legacy))

    def test_owned_initial_explorer_pins_binary_and_keeps_frozen_control_roles(self):
        from sqwdreamer.study_runner import explorer_spec,start_explorer,identifier
        binary=self.root/'native-serve';binary.write_bytes(b'authored native executable placeholder')
        template=self.root/'server.json';atomic(template,{'host':'127.0.0.1','port':18000,'lora':['must remove']})
        cfg=self.config({'models':{'fixture':{'model':'fixture','fingerprint':'fixture-v1','package':str(self.root/'immutable-package')}},
                         'study':{'manage_initial_worker':True},'training':{'recipe':{'candidate_server':{'binary':str(binary),'config':str(template)}}}})
        baseline=json.loads(canonical(cfg));baseline['study']['manage_initial_worker']=False
        self.assertNotEqual(identifier(cfg),identifier(baseline))
        control=cfg['roles']['critic']['model']
        spec=explorer_spec(cfg,{'fingerprint':'fixture-v1','options':None},self.root/'worker')
        self.assertIsNone(spec['options'])
        self.assertEqual(cfg['roles']['solver']['model'],'__strand_explorer__')
        self.assertEqual(cfg['roles']['critic']['model'],control)
        self.assertNotIn('lora',json.loads(Path(spec['config']).read_text()))
        binary.write_bytes(b'changed executable')
        with patch('sqwdreamer.workers.start') as launch:
            with self.assertRaisesRegex(Halt,'binary changed'):start_explorer(spec)
        launch.assert_not_called()
        with self.assertRaisesRegex(ValueError,'pinned input'):verify_inputs(baseline)

    def test_native_parent_adapter_bytes_are_pinned(self):
        output=self.root/'adapter';output.mkdir()
        asset=output/'projection.sqwlr';asset.write_bytes(b'authored fixture')
        options=output/'lora-options.json'
        atomic(options,{'path_base':'options','lora':[{'path':asset.name,'scale':1,'sha256':file_hash(asset)}]})
        cfg=self.config({'models':{'fixture':{'model':'fixture','fingerprint':'fixture-v1','lora_options':str(options)}}})
        self.assertIn(str(asset),cfg['_input_hashes'])
        asset.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError,'pinned input'):
            verify_inputs(cfg)

    def test_storage_cannot_write_into_or_contain_an_immutable_package(self):
        package=self.root/'immutable';package.mkdir()
        marker=package/'original';marker.write_text('unchanged')
        for storage in (package,package/'runs',self.root):
            with self.subTest(storage=storage),self.assertRaisesRegex(ValueError,'disjoint'):
                self.config({'storage':str(storage),'models':{'fixture':{'model':'fixture','fingerprint':'fixture-v1','package':str(package)}}})
        self.assertEqual(list(package.iterdir()),[marker])
    def test_native_mask_rejects_unshifted_or_unterminated_targets(self):
        from sqwdreamer.native import verify_label_audit
        audit={'operation':'labels','input_tokens':5,'input_ids':[10,11,12,13,14],
               'causal_labels':[None,None,13,14,None],'supervised_tokens':2,
               'first_supervised_position':2,'last_supervised_position':3,
               'eos_targets':1,'last_target_is_eos':True}
        verify_label_audit(audit)
        for changed in ({'causal_labels':[None,None,12,13,None]},
                        {'causal_labels':[None,None,13,14,15]},
                        {'eos_targets':0},{'last_target_is_eos':False},
                        {'supervised_tokens':3}):
            with self.subTest(changed=changed),self.assertRaises(Halt):
                verify_label_audit(dict(audit,**changed))

    def test_native_token_seed_roundtrip_and_forbidden_tokens(self):
        from sqwdreamer.token_seeds import sample
        raw={'sampled_ids':[1,2,3,4],'decoded_hex':b'fragment'.hex(),'vocab_size':100,'eligible_vocab_size':90,
             'helper':'sqwdreamer-tokenizer-v1','model_name':'fixture','pool_policy':'fixture','tokenizer_identity':'identity-v1'}
        encoded={'encoded_ids':[1,2,3,4],'ordinary_only':True,'tokenizer_identity':'identity-v1'}
        settings={'tokenizer_command':['helper','package']}
        with patch('sqwdreamer.token_seeds.invoke',side_effect=[raw,encoded]):
            value=sample(settings,1,4)
        self.assertTrue(value['eligible'])
        self.assertTrue(value['ids_preserved_in_isolated_text'])
        self.assertFalse(value['exact_prompt_token_insertion'])
        encoded['ordinary_only']=False
        with patch('sqwdreamer.token_seeds.invoke',side_effect=[raw,encoded]) as invoke:
            value=sample(settings,1,4)
        self.assertFalse(value['eligible'])
        self.assertEqual(invoke.call_count,2)

    def test_native_token_seed_encoding_and_identity_change(self):
        from sqwdreamer.token_seeds import sample
        raw={'sampled_ids':[1,2,3,4],'decoded_hex':'ff','vocab_size':100,'eligible_vocab_size':90,
             'helper':'sqwdreamer-tokenizer-v1','model_name':'fixture','pool_policy':'fixture','tokenizer_identity':'old'}
        encoded={'encoded_ids':[9],'ordinary_only':True,'tokenizer_identity':'old'}
        with patch('sqwdreamer.token_seeds.invoke',side_effect=[raw,encoded]):value=sample({'tokenizer_command':['helper','package']},1,4)
        self.assertTrue(value['utf8_replaced'])
        self.assertFalse(value['ids_preserved_in_isolated_text'])
        encoded['tokenizer_identity']='changed'
        with patch('sqwdreamer.token_seeds.invoke',side_effect=[raw,encoded]),self.assertRaises(ValueError):
            sample({'tokenizer_command':['helper','package']},1,4)

    def test_privacy_checker_distinguishes_wildcard_from_internal_address(self):
        from scripts.check_public import issues
        self.assertEqual(issues('worker.py','host="0.0.0.0"'),[])
        internal='.'.join(map(str,(10,1,2,3)))
        self.assertIn('internal network address',issues('profile.json',internal))
        self.assertIn('generated/private artifact',issues('runs/result.json','{}'))
        self.assertIn('generated/private artifact',issues('accidental-dataset.jsonl','{}'))
        self.assertEqual(issues('tests/fixtures/authored.jsonl','{}'),[])

    def test_raw_native_http_contract(self):
        model={'url':'http://localhost:12345','model':'fixture','fingerprint':'fixture-v1'}
        response={'model':'fixture','choices':[{'text':'Unfiltered continuation.','finish_reason':'length'}],
                  'usage':{'prompt_tokens':2,'completion_tokens':8},'prompt_format_resolved':'qwen-chat-single'}
        with patch('urllib.request.urlopen',return_value=io.BytesIO(json.dumps(response).encode())) as opened:
            reply=HTTPBackend(model).generate('solver','Continue.',{'instruction':'','input_mode':'raw','max_tokens':8,'temperature':1,'top_p':1},1)
        request=opened.call_args.args[0]
        body=json.loads(request.data)
        self.assertTrue(request.full_url.endswith('/v1/completions'))
        self.assertEqual(body['prompt'],'Continue.')
        self.assertNotIn('messages',body)
        self.assertEqual(reply['reasoning_status'],'raw_unsplit')
        self.assertEqual(reply['finish_reason'],'length')
        self.assertEqual(reply['prompt_format_resolved'],'qwen-chat-single')

    def test_native_failures_preserve_bounded_bytes_and_protocol_evidence(self):
        import base64
        import urllib.error
        from sqwdreamer.backend import NativeFailure
        model={'url':'http://localhost:12345','model':'fixture','fingerprint':'fixture-v1'}
        body=b'private native failure\xff'
        error=urllib.error.HTTPError(model['url'],504,'timeout',{},io.BytesIO(body))
        with patch('urllib.request.urlopen',side_effect=error):
            with self.assertRaises(NativeFailure) as caught:HTTPBackend(model).http('/v1/chat/completions',{})
        self.assertNotIn('private native failure',str(caught.exception))
        self.assertEqual(base64.b64decode(caught.exception.evidence['response_body_base64']),body)
        self.assertEqual(caught.exception.evidence['http_status'],504)
        with patch('urllib.request.urlopen',return_value=io.BytesIO(b'invalid\xffJSON')):
            with self.assertRaises(NativeFailure) as caught:HTTPBackend(model).http('/v1/models')
        self.assertEqual(base64.b64decode(caught.exception.evidence['response_body_base64']),b'invalid\xffJSON')
        invalid={'model':'other-model','choices':[]}
        with patch.object(HTTPBackend,'http',return_value=invalid):
            with self.assertRaises(NativeFailure) as caught:
                HTTPBackend(model).generate('solver','question',{'instruction':'solve','max_tokens':10,'temperature':1,'top_p':1},1)
        self.assertEqual(caught.exception.evidence['raw'],invalid)

    def test_failed_attempt_evidence_is_charged_archived_and_not_a_success_spool(self):
        from sqwdreamer.backend import NativeFailure
        engine=self.engine({'limits':{'max_attempts':1}})
        with patch.object(FakeBackend,'generate',side_effect=NativeFailure('native HTTP status 504',{'http_status':504,'raw':'saved failure evidence'})):
            with self.assertRaisesRegex(Halt,'attempts exhausted'):engine.request(0,'solver','quoted question')
        attempt=engine.store.db.execute('SELECT * FROM attempts WHERE status=\'failed\'').fetchone()
        evidence=json.loads(attempt['reply'])
        self.assertEqual(evidence['evidence']['http_status'],504)
        self.assertEqual(evidence['finish_reason'],'error')
        root=engine.store.root/engine.rid/'requests'
        self.assertTrue((root/(attempt['request_key']+'.1.failure.json')).is_file())
        self.assertFalse((root/(attempt['request_key']+'.1.json')).exists())
        self.assertEqual(engine.store.run(engine.rid)['used'],engine.cfg['roles']['solver']['max_tokens'])
        self.assertEqual(engine.store.run(engine.rid)['reserved'],0)

    def test_strands_clean_start_and_independent_seeds(self):
        from sqwdreamer.study import plan
        cfg=self.config({'study':{'strands':3,'iterations':4,'conditions':{'baseline':{},'warmer':{'sampling':{'temperature':1.0}}}}})
        value=plan(cfg,self.root/'plan')
        self.assertEqual(len(value['jobs']),24)
        first=[r for r in value['jobs'] if r['generation']==0]
        self.assertEqual(len(first),6)
        self.assertTrue(all(r['parent']=='immutable_original' and r['parent_job'] is None for r in first))
        self.assertEqual(len(set(r['master_seed'] for r in first)),3)
        for r in value['jobs']:
            if r['generation']:
                self.assertEqual(r['status'],'waiting_for_parent')
                self.assertIsNotNone(r['parent_job'])
        for p in (self.root/'plan').glob('*.json'):
            if p.name!='study-plan.json':load(p)

    def test_initial_thought_scope_and_solver_exclusion(self):
        engine=self.engine({'seeding':{'initial_thought':'Consider cooperation.'}})
        evidence,question=engine.question(0)
        self.assertEqual(evidence['initial_thought'],'Consider cooperation.')
        engine.collect()
        solver_prompts=[r[0] for r in engine.store.db.execute("SELECT prompt FROM requests WHERE role='solver'")]
        self.assertTrue(all('Consider cooperation.' not in prompt for prompt in solver_prompts))
        engine.cfg['generation']=1
        evidence,_=engine.question(0)
        self.assertNotIn('initial_thought',evidence)
        engine.cfg['seeding']['thought_scope']='every_round'
        evidence,_=engine.question(0)
        self.assertIn('initial_thought',evidence)

    def test_strict_keys_and_json(self):
        with self.assertRaises(ValueError):self.config({'episoeds':3})
        for text in ('{"x":1,"x":2}', '{"x":NaN}'):
            with self.assertRaises(ValueError):strict_json(text)

    def test_bad_values(self):
        for update in ({'episodes':True},{'branches':5},{'limits':{'generated_tokens':0}},
                       {'sampling':{'temperature':-1}},{'roles':{'unknown':{}}},
                       {'training':{'recipe':{'train':'shell string'}}}):
            with self.subTest(update=update),self.assertRaises(ValueError):self.config(update)

    def test_input_mutation_rejected(self):
        questions=self.root/'questions.jsonl'
        questions.write_text('{"question":"one"}\n')
        cfg=self.config({'evaluation':{'quarantine':str(questions)}})
        questions.write_text('{"question":"two"}\n')
        with self.assertRaises(ValueError):verify_inputs(cfg)

    def test_seed_independent_of_order(self):
        expected={i:seed(1,'solver',i) for i in range(20)}
        self.assertEqual(expected,{i:seed(1,'solver',i) for i in reversed(range(20))})


class ReassessmentTests(Workspace):
    def completed_fixture(self,mode='lora'):
        # Authored protocol fixture; no real native job or model is executed here.
        suite=self.root/'heldout.jsonl'
        suite.write_text(canonical({'question':'What is 2 + 3?','answer_kind':'integer','answer':'5'})+'\n')
        engine=self.engine({'backend':'http','episodes':1,
                            'models':{'fixture':{'model':'fixture','fingerprint':'fixture-v1','url':'http://localhost:12345'}},
                            'evaluation':{'suite':str(suite),'max_tokens':64,'bootstrap_draws':100},
                            'training':{'mode':mode,'target':'answer_only','recipe':{'candidate_server':{'binary':'native-serve','config':'source-template.json'}}}})
        root=engine.store.root/engine.rid
        output=root/'native-output/adapters';output.mkdir(parents=True)
        asset=output/'projection.sqwlr';asset.write_bytes(b'authored opaque protocol fixture')
        options=output/'lora-options.json'
        atomic(options,{'path_base':'options','lora':[{'path':asset.name,'scale':1,'sha256':file_hash(asset)}]})
        manifest={'parent_fingerprint':'fixture-v1','files':{str(p):file_hash(p) for p in (asset,options)}}
        event={'event':'paused','durable':True,'steps':1,'exported':1};code=75
        if mode=='ara':
            asset=root/'native-output/run/projection.sqw';asset.parent.mkdir();asset.write_bytes(b'authored ARA fixture')
            options=asset;code=0;event={'complete':True,'steps':1,'initial_loss':1,'final_loss':0.9}
            manifest.update(mode='ara',projection=str(asset),files={str(asset):file_hash(asset)})
            engine.store.payload(engine.rid,'native-ara-fit.json',event)
        engine.store.payload(engine.rid,'native-output-manifest.json',manifest)
        engine.store.payload(engine.rid,'training.json',{'native_job_completed':True,'simulated':False,'native_exit':code,'fixture':True})
        key=digest([engine.rid,'train','fixture'])
        job=root/'jobs'/key;job.mkdir(parents=True)
        atomic(job/'stdout.log',canonical(event)+'\n',raw=True)
        atomic(job/'stderr.log','',raw=True)
        atomic(job/'receipt.json',{'key':key,'returncode':code,'stdout_sha256':file_hash(job/'stdout.log'),'stderr_sha256':file_hash(job/'stderr.log')})
        with engine.store.db:
            engine.store.db.execute('INSERT INTO jobs VALUES(?,?,?,?,?)',(key,engine.rid,'train','failed',canonical({'fixture':True})))
            engine.store.db.execute('UPDATE runs SET eval_used=256 WHERE id=?',(engine.rid,))
        engine.store.state(engine.rid,'trained','interrupted','authored previous evaluation failure')
        template=self.root/'new-template.json'
        atomic(template,{'host':'127.0.0.1','port':18109,'max_rss_mib':4096,'min_available_mib':4096,'max_pageout_mib':1})
        return engine,template,options,asset

    def test_completed_ara_projection_can_be_reassessed_without_retraining(self):
        from sqwdreamer.reassessment import prepare,candidate_options
        source,template,projection,_=self.completed_fixture('ara')
        before=source.store.run(source.rid)
        rid=prepare(source.store,source.rid,template)
        engine=Engine(source.store,rid)
        self.assertEqual(candidate_options(engine),projection)
        self.assertEqual(source.store.read(rid,'source-update.json')['adaptation_mode'],'ara')
        self.assertEqual(source.store.run(source.rid),before)
        projection.write_bytes(b'changed')
        with self.assertRaises(Halt):candidate_options(engine)

    def test_new_evaluation_keeps_source_update_and_failed_budget_immutable(self):
        from sqwdreamer.reassessment import prepare,candidate_options
        from sqwdreamer.__main__ import execute
        source,template,options,_=self.completed_fixture()
        before=source.store.run(source.rid)
        oldfiles={str(p):file_hash(p) for p in (source.store.root/source.rid).rglob('*') if p.is_file()}
        rid=prepare(source.store,source.rid,template)
        self.assertNotEqual(rid,source.rid)
        self.assertEqual(prepare(source.store,source.rid,template),rid)
        engine=Engine(source.store,rid)
        self.assertEqual(candidate_options(engine),options)
        self.assertEqual(engine.cfg['purpose'],'evaluation')
        with self.assertRaises(Halt):engine.collect()
        with self.assertRaises(Halt):engine.export()
        receipt={'references':{name:{'url':'http://localhost:12345','model':name,'fingerprint':name+'-fixture'} for name in ('parent','candidate','original')},'owners':[]}
        with (patch('sqwdreamer.lifecycle.prepare_evaluation',return_value=receipt),patch('sqwdreamer.lifecycle.close_evaluation'),
              patch.object(HTTPBackend,'probe',return_value={'fixture':True}),patch.object(HTTPBackend,'generate',FakeBackend.generate),
              patch('sqwdreamer.native.train',side_effect=AssertionError('must never retrain'))):
            result=execute(source.store,rid,'evaluate')
            attempts=source.store.db.execute('SELECT count(*) FROM attempts WHERE request_key IN (SELECT key FROM requests WHERE run_id=?)',(rid,)).fetchone()[0]
            self.assertEqual(execute(source.store,rid,'evaluate'),result)
        self.assertEqual(result['status'],'closed')
        self.assertEqual(result['source_update'],source.rid)
        self.assertTrue(result['evaluation']['cold_reload_verified'])
        self.assertEqual(source.store.run(source.rid),before)
        self.assertEqual({str(p):file_hash(p) for p in (source.store.root/source.rid).rglob('*') if p.is_file()},oldfiles)
        self.assertEqual(attempts,3)
        self.assertEqual(source.store.db.execute('SELECT count(*) FROM jobs WHERE run_id=?',(rid,)).fetchone()[0],0)
        self.assertNotEqual(prepare(source.store,source.rid,template,trial=1),rid)

    def test_tampered_update_or_policy_cannot_be_reassessed(self):
        from sqwdreamer.reassessment import prepare,candidate_options
        source,template,_,asset=self.completed_fixture()
        rid=prepare(source.store,source.rid,template)
        derived=Engine(source.store,rid)
        template.write_text('{}')
        with self.assertRaisesRegex(Halt,'source or policy changed'):
            candidate_options(derived)
        asset.write_bytes(b'changed')
        with self.assertRaises(Halt):prepare(source.store,source.rid,template)

    def test_source_reference_cannot_be_rewritten_after_preparation(self):
        from sqwdreamer.reassessment import prepare,candidate_options
        source,template,_,_=self.completed_fixture()
        rid=prepare(source.store,source.rid,template)
        derived=Engine(source.store,rid)
        reference=source.store.read(rid,'source-update.json')
        reference['trial']=999
        source.store.payload(rid,'source-update.json',reference)
        with self.assertRaisesRegex(Halt,'source binding changed'):
            candidate_options(derived)

    def test_failed_or_simulated_update_is_not_an_evaluation_source(self):
        from sqwdreamer.reassessment import prepare
        engine=self.engine()
        template=self.root/'template.json';atomic(template,{})
        with self.assertRaisesRegex(Halt,'completed native LoRA or ARA update'):
            prepare(engine.store,engine.rid,template)


class ApprovalTests(Workspace):
    def test_questions_are_unlabelled_pinned_and_quarantined(self):
        questions=self.root/'approval.jsonl'
        atomic(questions,canonical({'question':'What is 4 + 8?'})+'\n',raw=True)
        cfg=self.config({'evaluation':{'approval_questions':str(questions)}})
        self.assertIn(str(questions),cfg['_input_hashes'])
        atomic(questions,canonical({'question':'What is 4 + 8?','answer':'12'})+'\n',raw=True)
        with self.assertRaises(ValueError):verify_inputs(cfg)
        with self.assertRaisesRegex(ValueError,'without answer labels'):
            self.config({'evaluation':{'approval_questions':str(questions)}})

    def test_model_votes_are_budgeted_and_do_not_see_labels(self):
        from sqwdreamer.approval import assess,advance
        engine=self.engine({'evaluation':{'decision':'self_approval','approval_repeats':2}})
        pair={'id':'one','question':'What is 4 + 8?','answer':'DO_NOT_LEAK',
              'parent_prediction':{'answer':'11'},'candidate_prediction':{'answer':'12'}}
        result=assess(engine,{'pairs':[pair]})
        self.assertTrue(result['approved']);self.assertTrue(result['simulated'])
        self.assertEqual(result['passed'],2)
        self.assertGreater(engine.store.run(engine.rid)['eval_used'],0)
        self.assertEqual(engine.store.run(engine.rid)['used'],0)
        for row in engine.store.db.execute('SELECT prompt FROM requests WHERE run_id=?',(engine.rid,)):
            self.assertNotIn('DO_NOT_LEAK',row['prompt'])
            self.assertEqual(set(json.loads(row['prompt'])),{'question','parent_response','candidate_response','rubric'})
        self.assertFalse(advance(engine,result)['experimental_advanced'])
        summary=reporting.summarize(engine.store,engine.rid)
        self.assertEqual(summary['self_assessment']['approval_rate'],1)
        self.assertIsNone(summary['self_assessment']['independent_improvement'])
        before=engine.store.db.execute('SELECT count(*) FROM attempts').fetchone()[0]
        self.assertEqual(assess(engine,{'pairs':[pair]}),result)
        self.assertEqual(engine.store.db.execute('SELECT count(*) FROM attempts').fetchone()[0],before)

    def test_incomplete_pairs_and_uncertain_votes_cannot_pass_threshold(self):
        from sqwdreamer.approval import assess
        engine=self.engine({'evaluation':{'decision':'self_approval'}})
        pair={'id':0,'question':'Compute 4 + 8.','parent_prediction':{'answer':'12'},'candidate_prediction':{'answer':'12'}}
        with patch.object(engine,'control',return_value={'verdict':'uncertain','severity':'none','objection':'tie'}):
            self.assertFalse(assess(engine,{'pairs':[pair]})['approved'])
        with patch.object(engine,'control') as calls:
            value=assess(engine,{'pairs':[dict(pair,candidate_prediction=None)]})
        calls.assert_not_called();self.assertFalse(value['complete']);self.assertFalse(value['approved'])
        self.assertIsNone(value['independent_improvement'])

    def test_candidate_can_judge_its_outputs_with_a_pinned_owned_reference(self):
        from sqwdreamer.approval import assess,policy
        engine=self.engine({'evaluation':{'decision':'self_approval','approval_source':'candidate'},
                            'training':{'recipe':{'candidate_server':{'binary':'native-serve','config':'native-config.json'}}}})
        before=json.loads(canonical(engine.cfg));expected=digest(policy(engine.cfg))
        receipt={'references':{'candidate':{'url':'http://localhost:12345','model':'candidate','fingerprint':'immutable-candidate-fixture'}},'owners':[]}
        pair={'id':0,'question':'What is 4 + 8?','parent_prediction':{'answer':'11'},'candidate_prediction':{'answer':'12'}}
        with (patch('sqwdreamer.lifecycle.prepare_evaluation',return_value=receipt) as prepare,
              patch('sqwdreamer.lifecycle.close_evaluation') as cleanup,
              patch.object(HTTPBackend,'probe',return_value={'fixture':True}),patch.object(HTTPBackend,'generate',FakeBackend.generate)):
            result=assess(engine,{'pairs':[pair]})
        self.assertEqual(result['bound_approval_model'],'immutable-candidate-fixture')
        self.assertEqual(result['policy_hash'],expected)
        self.assertEqual(engine.cfg,before)
        self.assertEqual(prepare.call_args.kwargs['roles'],('candidate',))
        cleanup.assert_called_once()

    def test_explicit_self_approval_has_distinct_study_identity(self):
        from sqwdreamer.study_runner import identifier
        baseline=self.config()
        experimental=self.config({'evaluation':{'decision':'self_approval'}})
        self.assertNotEqual(identifier(baseline),identifier(experimental))
        changed=self.config({'evaluation':{'decision':'self_approval','approval_threshold':0.2}})
        self.assertNotEqual(identifier(experimental),identifier(changed))

    def test_experimental_pointer_is_idempotent_stale_checked_and_keeps_stable(self):
        from sqwdreamer.approval import policy,advance
        engine=self.engine({'evaluation':{'decision':'self_approval'}})
        engine.cfg['backend']='http'  # Unit protocol fixture; no real inference or model files.
        assessment={'approved':True,'simulated':False,'policy_hash':digest(policy(engine.cfg))}
        engine.store.payload(engine.rid,'self-approval.json',assessment)
        engine.store.payload(engine.rid,'training.json',{'native_job_completed':True,'simulated':False})
        engine.store.payload(engine.rid,'evaluation.json',{'cold_reload_verified':True})
        asset=self.root/'opaque-fixture';asset.write_text('authored pointer protocol fixture')
        reference={'run':engine.rid,'fingerprint':'candidate-v1','files':{str(asset):file_hash(asset)},'options':'fixture-only'}
        with engine.store.db:engine.store.db.execute('INSERT INTO meta VALUES(?,?)',('stable:fixture',canonical({'fingerprint':'original'})))
        with patch('sqwdreamer.study_runner.candidate',return_value=reference):
            first=advance(engine,assessment);second=advance(engine,assessment)
        self.assertTrue(first['experimental_advanced']);self.assertTrue(second['idempotent'])
        self.assertEqual(engine.store.db.execute("SELECT value FROM meta WHERE key='stable:fixture'").fetchone()[0],canonical({'fingerprint':'original'}))
        child=self.engine({'generation':1,'evaluation':{'decision':'self_approval'},
                           'models':{'fixture':{'model':'fixture','fingerprint':'fixture-v1'},
                                     'parent':{'model':'fixture','fingerprint':'wrong-parent','base_fingerprint':'fixture-v1'}},
                           'roles':{'solver':{'model':'parent'}}})
        child.cfg['backend']='http'
        child_assessment=dict(assessment,policy_hash=digest(policy(child.cfg)))
        self.assertEqual(child_assessment['policy_hash'],assessment['policy_hash'])
        child.store.payload(child.rid,'self-approval.json',child_assessment)
        child.store.payload(child.rid,'training.json',{'native_job_completed':True,'simulated':False})
        child.store.payload(child.rid,'evaluation.json',{'cold_reload_verified':True})
        with patch('sqwdreamer.study_runner.candidate',return_value=dict(reference,run=child.rid,fingerprint='candidate-v2')):
            with self.assertRaisesRegex(Halt,'stale experimental parent'):
                advance(child,child_assessment)
        engine.cfg['generation']=2
        with patch('sqwdreamer.study_runner.candidate',return_value=dict(reference,run='other-run')):
            with self.assertRaisesRegex(Halt,'changed for an already recorded run'):
                advance(engine,assessment)
        asset.write_text('tampered')
        with patch('sqwdreamer.study_runner.candidate',return_value=reference):
            with self.assertRaisesRegex(Halt,'verified native artifacts'):
                advance(engine,assessment)


class SelectionTests(unittest.TestCase):
    def test_large_ensemble_requires_vote_share_and_distinct_solution_texts(self):
        from sqwdreamer.selection import leading
        q={'question':'Compute 1 + 2.','answer_kind':'integer'}
        rows=[{'finish_reason':'stop','solution':{'answer':'3' if i<23 else '4','derivation':('correct-'+str(i%3)) if i<23 else 'wrong-'+str(i)}} for i in range(30)]
        self.assertEqual(leading(q,rows,3,0.75)[0],'3')
        result=decide(q,rows,3,{'preserved':True,'question':'Find the sum of one and two.'},{'answer':'3'},
                      {'0':{'verdict':'pass','severity':'none','objection':''}},{'verdict':'pass','severity':'none','objection':''},0.75)
        self.assertEqual(result['selected'],0);self.assertEqual(result['vote_counts'],{'3':23,'4':7})
        result=selector_diagnostics([{'solutions':rows,'decision':result}],[{'answer_kind':'integer','answer':'3'}],30)
        self.assertEqual(result['branch_correct'],23);self.assertEqual(result['branch_slots'],30)
        rows[22]['finish_reason']='length'
        self.assertIsNone(leading(q,rows,3,0.75)[0])
        self.assertIsNone(leading(q,[rows[0]]*30,3,0.75)[0])

    def test_engineering_diagnostic_keys_have_exact_physical_arithmetic(self):
        from fractions import Fraction
        root=Path(__file__).parent/'fixtures'
        labels=[json.loads(line) for line in (root/'engineering-selector-labels.jsonl').read_text().splitlines()]
        questions=[json.loads(line) for line in (root/'engineering-selector-questions.jsonl').read_text().splitlines()]
        expected=[Fraction(24,8),Fraction(60,12+18),12*(Fraction(1,6)+Fraction(1,3)),4*3,20*Fraction(1,4),12*5]
        self.assertEqual(len(labels),len(expected))
        for question,label,answer in zip(questions,labels,expected):
            self.assertNotIn('answer',question)
            self.assertEqual(question['question'],label['question'])
            self.assertEqual(Fraction(label['answer']),answer)

    def test_authored_diagnostic_keys_have_independent_exact_checks(self):
        from fractions import Fraction
        from math import comb
        root=Path(__file__).parent/'fixtures'
        labels=[json.loads(line) for line in (root/'selector-labels.jsonl').read_text().splitlines()]
        questions=[json.loads(line) for line in (root/'selector-questions.jsonl').read_text().splitlines()]
        recurrence=2
        for _ in range(5):recurrence=2*recurrence+1
        expected=[Fraction(4*3,comb(7,2)),sum(2*x+3*y==17 for x in range(9) for y in range(6)),recurrence]
        self.assertEqual(len(labels),len(expected))
        for question,label,answer in zip(questions,labels,expected):
            self.assertNotIn('answer',question)
            self.assertEqual(question['question'],label['question'])
            self.assertEqual(Fraction(label['answer']),answer)

    def fixtures(self):
        q={'question':'Compute three divided by four.','answer_kind':'rational'}
        solutions=[{'finish_reason':'stop','solution':{'answer':value,'derivation':str(i)}} for i,value in enumerate(['3/4','0.75','6/8','2/3'])]
        critics={'0':{'verdict':'fail','severity':'material','objection':'division by zero'},'1':{'verdict':'pass','severity':'none','objection':''}}
        return q,solutions,critics

    def test_fraction_and_contract(self):
        self.assertEqual(normalize('6/8','rational'),normalize('0.75','rational'))
        self.assertEqual(normalize('{b,a,a}','set'),('a','b'))
        with self.assertRaises(ValueError):normalize('0.75','integer')
        with self.assertRaises(ValueError):normalize('3 cm','rational')

    def test_reviewed_winner(self):
        q,s,c=self.fixtures()
        result=decide(q,s,3,{'preserved':True,'question':'What is the ratio of three to four?'},{'answer':'3/4'},c,{'verdict':'pass','severity':'none','objection':''})
        self.assertEqual(result['selected'],1)

    def test_reformulation_requires_distinct_text_and_separate_review(self):
        q,s,c=self.fixtures()
        blind={'answer':'3/4'}
        passed={'verdict':'pass','severity':'none','objection':''}
        same={'preserved':True,'question':'  COMPUTE three divided by four. '}
        self.assertEqual(decide(q,s,3,same,blind,c,passed)['reason'],'unchanged_or_missing_reformulation')
        rewritten={'preserved':True,'question':'What is the ratio of three to four?'}
        self.assertIsNone(decide(q,s,3,rewritten,blind,c)['selected'])
        for review in ({'verdict':'uncertain','severity':'none','objection':''},
                       {'verdict':'pass','severity':'material','objection':''},
                       {'verdict':'pass','severity':'none','objection':'Quantifier changed'}):
            self.assertIsNone(decide(q,s,3,rewritten,blind,c,review)['selected'])

    def test_blind_conflict_and_duplicates(self):
        q,s,c=self.fixtures()
        self.assertIsNone(decide(q,s,3,{'preserved':True},{'answer':'2/3'},c)['selected'])
        s[2]=s[0]
        self.assertIsNone(decide(q,s,3,{'preserved':True,'question':'What is the ratio of three to four?'},{'answer':'3/4'},c,{'verdict':'pass','severity':'none','objection':''})['selected'])

    def test_unanimous_wrong_diagnostic(self):
        q,s,c=self.fixtures()
        for row in s:row['solution']['answer']='1/2'
        ep={'solutions':s,'decision':{'selected':1}}
        result=selector_diagnostics([ep],[{'answer_kind':'rational','answer':'3/4'}])
        self.assertEqual(result['unanimous_wrong'],1)
        self.assertEqual(result['conditional_accuracy'],0)


class RecoveryTests(Workspace):
    def test_thirty_candidate_collection_resumes_after_partial_batch_without_repeating_answers(self):
        engine=self.engine({'episodes':1,'branches':30,'selection':{'policy':'v3'}})
        original=FakeBackend.generate;solvers=0
        def generate(client,role,*args):
            nonlocal solvers
            if role=='solver':
                solvers+=1
                if solvers==8:raise KeyboardInterrupt
            return original(client,role,*args)
        with patch.object(FakeBackend,'generate',generate):
            with self.assertRaises(KeyboardInterrupt):engine.collect()
        saved={row['key'] for row in engine.store.db.execute("SELECT key FROM requests WHERE role='solver' AND status='done'")}
        self.assertEqual(len(saved),7)
        Engine(engine.store,engine.rid).collect()
        complete={row['key'] for row in engine.store.db.execute("SELECT key FROM requests WHERE role='solver' AND status='done'")}
        self.assertEqual(len(complete),30);self.assertTrue(saved<=complete)
        episode=engine.store.episode(engine.rid,0)
        self.assertEqual(len(episode['solutions']),30)
        self.assertEqual(episode['decision']['policy'],'v3')
        self.assertEqual(sum(episode['decision']['vote_counts'].values()),30)
        self.assertIsNotNone(episode['decision']['selected'])

    def test_worker_stop_waits_through_identity_transition_without_another_signal(self):
        from sqwdreamer.workers import stop
        state=self.root/'owner';state.mkdir()
        atomic(state/'owner.json',{'owned':True,'pid':123456,'process_identity':'original native process'})
        with (patch('sqwdreamer.workers.verify_owner',return_value=True),
              patch('sqwdreamer.workers.process_identity',side_effect=['exiting transition',None]),
              patch('sqwdreamer.workers.os.kill') as kill,patch('sqwdreamer.workers.time.sleep')):
            result=stop(state)
        self.assertTrue(result['stopped']);kill.assert_called_once()

    def test_ara_requires_completed_fit_and_isolated_export(self):
        from sqwdreamer.native import ara_export
        output=self.root/'output';run=output/'run';run.mkdir(parents=True)
        projection=run/'projection.sqw';projection.write_bytes(b'authored opaque projection fixture')
        event={'complete':True,'steps':1,'initial_loss':1.0,'final_loss':2.0}
        files,result=ara_export([event],run,output)
        self.assertEqual(files,{str(projection):file_hash(projection)})
        self.assertEqual(result['final_loss'],2.0)  # Completion is not an improvement claim.
        for change in ({'complete':False},{'steps':0},{'final_loss':float('nan')}):
            with self.assertRaises(Halt):ara_export([dict(event,**change)],run,output)
        projection.unlink()
        with self.assertRaisesRegex(Halt,'isolated projection'):
            ara_export([event],run,output)

    def test_ara_worker_uses_native_asset_argument_and_rejects_changed_bytes(self):
        from types import SimpleNamespace
        from sqwdreamer.workers import start
        binary=self.root/'streamyqwen-serve-fixture';binary.write_bytes(b'authored worker fixture')
        config=self.root/'native.json';atomic(config,{'host':'127.0.0.1','port':18119,'model_id':'fixture'})
        asset=self.root/'projection.sqw';asset.write_bytes(b'authored opaque ARA fixture')
        child=SimpleNamespace(pid=123456,poll=lambda:None)
        with (patch('sqwdreamer.workers.subprocess.run',return_value=SimpleNamespace(returncode=0,stdout='',stderr='')),
              patch('sqwdreamer.workers.subprocess.Popen',return_value=child) as launch,
              patch('sqwdreamer.workers.socket.create_connection',side_effect=OSError('no endpoint')),
              patch('sqwdreamer.workers.process_identity',return_value='owned fixture process'),
              patch.object(HTTPBackend,'probe',return_value={'fixture':True})):
            owner=start(binary,config,self.root/'state',ara_projection=asset)
            argv=launch.call_args.args[0]
            self.assertIn('--ara',argv);self.assertNotIn('--lora-options',argv)
            self.assertEqual(argv[argv.index('--ara-sha256')+1],file_hash(asset))
            self.assertEqual(owner['adapter_files'],{str(asset):file_hash(asset)})
            asset.write_bytes(b'changed')
            with self.assertRaisesRegex(RuntimeError,'adapter identity changed'):
                start(binary,config,self.root/'state',ara_projection=asset)
            self.assertEqual(launch.call_count,1)

    def test_native_worker_imports_correct_package_when_embedded_elsewhere(self):
        import subprocess,sys
        engine=self.engine()
        working=self.root/'embedding';working.mkdir()
        decoy=working/'sqwdreamer';decoy.mkdir()
        (decoy/'__init__.py').write_text('')
        (decoy/'native.py').write_text("raise RuntimeError('wrong worker package')\n")
        source_root=str(Path(__file__).resolve().parents[1])
        script="""import sys,json
sys.path.insert(0,sys.argv[1])
from sqwdreamer.store import Store
from sqwdreamer.native import run_job
s=Store(sys.argv[2])
with s.lock():
    receipt=run_job(s,sys.argv[3],'unit-worker-import',[sys.executable,'-c','print(\"authored subprocess fixture\")'],10)
print(json.dumps(receipt));s.close()
"""
        result=subprocess.run([sys.executable,'-c',script,source_root,str(engine.store.root),engine.rid],cwd=working,capture_output=True,text=True,timeout=20)
        self.assertEqual(result.returncode,0,result.stderr)
        receipt=json.loads(result.stdout)
        self.assertEqual(receipt['returncode'],0)
        job=engine.store.root/engine.rid/'jobs'/receipt['key']
        self.assertIn('authored subprocess fixture',(job/'stdout.log').read_text())
        self.assertEqual((job/'worker.stderr.log').read_text(),'')

    def test_frozen_source_and_workers_keep_working_directory_without_importing_checkout(self):
        import subprocess
        from sqwdreamer.recovery import resume_saved
        working=self.root/'working';working.mkdir()
        decoy=working/'sqwdreamer';decoy.mkdir()
        (decoy/'__init__.py').write_text('')
        (decoy/'__main__.py').write_text("raise RuntimeError('wrong checkout imported')\n")
        contents={'__init__.py':'',
                  '__main__.py':"import json,subprocess,sys,os\nprint(json.dumps({'cwd':os.getcwd(),'worker':subprocess.check_output([sys.executable,'-m','sqwdreamer.native'],text=True).strip()}))\n",
                  'native.py':"print(__file__)\n"}
        import hashlib
        hashes={name:hashlib.sha256(value.encode()).hexdigest() for name,value in contents.items()}
        expected=digest(hashes)
        cfg={'_implementation':expected,'_working_directory':str(working)}
        rid=digest(cfg)[:20];root=self.root/'store';snapshot=root/rid/'implementation'
        for name,value in contents.items():atomic(snapshot/'sqwdreamer'/name,value,raw=True)
        atomic(snapshot/'implementation-manifest.json',{'implementation':expected,'files':hashes})
        atomic(root/rid/'config.json',cfg)
        base_run=subprocess.run;received=[]
        def capture(*args,**kwargs):
            value=base_run(*args,**kwargs,capture_output=True,text=True)
            received.append(value);return value
        with patch('sqwdreamer.recovery.subprocess.run',side_effect=capture):
            result=resume_saved(root,rid,expected,['resume','--run',rid])
        self.assertEqual(result,0,received[0].stderr)
        evidence=json.loads(received[0].stdout)
        self.assertEqual(evidence['cwd'],str(working))
        self.assertEqual(Path(evidence['worker']),snapshot/'sqwdreamer/native.py')

    def test_native_output_parent_exists_and_cannot_alias_model(self):
        from sqwdreamer.native import prepare_output
        engine=self.engine()
        package=self.root/'immutable';package.mkdir()
        marker=package/'original';marker.write_text('unchanged')
        output=prepare_output(engine.store,engine.rid,package)
        self.assertTrue(output.is_dir())
        output.rmdir()
        output.symlink_to(package,target_is_directory=True)
        with self.assertRaisesRegex(Halt,'aliases'):
            prepare_output(engine.store,engine.rid,package)
        self.assertEqual(list(package.iterdir()),[marker])
        self.assertEqual(marker.read_text(),'unchanged')

    def test_copied_reformulation_gets_one_explicit_repair(self):
        engine=self.engine()
        question='What is 4 + 8?'
        answers=[{'question':question,'preserved':True,'mapping':'unchanged'},
                 {'question':'Compute 4 + 8.','preserved':True,'mapping':'same sum'}]
        replies=[{'finish_reason':'stop','final':canonical(answer),'request_key':str(i)} for i,answer in enumerate(answers)]
        with patch.object(engine,'request',side_effect=replies) as request:
            value=engine.control(0,'reformulator',canonical({'question':question}))
        self.assertEqual(value,answers[1])
        repair=json.loads(request.call_args_list[1].args[2])
        self.assertEqual(repair['original_input'],{'question':question})
        self.assertIn('copied',repair['error'])
        self.assertIn('Copying',repair['repair'])

    def test_failed_reformulation_does_not_spend_critic_calls(self):
        engine=self.engine({'episodes':1})
        original=engine.control
        def control(number,role,content,branch=0,bucket='collection'):
            if role=='reformulator':return None
            return original(number,role,content,branch,bucket)
        with patch.object(engine,'control',side_effect=control):engine.collect()
        count=engine.store.db.execute("SELECT count(*) FROM requests WHERE run_id=? AND role IN ('critic','blind_solver','reformulation_critic')",(engine.rid,)).fetchone()[0]
        self.assertEqual(count,0)
        self.assertIsNone(engine.store.episode(engine.rid,0)['decision']['selected'])

    def test_saved_source_resume_after_framework_change_and_tamper_refusal(self):
        import subprocess,sys
        from sqwdreamer.recovery import verify
        engine=self.engine({'episodes':1})
        engine.collect()
        before=engine.store.db.execute('SELECT count(*) FROM attempts').fetchone()[0]
        cfg=engine.cfg
        snapshot=verify(engine.store.root/engine.rid,cfg['_implementation'])
        script="""import sys
from unittest.mock import patch
from sqwdreamer.__main__ import main
with patch('sqwdreamer.config.implementation',return_value='different-version'):
    sys.exit(main(sys.argv[1:]))
"""
        result=subprocess.run([sys.executable,'-c',script,'resume','--storage='+str(engine.store.root),'--run',engine.rid,'--until','select'],capture_output=True,text=True,timeout=30)
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertIn('verified saved coordinator',result.stderr)
        self.assertEqual(json.loads(result.stdout)['run'],engine.rid)
        self.assertEqual(engine.store.db.execute('SELECT count(*) FROM attempts').fetchone()[0],before)
        (snapshot/'sqwdreamer/engine.py').write_text('# replaced source\n')
        with self.assertRaisesRegex(ValueError,'integrity'):
            verify(engine.store.root/engine.rid,cfg['_implementation'])

    def test_unfinished_study_delegates_to_saved_coordinator_before_locking(self):
        import subprocess,sys
        from sqwdreamer.study_runner import run
        cfg=self.config({'episodes':1,'training':{'recipe':{'validate':['native','validate'],'train':['native','train']}}})
        store=Store(cfg['storage']);self.addCleanup(store.close)
        with store.lock():state=run(cfg,store,30,until='select')
        before=store.db.execute('SELECT count(*) FROM attempts').fetchone()[0]
        script="""import sys
from unittest.mock import patch
from sqwdreamer.__main__ import main
with patch('sqwdreamer.config.implementation',return_value='different-version'):
    sys.exit(main(sys.argv[1:]))
"""
        result=subprocess.run([sys.executable,'-c',script,'study-run','--config='+str(self.path),'--allocation-seconds','30','--until','select'],capture_output=True,text=True,timeout=30)
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertIn('verified saved coordinator',result.stderr)
        self.assertEqual(json.loads(result.stdout)['id'],state['id'])
        self.assertEqual(store.db.execute('SELECT count(*) FROM attempts').fetchone()[0],before)

    def test_learning_study_refuses_unchecked_handoff_before_collection(self):
        from sqwdreamer.study_runner import run
        cfg=self.config({'training':{'recipe':{'validate':['native','validate'],'train':['native','train']}}})
        store=Store(cfg['storage']);self.addCleanup(store.close)
        with self.assertRaisesRegex(Halt,'independent suite'):
            run(cfg,store,30)
        self.assertEqual(store.db.execute('SELECT count(*) FROM requests').fetchone()[0],0)

    def test_capacity_estimate_requires_timed_pilot_and_timezone(self):
        from sqwdreamer.capacity import estimate
        engine=self.engine()
        with self.assertRaisesRegex(ValueError,'UTC offset'):
            estimate(engine.store,engine.rid,'2026-12-08T12:00:00',episodes=4)
        unmeasured=estimate(engine.store,engine.rid,'2026-12-08T12:00:00+01:00',episodes=4)
        self.assertFalse(unmeasured['estimable'])
        engine.collect()
        with patch('sqwdreamer.capacity.time.time',return_value=0):
            result=estimate(engine.store,engine.rid,'2026-12-08T12:00:00+01:00',episodes=8)
        self.assertTrue(result['estimable'])
        self.assertEqual(result['target_episodes'],8)
        self.assertEqual(result['planned_seconds_per_round'],result['projected_collection_seconds']*2+1800)
        self.assertIn('provisional',result['scope'])

    def test_engine_archives_reformulation_review_without_solutions(self):
        engine=self.engine()
        engine.collect()
        episode=engine.store.episode(engine.rid,0)
        self.assertEqual(episode['reformulation_review']['verdict'],'pass')
        row=engine.store.db.execute("SELECT prompt FROM requests WHERE run_id=? AND role='reformulation_critic' LIMIT 1",(engine.rid,)).fetchone()
        self.assertIsNotNone(row)
        self.assertEqual(set(json.loads(row['prompt'])),{'original_question','reformulated_question'})
    def test_strand_controller_observation_resume_and_extension(self):
        from sqwdreamer.study_runner import run
        cfg=self.config({'purpose':'observation','seeding':{'strategy':'unseeded'},'episodes':1,
                         'study':{'class':'chat_dreaming','strands':2,'iterations':2}})
        store=Store(cfg['storage']);self.addCleanup(store.close)
        with store.lock():
            first=run(cfg,store,60)
            self.assertEqual(len(first['slots']),4)
            self.assertTrue(all(slot['status']=='closed' for slot in first['slots'].values()))
            attempts=store.db.execute('SELECT COUNT(*) FROM attempts').fetchone()[0]
            again=run(cfg,store,60)
            self.assertEqual(first['id'],again['id'])
            self.assertEqual(attempts,store.db.execute('SELECT COUNT(*) FROM attempts').fetchone()[0])
            cfg['study']['iterations']=3;cfg['episodes']=2
            extended=run(cfg,store,60)
            self.assertEqual(first['id'],extended['id'])
            self.assertEqual(len(extended['slots']),6)
            for key,slot in extended['slots'].items():
                self.assertEqual(len(store.episodes(slot['run'])),2 if key.endswith('/2') else 1)

    def test_explicit_time_allocation_keeps_frozen_config_and_charges(self):
        import time
        engine=self.engine()
        engine.request(0,'solver','test')
        before=engine.store.run(engine.rid)
        deadline=time.time()+1800
        engine.store.allocate_time(engine.rid,deadline,'bounded new allocation')
        after=engine.store.run(engine.rid)
        self.assertEqual(before['config'],after['config'])
        self.assertEqual(before['used'],after['used'])
        self.assertEqual(engine.store.deadline(engine.rid),deadline)

    def test_cumulative_refit_preserves_prior_batch_and_isolates_strands(self):
        original=self.engine()
        original.collect();original.export()
        dataset=original.store.root/original.rid/'dataset.jsonl'
        manifest=original.store.root/original.rid/'dataset-manifest.json'
        before=file_hash(dataset)
        changes={'generation':1,'study':{'continuation':'cumulative_refit','cumulative_datasets':[{'dataset':str(dataset),'manifest':str(manifest)}]}}
        current=self.engine(changes)
        current.collect();result=current.export()
        self.assertEqual(result['fresh_examples'],4)
        self.assertGreater(result['inherited_examples'],0)
        self.assertEqual(file_hash(dataset),before)
        crossed=self.engine(dict(changes,study=dict(changes['study'],strand=1)))
        crossed.collect()
        with self.assertRaises(Halt):crossed.export()

    def test_training_rows_match_solver_question_and_output_contract(self):
        from sqwdreamer.engine import target_instruction
        for objective in ('answer_only','final_with_derivation'):
            engine=self.engine({'experiment':objective,'training':{'min_examples':1,'target':objective},
                                'roles':{'solver':{'model':'fixture','enable_thinking':False}}})
            engine.collect();engine.export()
            row=json.loads((engine.store.root/engine.rid/'dataset.jsonl').read_text().splitlines()[0])
            self.assertEqual(row['messages'][0],{'role':'system','content':target_instruction(engine.cfg)})
            self.assertEqual(set(json.loads(row['messages'][1]['content'])),{'question'})
            target=json.loads(row['messages'][2]['content'])
            self.assertEqual(set(target),{'answer'} if objective=='answer_only' else {'answer','derivation'})
            self.assertIs(row['enable_thinking'],False)

    def test_live_readonly_inspection_snapshot_and_search(self):
        engine=self.engine()
        engine.collect()
        with engine.store.lock():
            reader=Store(engine.store.root,readonly=True)
            self.addCleanup(reader.close)
            self.assertEqual(len(reader.episodes(engine.rid)),4)
            self.assertEqual(len(reader.search(engine.rid,'Adding',role='solver')),4)
            self.assertEqual(reader.search(engine.rid,"' OR 1=1 --"),[])
            ep=engine.store.episode(engine.rid,0);ep['question']['domain']='newly_written_domain'
            engine.store.save_episode(engine.rid,0,ep)
            self.assertNotEqual(reader.episode(engine.rid,0)['question']['domain'],'newly_written_domain')
            with self.assertRaises(Exception):reader.db.execute("UPDATE runs SET status='changed'")

    def test_worker_launch_intent_prevents_duplicate_fork(self):
        from sqwdreamer.workers import start
        state=self.root/'ambiguous-worker';state.mkdir()
        atomic(state/'launch-intent.json',{'argv':['native-server']})
        with patch('sqwdreamer.workers.subprocess.Popen') as launch:
            with self.assertRaises(RuntimeError):start('/not/launched/streamyqwen-serve','missing.json',state)
        launch.assert_not_called()

    def test_bare_condition_mismatch_cannot_resume_more_samples(self):
        engine=self.engine({'purpose':'observation','seeding':{'strategy':'unseeded'},
                            'study':{'class':'bare_continuation'},'roles':{'solver':{'input_mode':'raw'}}})
        with self.assertRaises(Halt):engine.collect()
        count=engine.store.db.execute('SELECT COUNT(*) FROM requests').fetchone()[0]
        with self.assertRaises(Halt):engine.collect()
        self.assertEqual(count,engine.store.db.execute('SELECT COUNT(*) FROM requests').fetchone()[0])

    def test_foreign_worker_pid_not_signalled(self):
        from sqwdreamer.workers import stop
        state=self.root/'worker';state.mkdir()
        atomic(state/'owner.json',{'pid':12345,'process_identity':'original native process','owned':True})
        with patch('sqwdreamer.workers.process_identity',return_value='different reused PID'),patch('sqwdreamer.workers.os.kill') as kill:
            with self.assertRaises(RuntimeError):stop(state)
        kill.assert_not_called()

    def test_observation_is_unfiltered_and_not_trainable(self):
        engine=self.engine({'purpose':'observation','seeding':{'strategy':'unseeded'},'episodes':2})
        engine.collect()
        roles=engine.store.db.execute('SELECT DISTINCT role FROM requests').fetchall()
        self.assertEqual([r[0] for r in roles],['solver'])
        self.assertEqual(engine.store.db.execute('SELECT COUNT(*) FROM requests').fetchone()[0],8)
        self.assertTrue(all(ep['decision']['selected'] is None for ep in engine.store.episodes(engine.rid)))
        self.assertTrue(all(ep['decision']['reason']=='observation_only_no_approval_filter' for ep in engine.store.episodes(engine.rid)))
        with self.assertRaises(Halt):engine.export()
        count=engine.store.db.execute('SELECT COUNT(*) FROM attempts').fetchone()[0]
        engine.collect()
        self.assertEqual(count,engine.store.db.execute('SELECT COUNT(*) FROM attempts').fetchone()[0])

    def test_native_relative_options_and_hash_pins(self):
        from sqwdreamer.native import adapter_manifest,exported_pause
        output=self.root/'output';output.mkdir()
        asset=output/'projection.sqwlr';asset.write_bytes(b'synthetic opaque asset fixture')
        options=output/'lora-options.json'
        value={'path_base':'options','lora':[{'path':asset.name,'scale':1,'sha256':file_hash(asset)}]}
        atomic(options,value)
        self.assertEqual(len(adapter_manifest(options,output)),2)
        atomic(options,{'path_base':'cwd','lora':[dict(value['lora'][0],path='output/'+asset.name)]})
        with patch('sqwdreamer.native.Path.cwd',return_value=self.root):
            self.assertEqual(len(adapter_manifest(options,output)),2)
        atomic(options,value)
        asset.write_bytes(b'changed')
        with self.assertRaises(Halt):adapter_manifest(options,output)
        self.assertTrue(exported_pause([{'event':'paused','durable':True,'steps':1,'exported':3}]))
        self.assertFalse(exported_pause([{'event':'paused','durable':True,'steps':0,'exported':0}]))

    def test_diagnostics_seal_and_export_exclusion(self):
        from sqwdreamer.evaluation import diagnose
        questions=self.root/'diagnostic-questions.jsonl'
        labels=self.root/'diagnostic-labels.jsonl'
        rows=[{'question':f'What is {a} + 2?','domain':'arithmetic','answer_kind':'integer','abstain':False} for a in range(1,5)]
        questions.write_text(''.join(canonical(row)+'\n' for row in rows))
        labels.write_text(''.join(canonical({'question':row['question'],'answer_kind':'integer','answer':str(a+2)})+'\n' for a,row in enumerate(rows,1)))
        engine=self.engine({'purpose':'diagnostic','seeding':{'strategy':'supplied','questions_file':str(questions)}})
        engine.collect()
        result=diagnose(engine,labels)
        self.assertEqual(result['selected_correct'],4)
        self.assertFalse(result['training_eligible'])
        self.assertTrue((engine.store.root/engine.rid/'diagnostic-seal.json').exists())
        with self.assertRaises(Halt):engine.export()

    def test_native_ambiguous_job_not_relaunched(self):
        from sqwdreamer.native import run_job
        engine=self.engine()
        argv=['/not/launched/streamyqwen-train-lora']
        key=digest([engine.rid,'train',argv])
        with engine.store.db:
            engine.store.db.execute('INSERT INTO jobs VALUES(?,?,?,?,?)',(key,engine.rid,'train','running','{}'))
        with patch('sqwdreamer.native.subprocess.Popen',side_effect=AssertionError('must not launch')):
            with self.assertRaises(Halt):run_job(engine.store,engine.rid,'train',argv,10)

    def test_native_receipt_recovery(self):
        from sqwdreamer.native import run_job
        engine=self.engine()
        argv=['/not/launched/streamyqwen-train-lora']
        key=digest([engine.rid,'train',argv])
        receipt={'key':key,'returncode':0}
        atomic(engine.store.root/engine.rid/'jobs'/key/'receipt.json',receipt)
        with patch('sqwdreamer.native.subprocess.Popen',side_effect=AssertionError('must not launch')):
            self.assertEqual(run_job(engine.store,engine.rid,'train',argv,10),receipt)

    def test_collection_resume_export_identical(self):
        engine=self.engine()
        engine.collect();manifest=engine.export()
        first=file_hash(engine.store.root/engine.rid/'dataset.jsonl')
        counts=engine.store.db.execute('SELECT COUNT(*) FROM attempts').fetchone()[0]
        engine.collect();again=engine.export()
        self.assertEqual(first,file_hash(engine.store.root/engine.rid/'dataset.jsonl'))
        self.assertEqual(manifest,again)
        self.assertEqual(counts,engine.store.db.execute('SELECT COUNT(*) FROM attempts').fetchone()[0])
        self.assertEqual(manifest['rows'],4)

    def test_budget_stop_before_call(self):
        engine=self.engine({'limits':{'generated_tokens':1}})
        with self.assertRaises(Halt):engine.collect()
        self.assertEqual(engine.store.db.execute('SELECT COUNT(*) FROM attempts').fetchone()[0],0)

    def test_ambiguous_request_charged_before_retry(self):
        engine=self.engine()
        with patch.object(FakeBackend,'generate',side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):engine.request(0,'solver','test')
        run=engine.store.run(engine.rid)
        self.assertGreater(run['reserved'],0)
        reply=engine.request(0,'solver','test')
        run=engine.store.run(engine.rid)
        self.assertEqual(run['reserved'],0)
        self.assertGreater(run['used'],reply['generated_tokens'])
        statuses=[r[0] for r in engine.store.db.execute('SELECT status FROM attempts ORDER BY number')]
        self.assertEqual(statuses,['unknown','done'])

    def test_spooled_response_recovered_without_inference(self):
        engine=self.engine()
        import sqwdreamer.engine as module
        real_atomic=module.atomic
        def crash(path,value,**kwargs):
            real_atomic(path,value,**kwargs)
            if '/requests/' in str(path):raise KeyboardInterrupt
        with patch.object(module,'atomic',side_effect=crash):
            with self.assertRaises(KeyboardInterrupt):engine.request(0,'solver','test')
        with patch.object(FakeBackend,'generate',side_effect=AssertionError('must not dispatch')):
            reply=engine.request(0,'solver','test')
        self.assertTrue(reply['simulated'])
        self.assertEqual(engine.store.run(engine.rid)['reserved'],0)

    def test_quarantine(self):
        engine=self.engine()
        engine.collect()
        questions=self.root/'protected.jsonl'
        question=engine.store.episodes(engine.rid)[0]['question']['question']
        questions.write_text(canonical({'question':question})+'\n')
        second=self.engine({'evaluation':{'quarantine':str(questions)}})
        second.collect()
        self.assertEqual(second.store.episodes(second.rid)[0]['decision']['reason'],'protected_or_duplicate_question')

    def test_single_writer(self):
        engine=self.engine()
        second=Store(engine.store.root)
        self.addCleanup(second.close)
        with engine.store.lock():
            with self.assertRaises(RuntimeError):
                with second.lock():pass

    def test_export_excludes_negatives(self):
        engine=self.engine()
        engine.collect()
        ep=engine.store.episode(engine.rid,0)
        ep['decision']={'selected':None,'reason':'supported flaw'}
        engine.store.save_episode(engine.rid,0,ep,'rejected')
        manifest=engine.export()
        self.assertEqual(manifest['rows'],3)
        self.assertNotIn(0,[r['episode'] for r in manifest['members']])

    def test_ara_requires_supported_negative(self):
        engine=self.engine({'training':{'mode':'ara','min_examples':1}})
        engine.collect()
        with self.assertRaises(Halt):engine.export()
        ep=engine.store.episode(engine.rid,0)
        # A specific judged flaw is required, not just a minority answer.
        ep['critics']['3']={'verdict':'fail','severity':'material','objection':'An explicit invalid arithmetic step.'}
        engine.store.save_episode(engine.rid,0,ep)
        manifest=engine.export()
        rows=[json.loads(line) for line in (engine.store.root/engine.rid/'dataset.jsonl').read_text().splitlines()]
        self.assertEqual(sum(row['positive'] is False for row in rows),1)
        self.assertEqual(manifest['mode'],'ara')

    def test_explicit_all_branch_review_can_collect_a_critic_checked_negative(self):
        engine=self.engine({'episodes':1,'training':{'mode':'ara','min_examples':1},'selection':{'review_all':True}})
        original=FakeBackend.generate;solvers=0
        def generate(client,role,content,settings,random_seed):
            nonlocal solvers
            reply=original(client,role,content,settings,random_seed)
            value=json.loads(reply['final'])
            if role=='solver':
                solvers+=1
                if solvers==4:value={'answer':str(int(value['answer'])+1),'derivation':'Authored invalid addition step.'}
            if role=='critic' and json.loads(content)['solution']['derivation']=='Authored invalid addition step.':
                value={'verdict':'fail','severity':'material','objection':'The stated addition is off by one.'}
            reply['final']=canonical(value)
            return reply
        with patch.object(FakeBackend,'generate',generate):engine.collect()
        manifest=engine.export()
        rows=[json.loads(line) for line in (engine.store.root/engine.rid/'dataset.jsonl').read_text().splitlines()]
        self.assertEqual(sum(row['positive'] is True for row in rows),1)
        self.assertEqual(sum(row['positive'] is False for row in rows),1)
        self.assertEqual(manifest['rows'],2)
        self.assertEqual(len(engine.store.episode(engine.rid,0)['critics']),4)

    def test_wrong_native_recipe_mode_fails_before_collection(self):
        from sqwdreamer.__main__ import execute
        engine=self.engine({'backend':'http','models':{'fixture':{'model':'fixture','fingerprint':'fixture-v1','url':'http://localhost:12345'}},
                            'training':{'mode':'ara','recipe':{'validate':['streamyqwen-train-lora'],'train':['streamyqwen-train-lora']}}})
        result=execute(engine.store,engine.rid,'train')
        self.assertEqual(result['status'],'interrupted')
        self.assertIn('executable differs',result['reason'])
        self.assertEqual(engine.store.db.execute('SELECT count(*) FROM requests').fetchone()[0],0)


class ReportTests(Workspace):
    def test_changed_effective_binding_gets_a_fresh_client_and_discovery(self):
        engine=self.engine({'backend':'http','episodes':1,'models':{'fixture':{'model':'first','fingerprint':'first-v1','url':'http://localhost:12345'}}})
        original=dict(engine.cfg['models']['fixture'])
        observed=[]
        def generate(client,*args):
            observed.append(client.model['model'])
            return FakeBackend.generate(client,*args)
        with patch.object(HTTPBackend,'probe',return_value={'fixture':True}) as probe,patch.object(HTTPBackend,'generate',generate):
            engine.request(0,'solver',canonical({'question':'What is 2 + 3?'}))
            engine.cfg['models']['fixture'].update(model='replacement',fingerprint='replacement-v1',url='http://localhost:54321')
            engine.request(0,'solver',canonical({'question':'What is 2 + 3?'}))
            engine.cfg['models']['fixture']=original
            engine.request(0,'solver',canonical({'question':'What is 4 + 8?'}))
        self.assertEqual(observed,['first','replacement','first']);self.assertEqual(probe.call_count,2)
        self.assertEqual(len(list((engine.store.root/engine.rid).glob('worker-*.json'))),2)

    def test_interrupted_evaluation_archives_dispatch_intent_without_authentication_values(self):
        from sqwdreamer.snapshot import capture
        engine=self.engine({'backend':'http','episodes':1,'models':{'fixture':{'model':'fixture-advertised','fingerprint':'fixture-v1',
            'url':'http://localhost:12345','bearer_token_env':'DREAMER_TEST_BEARER'}},'roles':{'blind_solver':{'enable_thinking':False}}})
        question='A saved question with <script>untrusted text</script>'
        with patch.dict('os.environ',{'DREAMER_TEST_BEARER':'synthetic-secret-not-for-archive'}),patch.object(HTTPBackend,'probe',side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):engine.request(-1,'blind_solver',canonical({'question':question}),bucket='evaluation')
        row=engine.store.db.execute('SELECT payload FROM attempt_contexts').fetchone()
        context=json.loads(row[0]);self.assertEqual(context['model_profile']['model'],'fixture-advertised')
        self.assertEqual(context['http_body']['seed'],context['request_seed'])
        self.assertFalse(context['http_body']['enable_thinking'])
        self.assertNotIn('synthetic-secret-not-for-archive',row[0])
        self.assertNotIn('Authorization',row[0])
        self.assertGreater(engine.store.run(engine.rid)['eval_reserved'],0)
        output=self.root/'archive';result=reporting.browse(engine.store,engine.rid,output)
        text=(output/'index.html').read_text()
        self.assertEqual(result['episodes'],0);self.assertEqual(result['requests'],1)
        self.assertIn('outside discovery episodes',text);self.assertIn('fixture-advertised',text)
        self.assertNotIn('<script>',text);self.assertIn('&lt;script&gt;',text)
        reader=Store(engine.store.root,readonly=True)
        try:capture(reader,[engine.rid],self.root/'snapshot')
        finally:reader.close()
        copied=Store(self.root/'snapshot',readonly=True)
        try:self.assertEqual(copied.db.execute('SELECT payload FROM attempt_contexts').fetchone()[0],row[0])
        finally:copied.close()

    def test_legacy_evaluation_without_context_extension_remains_inspectable(self):
        engine=self.engine({'episodes':1})
        engine.request(-1,'blind_solver',canonical({'question':'What is 2 + 3?'}),bucket='evaluation')
        with engine.store.db:
            engine.store.db.execute('DROP TABLE attempt_contexts')
            engine.store.db.execute("DELETE FROM meta WHERE key='extension:attempt_contexts'")
        engine.store.payload(engine.rid,'evaluation.json',{'items':1,'gain':0,'fixture':'source evidence'})
        output=self.root/'legacy-archive';result=reporting.browse(engine.store,engine.rid,output)
        self.assertEqual(result['requests'],1)
        text=(output/'index.html').read_text()
        self.assertIn('Missing metadata is unknown',text);self.assertIn('source evidence',text)
        request=json.loads((output/'requests.jsonl').read_text())
        self.assertIsNone(request['attempts'][0]['dispatch_context'])
        self.assertEqual(request['attempts'][0]['reply']['finish_reason'],'stop')

    def test_managed_ara_candidate_uses_projection_instead_of_lora_options(self):
        from sqwdreamer.lifecycle import prepare_evaluation
        template=self.root/'native-template.json';atomic(template,{'port':18119})
        engine=self.engine({'models':{'fixture':{'model':'fixture','fingerprint':'fixture-v1','package':str(self.root/'immutable')}},
                            'training':{'mode':'ara','recipe':{'candidate_server':{'binary':'native-serve','config':str(template)}}}})
        projection=engine.store.root/engine.rid/'native-output/run/projection.sqw'
        projection.parent.mkdir(parents=True);projection.write_bytes(b'authored opaque ARA fixture')
        files={str(projection):file_hash(projection)}
        engine.store.payload(engine.rid,'native-output-manifest.json',{'mode':'ara','projection':str(projection),'files':files})
        owner={'adapter_files':files,'binary_sha256':'fixture-native-build','state':str(self.root/'owned-state')}
        with patch('sqwdreamer.workers.start',return_value=owner) as start:
            result=prepare_evaluation(engine,roles=('candidate',))
        self.assertEqual(start.call_args.kwargs['ara_projection'],projection)
        self.assertEqual(result['adaptation_mode'],'ara')
        self.assertTrue(result['cold_reload_verified'])

    def test_unlabelled_assessment_does_not_invent_independent_scores(self):
        from sqwdreamer.evaluation import evaluate
        questions=self.root/'assessment.jsonl'
        questions.write_text(canonical({'question':'What is 2 + 3?'})+'\n')
        engine=self.engine({'evaluation':{'decision':'self_approval','approval_questions':str(questions),'max_tokens':64,'bootstrap_draws':100},
                            'training':{'recipe':{'candidate_server':{'binary':'native-serve','config':'native-config.json'}}}})
        receipt={'references':{name:{'url':'http://localhost:12345','model':name,'fingerprint':name+'-fixture'} for name in ('parent','candidate','original')},'owners':[]}
        with (patch('sqwdreamer.lifecycle.prepare_evaluation',return_value=receipt),patch('sqwdreamer.lifecycle.close_evaluation'),
              patch.object(HTTPBackend,'probe',return_value={'fixture':True}),patch.object(HTTPBackend,'generate',FakeBackend.generate)):
            result=evaluate(engine)
        self.assertFalse(result['independently_scored'])
        self.assertIsNone(result['gain']);self.assertIsNone(result['interval'])
        self.assertIsNone(result['pairs'][0]['candidate'])
        self.assertEqual(result['pairs'][0]['candidate_prediction']['answer'],'5')
        self.assertNotIn('candidate_vs_original',result)

    def test_preflight_failure_cleanup_only_stops_recorded_owned_launches(self):
        from sqwdreamer.lifecycle import close_evaluation
        engine=self.engine()
        state=self.root/'never-started';state.mkdir()
        with patch('sqwdreamer.workers.stop') as stop:
            close_evaluation(engine,{'owners':[{'state':str(state),'pending':True}]})
        stop.assert_not_called()
        atomic(state/'launch-intent.json',{'argv':['native-fixture']})
        with patch('sqwdreamer.workers.stop',side_effect=RuntimeError('unknown owner')):
            with self.assertRaisesRegex(Halt,'cleanup needs reconciliation'):
                close_evaluation(engine,{'owners':[{'state':str(state),'pending':True}]})

    def test_managed_evaluation_uses_distinct_refs_and_restores_roles(self):
        from sqwdreamer.evaluation import evaluate
        suite=self.root/'suite.jsonl'
        suite.write_text(canonical({'question':'What is 2 + 3?','answer_kind':'integer','answer':'5','domain':'arithmetic','family':'addition'})+'\n')
        engine=self.engine({'evaluation':{'suite':str(suite),'max_tokens':64,'bootstrap_draws':100},
                            'training':{'recipe':{'candidate_server':{'binary':'native-serve','config':'native-config.json'}}}})
        references={name:{'url':'http://localhost:12345','model':name,'fingerprint':name+'-fingerprint'} for name in ('parent','candidate','original')}
        receipt={'references':references,'owners':[]}
        original=json.loads(canonical(engine.cfg))
        with (patch('sqwdreamer.lifecycle.prepare_evaluation',return_value=receipt),patch('sqwdreamer.lifecycle.close_evaluation') as cleanup,
              patch.object(HTTPBackend,'probe',return_value={'fixture':True}),patch.object(HTTPBackend,'generate',FakeBackend.generate)):
            result=evaluate(engine)
        self.assertEqual(result['pairs'][0]['parent'],1)
        self.assertEqual(result['pairs'][0]['candidate'],1)
        self.assertTrue(result['cold_reload_verified'])
        self.assertEqual(engine.cfg,original)
        self.assertEqual(cleanup.call_count,3)
        self.assertEqual(result['pairs'][0]['original'],1)
        self.assertEqual(engine.store.db.execute("SELECT count(*) FROM requests WHERE role='reviewer'").fetchone()[0],0)

    def test_strand_drift_requires_replication_and_keeps_pairs(self):
        rows=[]
        for strand in range(3):
            for generation,mean in [(0,0.2),(100,0.6)]:
                rows.append(dict(experiment='study',variant='model',condition='base',author='r',rubric='v1',dimension='technical',strand=strand,generation=generation,mean=mean))
        result=reporting.trajectory_drift(rows,100)[0]
        self.assertAlmostEqual(result['estimate'],0.4)
        self.assertEqual(result['strands'],3)
        self.assertIsNotNone(result['interval'])
        one=reporting.trajectory_drift(rows[:2],100)[0]
        self.assertIsNone(one['interval'])
        duplicate=reporting.trajectory_drift(rows+[rows[0]],100)[0]
        self.assertIsNone(duplicate['estimate'])

    def test_prior_config_snapshot_without_study(self):
        engine=self.engine()
        cfg=engine.cfg.copy();cfg.pop('study')
        with engine.store.db:
            engine.store.db.execute('UPDATE runs SET config=? WHERE id=?',(canonical(cfg),engine.rid))
        self.assertEqual(reporting.summarize(engine.store,engine.rid)['strand'],0)

    def test_archive_escapes_generated_html(self):
        engine=self.engine()
        engine.collect()
        ep=engine.store.episode(engine.rid,0)
        ep['question']['question']='<script>alert(1)</script>'
        engine.store.save_episode(engine.rid,0,ep)
        output=self.root/'archive'
        reporting.browse(engine.store,engine.rid,output)
        text=(output/'index.html').read_text()
        self.assertNotIn('<script>',text)
        self.assertIn('&lt;script&gt;',text)

    def test_annotations_missing_not_negative_and_rubrics_separate(self):
        engine=self.engine()
        engine.collect()
        for rubric in ('v1','v2'):
            reporting.annotate(engine.store,engine.rid,0,'reviewer',rubric,{'philosophical':1},'evidence')
        output=self.root/'report'
        reporting.report(engine.store,[engine.rid],output)
        rows=json.loads((output/'review-series.json').read_text())
        self.assertEqual(len(rows),2)
        self.assertTrue(all(r['annotated']==1 and r['total_episodes']==4 and r['mean']==1 for r in rows))

    def test_family_bootstrap(self):
        rows=[{'domain':'a','family':'same','candidate':1,'parent':0} for _ in range(4)]
        result=paired(rows,100)
        self.assertEqual(result['families'],1)
        self.assertEqual(result['gain'],1)
        self.assertIsNone(result['interval'])
        self.assertEqual(result['uncertainty_limit'],'fewer than two families')


if __name__=='__main__':unittest.main()
