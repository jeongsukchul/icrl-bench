from unittest import TestCase, main
from unittest.mock import patch
from tempfile import TemporaryDirectory
from pathlib import Path
import research_supervisor as r

class Recovery(TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        for k,v in [('ROOT',Path(tmp.name)),('D',Path(tmp.name)),('manifest',lambda i:{}),('paused',lambda *a:False),('log',lambda x:None)]:
            ctx=patch.object(r,k,v)
            ctx.start()
            self.addCleanup(ctx.stop)
        (r.ROOT/'chat').mkdir()
    def test_conditional_receipt_keeps_checker_callable(self):
        import json
        d=r.ROOT/'reports/E286'
        d.mkdir(parents=True)
        (r.ROOT/'ready.json').write_text('{}')
        (r.ROOT/'raw').mkdir()
        for i in range(5):
            (r.ROOT/f'raw/E286-{i}.npz').touch()
        (d/'check.json').write_text(json.dumps({'sha256':dict.fromkeys(range(5))}))
        with patch.object(r,'JOBS',{286:'',285:''}),patch.object(r,'wake'),patch.object(r,'ctl',return_value='active') as command:
            r.tick()
            self.assertEqual(command.call_count,2)
        self.assertEqual(json.loads((r.D/'watch.json').read_text())['states'],{'E286':'active','E285':'active'})
        self.assertIn('5/5',(r.D/'status.md').read_text())

    def test_conditional_progress_before_first_rollout(self):
        (r.ROOT/'ready.json').write_text('{}')
        (r.ROOT/'raw').mkdir()
        for i in range(6):
            (r.ROOT/f'raw/E287-{i}.npz').touch()
        with patch.object(r,'JOBS',{287:''}),patch.object(r,'wake'),patch.object(r,'ctl',return_value='active'):
            r.tick()
            self.assertNotIn('6/6',(r.D/'status.md').read_text())
            (r.ROOT/'raw/E287-new.npz').touch()
            r.tick()
            self.assertIn('7/30',(r.D/'status.md').read_text())

    def test_active_no_restart(self):
        for state in ('active','activating','deactivating','failed'):
            with patch.object(r,'ctl',return_value=state) as command:
                r.check(256,{},set(),{},100)
                self.assertEqual(command.call_count,1)
    def test_fit_counts_deduplicate_and_prefer_complete_archive(self):
        with TemporaryDirectory() as d:
            root=Path(d)
            (root/'logs').mkdir()
            (root/'raw').mkdir()
            (root/'logs/E316-78.log').write_text('ts 78 A 1.2\nts 78 A 2.3\nts 79 B 4\nts 78 C 0')
            (root/'raw/E316-79.npz').touch()
            self.assertEqual(r.fit_counts(root,'E316',[78,79,80],['A','B']),[1,2,0])
    def test_first_start_is_not_a_failure(self):
        memo={}
        with patch.object(r,'ctl',return_value='inactive'),patch.object(r,'log') as events:
            r.check(368,{},set(),memo,100)
            r.check(368,{},set(),memo,101)
        first,retry=[c.args[0] for c in events.call_args_list]
        self.assertIn('first start requested',first)
        self.assertNotIn('shutdown',first)
        self.assertIn('restart requested',retry)

    def test_recovery_bounded(self):
        memo={}
        with patch.object(r,'ctl',return_value='inactive') as command:
            for _ in range(5):r.check(256,{},set(),memo,100)
            self.assertEqual(sum(c.args[0]=='start' for c in command.call_args_list),3)
    def test_door_launcher_routes_exact_id(self):
        # Exercise the real shell argument expansion, without touching jobs or the chat ledger.
        import subprocess,shutil
        with TemporaryDirectory() as td:
            root=Path(td)
            launch=root/'research_job.sh'
            shutil.copy(r.REPO/'studies/families/research_job.sh',launch)
            (root/'logs').mkdir()
            (root/'env.sh').write_text('set -eu\np=$PWD; res=$PWD; repo=$PWD; PY=/bin/echo\n')
            for i in (256,258,260,286,287,289,290,291,292,294,295,296,297,298,300,301,302,303,304,305,306,307,308,309,310,311,312,313,314,315,316,317,318,319,320,321,322,323,324,325,326,327,328,329,330,331,332,333,334,335,336,337,338,339,340,341,342,343,344,345,346,347,348,349,350,351,352,353,354,355,356,357,358,359,360,361,362,363,364,365,366,367,368,369,370,371,372,373,374,375,376,377,378,379,380,381):
                s=subprocess.check_output(['bash',str(launch),str(i)],cwd=root,text=True)
                self.assertIn(f'enroll E{i} ',s)
                self.assertIn('pipeline',(root/f'logs/E{i}-pipeline.log').read_text())
    def test_technical_hold(self):
        note=r.ROOT/'reports/E354/TECHNICAL_HOLD.md'
        note.parent.mkdir(parents=True)
        with patch.object(r,'TECHNICAL_HOLDS',{354:r.hashlib.sha256(b'proof').hexdigest()}),patch.object(r,'ctl') as ctl:
            self.assertTrue(r.check(354,{},set(),{},100).startswith('error'))
            note.write_bytes(b'proof')
            self.assertEqual(r.check(354,{},set(),{},100),'technical hold')
            self.assertEqual(r.reason(['technical hold','reviewed']),'next research decision')
            self.assertFalse(r.reason(['technical hold','active']))
            self.assertTrue(r.check(354,{'E354':{}},set(),{},100).startswith('error'))
            with patch.object(r,'paused',return_value=True):
                self.assertEqual(r.check(354,{},set(),{},100),'paused')
            ctl.assert_not_called()
    def test_review_summary_distinguishes_held_work(self):
        states={'E354':'technical hold','E366':'reviewed'}
        self.assertEqual(r.review_summary(states),'review of registered items other than holds complete / existing technical hold kept E354')
        for state in ('review','error: failed after retries'):
            states['E366']=state
            self.assertTrue(r.review_summary(states).startswith('E366 '+state))
        states['E354']='error: conflicting technical hold'
        self.assertIn('E354 error',r.review_summary(states))
    def test_stop(self):
        with patch.object(r,'paused',return_value=True),patch.object(r,'ctl') as command:
            self.assertEqual(r.check(256,{},set(),{},100),'paused')
            command.assert_not_called()
    def test_ready_and_unreviewed(self):
        d=r.ROOT/'reports/E256'
        d.mkdir(parents=True)
        d.with_suffix('.md').touch()
        (d/'check.json').touch()
        with patch.object(r,'status',return_value='raw-data cross-check complete'),patch.object(r,'ctl') as command:
            self.assertEqual(r.check(256,{'E256':{}},set(),{},100),'review')
            self.assertEqual(r.check(256,{'E256':{}},{'E256'},{},100),'reviewed')
            command.assert_not_called()
    def test_review_handoff_cooldown(self):
        doc={'wake':{'event':'previous batch','time':9999}}
        state={'E294':'reviewed'}
        with patch.object(r,'bound',return_value='test'),patch.object(r.chat,'server_cli'),patch.object(r.chat,'enqueue',return_value={'state':'queued'}) as send:
            for now in (10000,10119):
                r.wake(r.reason(list(state.values())),state,now,doc)
            send.assert_not_called()
            for now in (10120,10121,11919):
                r.wake(r.reason(list(state.values())),state,now,doc)
            send.assert_called_once()
            with patch.object(r,'paused',return_value=True):
                r.wake(r.reason(list(state.values())),state,11920,doc)
            send.assert_called_once()
            r.wake(r.reason(list(state.values())),state,11921,doc)
            self.assertEqual(send.call_count,2)

    def test_idle_wake_once(self):
        state={'E256':'reviewed'}
        doc={}
        with patch.object(r,'bound',return_value='test'),patch.object(r.chat,'server_cli'),patch.object(r.chat,'enqueue',return_value={'state':'queued'}) as send:
            for t in (10000,10100,10490,10500,11000):
                r.wake(r.reason(list(state.values())),state,t,doc)
            send.assert_called_once()
        self.assertFalse(r.reason(['active','reviewed']))
        self.assertFalse(r.reason(['paused','reviewed']))
        self.assertEqual(r.reason(['review','active']),'synthesize new results')
if __name__=='__main__':main()
