"""Regression tests with temporary outputs. Run python -m unittest -v."""
import io
import json
import tempfile
from dataclasses import replace
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch
import numpy as np

from settings import Config, STARTS, LAGS, jobs, demo_config
from storage import POP, Budget, estimate, to_json
from model import step, evolve
from simulation import Displacements, Stream
from experiment import run_pair, decide
from diagnostics import interval, e_time, assess, stability
from validation import sensitivity


def tiny():
    return replace(demo_config(),length=64.,block=5.,min_warm=5.,max_warm=5.,
                   min_measure=15.,max_measure=15.,check_every=5.,max_window=5.)


class PhysicsAndPlan(TestCase):
    def test_plan(self):
        self.assertEqual(len(jobs('all')),5)
        self.assertEqual({c.n for c in jobs('main')},{25600})
        self.assertEqual({c.length for c in jobs('size')},{5120.,10240.,20480.})
        self.assertEqual({c.beta for c in jobs('size')},{7.})
        self.assertEqual(POP.itemsize,40)
        self.assertEqual(estimate(Config())[0],256000000)
        self.assertLess(sum(estimate(c)[1] for c in jobs('all')),5e9)
        with self.assertRaises(ValueError):
            replace(Config(),track=.037).validate()
        with self.assertRaises(ValueError):
            replace(Config(),dt=.1).validate()

    def test_stencil_matches_euler(self):
        rng = np.random.default_rng(4523)
        for h in (.25,.4):
            initial = rng.normal(size=109)
            for beta in (6.,6.5,7.):
                x, y = initial.copy(), initial.copy()
                r = np.random.default_rng(28)
                for _ in range(13):
                    x = step(x,h,.01,beta,r)
                z = np.random.default_rng(28).standard_normal((13,len(y)))
                evolve(y,z,h,.01,beta)
                np.testing.assert_allclose(x,y,atol=1e-13,rtol=1e-13)

    def test_unwrapped_msd(self):
        d = Displacements()
        for i in range(100):
            d.add({2:57+.5*i,3:20-.5*i})
        np.testing.assert_array_equal(d.count,2*(100-np.array(LAGS)))
        np.testing.assert_allclose(d.ssq/d.count,(np.array(LAGS)*.5)**2)

    def test_track_break(self):
        d = Displacements()
        for i in range(4):
            d.add({6 if i<2 else 7:float(i)})
        self.assertEqual(d.count[0],2)
        self.assertEqual(d.count[1],0)

    def test_accounting_and_cap(self):
        s = Stream(demo_config(),'mixed')
        with patch('simulation.MAX_TRACK_ROWS',8):
            out = s.block(0,True,True)
        m = json.loads(out['meta'])
        self.assertTrue(m['trace_capped'])
        self.assertEqual(len(out['trace']),8)
        p = out['population']
        self.assertTrue(np.all(p['N']%2==0))
        np.testing.assert_array_equal(p['N'],p['P']+p['S']+p['U'])
        e = m['events']
        self.assertEqual(m['N1']-m['N0'],2*(e['birth']-e['death'])+e['unresolved_delta'])
        self.assertEqual(2*e['death'],out['lifetimes'].sum()+e['left_censored'])
        np.testing.assert_allclose(p['t'],np.arange(1,401)*.1)

    def test_identity_and_rng_restore(self):
        s = Stream(demo_config(),'mixed')
        s.block(0,False)
        a = io.BytesIO()
        np.savez(a,**s.snapshot())
        other = Stream(s.c,'mixed')
        a.seek(0)
        with np.load(a,allow_pickle=False) as z:
            other.restore(z)
        baseline = s.block(1,True,True)
        recovered = other.block(1,True,True)
        for k in baseline:
            np.testing.assert_array_equal(baseline[k],recovered[k])


class StorageAndDiagnostics(TestCase):
    def test_budget_atomic(self):
        with tempfile.TemporaryDirectory() as d:
            b = Budget(d,.0001)
            out = Path(d)/'state'
            b.write(out,b'ok')
            with self.assertRaises(OSError):
                b.write(out,b'X'*100001)
            self.assertEqual(out.read_bytes(),b'ok')
            with self.assertRaises(ValueError):
                b.write(Path(d).parent/'escape',b'no')
            with patch('storage.shutil.disk_usage') as disk:
                disk.return_value.free = 0
                with self.assertRaises(OSError):
                    b.write(out,b'change')
            self.assertEqual(out.read_bytes(),b'ok')

    def test_replay_and_rotating_fallback(self):
        with tempfile.TemporaryDirectory() as d:
            a,b = [Budget(Path(d)/name, .01) for name in ('original','replay')]
            c = tiny()
            p, expected, _ = run_pair(c,a,quiet=True)
            q, state, _ = run_pair(c,b,stop_after=3,quiet=True)
            self.assertFalse(state['finished'])
            (q/'checkpoint_1.npz').write_bytes(b'corruption')
            with patch('builtins.print') as diagnostic:
                q, actual, _ = run_pair(c,b,quiet=True)
                self.assertIn('Unreadable checkpoint',str(diagnostic.call_args))
            self.assertEqual(to_json(expected),to_json(actual))
            self.assertEqual(actual['status'],'demo_only')
            for start in STARTS:
                for source in (p/start).glob('block*.npz'):
                    with np.load(source) as x, np.load(q/start/source.name) as y:
                        for key in x.files:
                            np.testing.assert_array_equal(x[key],y[key])
            self.assertEqual(len(list(q.glob('checkpoint*'))),2)
            self.assertFalse(list(q.rglob('*trajectories*')))
            with self.assertRaises(ValueError):
                run_pair(replace(c,max_measure=20.),b,quiet=True)

    def test_same_path_controls(self):
        with tempfile.TemporaryDirectory() as d:
            rows = sensitivity(Budget(d,.01),duration=2.,length=128.)
            self.assertEqual(len(rows),9)
            self.assertTrue(all(r['reached_4']<=r['reached_2']<=r['raw_births'] for r in rows))

    def test_interval_guards(self):
        self.assertIsNone(interval(.3,[],.02)['half_width'])
        self.assertIsNone(interval(.3,[.3]*8,.02)['half_width'])
        self.assertTrue(interval(.3,[.299,.301]*8,.02,True)['meets_target'])
        self.assertFalse(interval(.3,[.05,.55]*8,.02,True)['meets_target'])
        self.assertAlmostEqual(e_time(np.exp(-np.arange(80)/8)),8)
        self.assertIsNone(e_time(np.ones(20)))

    def test_actual_measurement_limit(self):
        c = replace(Config(),length=128.,block=80.,min_warm=640.,max_warm=960.,
                    min_measure=640.,max_measure=640.,check_every=80.,max_window=320.)
        c.validate()
        with tempfile.TemporaryDirectory() as d:
            with patch('experiment.stability', return_value=dict(passed=True,reasons=[])):
                p, state, h = run_pair(c,Budget(d,.02),quiet=True)
            self.assertEqual(state['status'],'measurement_limit')
            self.assertEqual(state['cut'],12)
            self.assertEqual(len(h[0]),20)
            self.assertTrue(all(not r['measuring'] for r in h[0][:12]))
            self.assertTrue(all(r['measuring'] for r in h[0][12:]))
            self.assertEqual(state['analysis']['duration_per_start'],640.)
            with np.load(p/'ordered'/'block_00011.npz') as block:
                self.assertEqual(len(block['population']),0)

    def test_two_pass_warmup_and_tail(self):
        c=Config()
        rng = np.random.default_rng(83)
        h = [[dict(N=50, phi=0., phi2=.84, C_xi=.3,
                   probe=rng.normal(size=1024),spatial=np.ones(40)) for _ in range(30)] for _ in STARTS]
        ref = dict(phi2=.84)
        st = dict(cut=None, done=20, passes=0,window=10,warm_checks=[])
        decide(st,[g[:20] for g in h],c,ref)
        self.assertEqual(st['passes'],1)
        self.assertIsNone(st['cut'])
        st['done']=30
        decide(st,h,c,ref)
        self.assertEqual(st['cut'],30)
        for r in h[0]:
            r['probe'] = np.ones(1024)
        st.update(cut=None,passes=1)
        decide(st,h,c,ref)
        self.assertEqual(st['window'],20)
        self.assertEqual(st['passes'],0)
        st['done']=240
        decide(st,h,c,ref)
        self.assertEqual(st['status'],'warm_limit')

    def test_synthetic_batches(self):
        rng = np.random.default_rng(173)
        groups = [[],[]]
        for g in groups:
            for i in range(80):
                n = rng.poisson(100.,size=1000)
                p = rng.binomial(n,.6)
                count = np.full(len(LAGS),1000,dtype=int)
                g.append(dict(index=i,phi=0.,phi2=.84,C_xi=.3,spatial=np.ones(80),
                              probe=rng.normal(size=1024), N=n.mean(),P=p.mean(),S=(n-p).mean(),U=0.,
                              series=np.column_stack([n,p,n-p]),msd_count=count,
                              msd_ssq=count*np.array(LAGS)*(.4+rng.normal(0,.001)),
                              events=dict(birth=int(rng.poisson(300.))),deaths=dict(I=200)))
        out = assess(groups,Config(),dict(phi2=.84))
        self.assertGreaterEqual(out['batches'],8)
        self.assertAlmostEqual(out['precision']['D']['estimate'],.2,places=3)
        self.assertAlmostEqual(out['precision']['paired']['estimate'],.6,places=3)
        self.assertTrue(out['meets_planning_checks'])
        for r in groups[1]:
            r['U']=4
            r['S']-=4
        self.assertIn('unknown_ancestry',assess(groups,Config(),dict(phi2=.84))['issues'])

    def test_partial_and_completed_reports(self):
        from report import report, compare
        with tempfile.TemporaryDirectory() as d:
            budget = Budget(d,.01)
            c = tiny()
            p, state, h = run_pair(c,budget,stop_after=1,quiet=True)
            report(c,p,state,h,budget)
            self.assertTrue((p/'comparison.png').exists())
            self.assertFalse((p/'spacetime.png').exists())
            p, state, h = run_pair(c,budget,quiet=True)
            report(c,p,state,h,budget)
            compare([c],budget,'demo')
            self.assertTrue((budget.root/'demo_study.csv').exists())
            for name in ('msd.csv','lifetimes.csv','spacetime.png','dynamics.png','blocks.csv'):
                self.assertGreater((p/name).stat().st_size,0)
