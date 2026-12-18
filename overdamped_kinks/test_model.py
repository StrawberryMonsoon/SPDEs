import unittest
import numpy as np
from model import drift, energy, step, crossings, smooth, lattice_reference, continuum_reference
from tracker import Tracker

class Tests(unittest.TestCase):
    def test_force(self):
        rng=np.random.default_rng(42); x=rng.normal(size=32); h=.4; eps=1e-6
        for i in (0,12,31):
            e=np.zeros_like(x); e[i]=eps
            numerical=(energy(x+e,h)-energy(x-e,h))/(2*eps)
            self.assertAlmostEqual(numerical,-h*drift(x,h)[i],places=6)
    def test_fixed_points_and_energy(self):
        for a in (-1.,0.,1.):
            np.testing.assert_array_equal(drift(np.full(40,a),.4),0)
        x=np.random.default_rng(7).uniform(-1,1,80)
        for _ in range(20):
            y=x+.01*drift(x,.4)
            self.assertLessEqual(energy(y,.4),energy(x,.4))
            x=y
    def test_noise(self):
        h=.4; dt=.01; beta=6
        x=np.ones(200000)
        delta=step(x,h,dt,beta,np.random.default_rng(123))-x
        expected=2*dt/(beta*h)
        self.assertLess(abs(np.mean(delta)),4*np.sqrt(expected/len(x)))
        self.assertLess(abs(np.var(delta)/expected-1),.015)
        self.assertLess(abs(np.corrcoef(delta[:-1],delta[1:])[0,1]),.012)
    def test_smoothing_periodic(self):
        x=np.arange(30.)**2
        np.testing.assert_allclose(smooth(np.roll(x,4),.4,.8),np.roll(smooth(x,.4,.8),4))
    def test_recombination(self):
        u=-np.ones(32); tr=Tracker(u,1)
        v=u.copy(); v[8:12]=1
        ev=tr.advance(v,1)
        self.assertEqual([e["event"] for e in ev],["birth"])
        self.assertEqual(tr.population()["paired"],2)
        ev=tr.advance(u,2)
        self.assertEqual(ev[0]["kind"],"I"); self.assertEqual(len(tr.live),0)
    def test_wrap(self):
        n=40; x=np.arange(n); phi=np.sin(2*np.pi*(x-37.5)/n)
        tr=Tracker(phi,1)
        ident=next(q.id for q in tr.live.values() if q.sign==1)
        for k in range(1,6):
            ev=tr.advance(np.sin(2*np.pi*(x-37.5-k)/n),k)
            self.assertEqual(ev,[])
        self.assertAlmostEqual(tr.live[ident].unwrapped,42.5,places=6)
        self.assertAlmostEqual(tr.live[ident].x,2.5,places=6)
    def test_type_III_and_IV(self):
        u=-np.ones(40); tr=Tracker(u,1)
        v=u.copy(); v[5:10]=1; v[20:25]=1
        ev=tr.advance(v,1)
        self.assertEqual(len(ev),2)
        w=u.copy(); w[5:25]=1
        ev=tr.advance(w,2)
        self.assertEqual(ev[0]["kind"],"III"); self.assertEqual(tr.population()["survivor"],2)
        ev=tr.advance(u,3)
        self.assertEqual(ev[0]["kind"],"IV")
    def test_type_II(self):
        u=-np.ones(60); tr=Tracker(u,1)
        v=u.copy(); v[5:10]=1; v[20:25]=1
        tr.advance(v,1)
        w=u.copy(); w[5:25]=1
        tr.advance(w,2)
        w[35:40]=1
        tr.advance(w,3)
        y=u.copy(); y[5:40]=1
        ev=tr.advance(y,4)
        self.assertEqual(ev[0]["kind"],"II")
        self.assertEqual(tr.population()["survivor"],2)
    def test_ambiguity(self):
        u=np.ones(8); u[2]=-1
        tr=Tracker(u,1); v=np.ones(8); v[3]=-1
        ev=tr.advance(v,1)
        self.assertTrue(any(e["event"]=="unresolved" for e in ev))
        self.assertEqual(tr.population()["unknown"],2)
    def test_unknown_ancestry(self):
        u=-np.ones(20); u[5:10]=1
        tr=Tracker(u,1)
        self.assertEqual(tr.population()["unknown"],2)
        self.assertEqual(tr.advance(-np.ones(20),1)[0]["kind"],"unknown")
    def test_reference_refinement(self):
        a=lattice_reference(6,.4,.02); b=lattice_reference(6,.4,.01)
        np.testing.assert_allclose(a,b,rtol=1e-7)
        a=continuum_reference(6,.01); b=continuum_reference(6,.005)
        np.testing.assert_allclose(a,b,rtol=5e-4)

if __name__=="__main__": unittest.main(verbosity=2)
