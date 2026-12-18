"""One start at a time. The process retains the field, live IDs and short MSD history."""
from collections import deque
from functools import lru_cache
import json
import numpy as np

from model import smooth, evolve, lattice_reference, continuum_reference
from settings import LAGS, MAX_TRACK_ROWS, PLOT_TIME, STARTS, multiple
from storage import LIVE, POP, TRACE, to_json
from tracker import Tracker, Track

DEATHS = ('I', 'II', 'III', 'IV', 'unknown')
LIFE_BINS = np.array([0., .1, .2, .5, 1., 2., 5., 10., 20., 50., 100.,
                      200., 500., 1000., 2000., 5000., 10000., np.inf])


@lru_cache(None)
def reference(beta, dx):
    p, xi = lattice_reference(beta, dx)
    pc, xc = continuum_reference(beta)
    return dict(phi2=p, xi=xi, continuum_phi2=pc, continuum_xi=xc)


def spatial_lags(c):
    return np.unique(np.rint(np.linspace(0, min(400/c.dx, c.n//2), 201)).astype(int))


class Displacements:
    """Average squared unwrapped displacements at fixed lags within one block."""
    def __init__(self):
        self.history = deque(maxlen=max(LAGS))
        self.ssq = np.zeros(len(LAGS))
        self.count = np.zeros(len(LAGS), dtype=np.int64)

    def add(self, positions):
        # Only continuous tracks share an ID. An unresolved contour gets a new ID.
        for j, lag in enumerate(LAGS):
            if len(self.history) < lag:
                continue
            past = self.history[-lag]
            common = positions.keys() & past.keys()
            self.count[j] += len(common)
            self.ssq[j] += sum((positions[k]-past[k])**2 for k in common)
        self.history.append(positions)


class Stream:
    def __init__(self, c, start):
        self.c, self.start = c, start
        self.rng = np.random.default_rng(np.random.SeedSequence(
            [c.seed, int(round(1000*c.beta)), c.n, int(round(1e8*c.dt)), STARTS.index(start)]))
        self.ref = reference(c.beta, c.dx)
        self.xi_cell = max(1, min(round(self.ref['xi']/c.dx), c.n//2))
        self.lags = spatial_lags(c)
        self.sites = np.linspace(0, c.n, min(c.n, 1024), endpoint=False, dtype=int)
        if start == 'ordered':
            self.phi = np.ones(c.n)
        else:
            pairs = max(1, round(c.length/(4*self.ref['xi'])))
            x = c.dx*np.arange(c.n)
            self.phi = np.tanh(5*np.sin(2*np.pi*pairs*(x+.123)/c.length))
        self.tr = Tracker(smooth(self.phi, c.dx, c.sigma), c.dx)

    def snapshot(self):
        tr = self.tr
        live = np.empty(len(tr.live), dtype=LIVE)
        # Preserve insertion order, including tracks which wrapped the ring.
        cell_of = {key:cell for cell,key in tr.by_cell.items()}
        for j, (key, q) in enumerate(tr.live.items()):
            cell = cell_of[key]
            live[j] = (cell, key, q.sign, q.x, q.unwrapped, q.birth,
                       -1 if q.partner is None else q.partner, q.ancestry)
        return dict(phi=self.phi, live=live, meta=to_json(dict(
            time=tr.time, next_id=tr.next_id, rng=self.rng.bit_generator.state)))

    def restore(self, data):
        meta = json.loads(str(data['meta']))
        self.rng.bit_generator.state = meta['rng']
        self.phi = data['phi'].copy()
        self.tr = Tracker(smooth(self.phi, self.c.dx, self.c.sigma), self.c.dx, meta['time'])
        tr = self.tr
        cells = set(tr.by_cell)
        tr.next_id = meta['next_id']
        tr.by_cell.clear()
        tr.live.clear()
        for cell, k, sign, x, ux, birth, partner, state in data['live'].tolist():
            tr.by_cell[cell] = k
            tr.live[k] = Track(k, sign, x, ux, birth, None if partner < 0 else partner, state)
        if cells != set(tr.by_cell):
            raise ValueError("Checkpoint field and stored crossings disagree")
        tr.check()

    def block(self, index, measuring, trace=False):
        c, tr, phi = self.c, self.tr, self.phi
        origin = index*c.frames
        if abs(tr.time - origin*c.track) > 1e-7:
            raise ValueError("Checkpoint time mismatch")
        integer = multiple(1., c.track)
        noise = np.empty((c.stride, c.n))
        pop = np.empty(c.frames, dtype=POP)
        paths = []
        truncated = False
        curve = np.zeros(len(self.lags))
        samples = 0
        spatial_every = max(1, c.frames//20)
        trend = 0.
        events = dict(birth=0, death=0, unresolved=0, unresolved_delta=0,
                      lost_ids=0, left_censored=0)
        deaths = {k:0 for k in DEATHS}
        lifetimes = np.zeros(len(LIFE_BINS)-1, dtype=np.int64)
        initial = len(tr.live)
        msd = Displacements()
        for j in range(c.frames):
            t = (origin+j+1)*c.track
            self.rng.standard_normal(out=noise)
            evolve(phi, noise, c.dx, c.dt, c.beta)
            previous = tr.live.copy()
            for e in tr.advance(smooth(phi, c.dx, c.sigma), t):
                events[e['event']] += 1
                if e['event'] == 'death':
                    deaths[e['kind']] += 1
                    for key in e['old_ids']:
                        q = previous[key]
                        if q.partner is None:
                            events['left_censored'] += 1
                            continue
                        life = (origin+j+1-round(q.birth/c.track))*c.track
                        lifetimes[np.searchsorted(LIFE_BINS, life, side='right')-1] += 1
                elif e['event'] == 'unresolved':
                    events['unresolved_delta'] += len(e['new_ids'])-len(e['old_ids'])
                    events['lost_ids'] += len(e['old_ids'])
            counts = tr.population()
            x = self.xi_cell
            cov = (np.sum(phi[:-x]*phi[x:])+np.sum(phi[-x:]*phi[:x]))/c.n
            pop[j] = (t, len(tr.live), counts['paired'], counts['survivor'],
                      counts['unknown'], np.mean(phi*phi), cov)
            trend += phi.mean()
            if (j+1) % spatial_every == 0:
                spec = np.fft.rfft(phi)
                curve += np.fft.irfft(abs(spec)**2, n=c.n)[self.lags]/c.n
                samples += 1
            if measuring and (j+1) % integer == 0:
                msd.add({q.id:q.unwrapped for q in tr.live.values()})
            if trace and (j+1)*c.track <= PLOT_TIME:
                for q in tr.live.values():
                    if len(paths) >= MAX_TRACK_ROWS:
                        truncated = True
                        break
                    paths.append((t, q.id, q.sign, q.x, q.unwrapped,
                                  -1 if q.partner is None else q.partner, q.ancestry[0]))
        delta = 2*(events['birth']-events['death']) + events['unresolved_delta']
        if initial + delta != len(tr.live) or sum(deaths.values()) != events['death']:
            raise RuntimeError("Wall or event accounting failed")
        if not np.isfinite(phi).all() or not np.isfinite(pop['phi2']).all():
            raise FloatingPointError("Nonfinite field or moment")
        meta = dict(index=index, t_end=tr.time, measuring=measuring,
                    N0=initial, N1=len(tr.live), events=events, deaths=deaths,
                    phi=trend/c.frames, trace_capped=truncated,
                    **{k:float(pop[k].mean()) for k in POP.names[1:]})
        return dict(meta=to_json(meta), spatial=curve/samples, probe=phi[self.sites].copy(),
                    msd_ssq=msd.ssq, msd_count=msd.count, lifetimes=lifetimes,
                    trace=np.array(paths, dtype=TRACE), population=pop if measuring else pop[:0])
