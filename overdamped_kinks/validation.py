"""Compare detectors on a shared field. These are short sensitivity tests."""
from collections import Counter
from dataclasses import replace
import numpy as np
from model import evolve, smooth
from settings import Config, multiple
from simulation import Stream
from tracker import Tracker


def sensitivity(budget, duration=400., length=1024.):
    c = replace(Config(),length=length).validate()
    # Use the mixed initial field and the original pilot's seed.
    phi = Stream(c, 'mixed').phi
    rng = np.random.default_rng(c.seed)
    cadences = (.05, .1, .2)
    sigmas = (.8, 1., 1.2)
    base = min(cadences)
    stride = multiple(base,c.dt)
    trackers = {(s,d):Tracker(smooth(phi,c.dx,s), c.dx)
                for s in sigmas for d in cadences}
    totals = {k:Counter() for k in trackers}
    # Maintain only living candidate pairs. Count a separation crossing just once.
    flags = {k:{} for k in trackers}
    noise = np.empty((stride,c.n))
    for i in range(1,multiple(duration,base)+1):
        rng.standard_normal(out=noise)
        evolve(phi,noise,c.dx,c.dt,c.beta)
        for sigma in sigmas:
            field = smooth(phi,c.dx,sigma)
            for dt in cadences:
                if i%multiple(dt,base):
                    continue
                key = sigma,dt
                tr, a = trackers[key], totals[key]
                for e in tr.advance(field,i*base):
                    a[e['event']] += 1
                counts = tr.population()
                a['frames'] += 1
                a['walls'] += len(tr.live)
                a.update(counts)
                seen = {}
                for q in tr.live.values():
                    if q.ancestry!='paired' or q.id>q.partner:
                        continue
                    p = tr.live[q.partner]
                    d = abs((q.x-p.x+length/2)%length-length/2)
                    last = flags[key].get(q.id,0.)
                    for threshold in (2,4):
                        if last < threshold <= d:
                            a[f'reach_{threshold}'] += 1
                    seen[q.id] = max(last,d)
                flags[key] = seen
    rows = []
    for (sigma,dt),a in sorted(totals.items()):
        rows.append(dict(sigma=sigma, track=dt,
                         mean_walls=a['walls']/a['frames'],
                         unknown_fraction=a['unknown']/a['walls'] if a['walls'] else None,
                         raw_births=a['birth'], raw_deaths=a['death'],
                         reached_2=a['reach_2'], reached_4=a['reach_4'],
                         unresolved=a['unresolved']))
    budget.json(budget.root/'sensitivity.json',dict(
        beta=c.beta, length=length, seed=c.seed, dx=c.dx, dt=c.dt,
        duration=duration, mixed_start=True, pilot_only=True, rows=rows))
    return rows
