"""Track zero contours of the periodically smoothed field.

Each time-space cell connects its sign-changing edges. A two-edge cell
has a unique connection. Four-edge cells are ambiguous: do NOT choose
an arbitrary pairing. Flag the entire connected component unresolved.
"""
from dataclasses import dataclass
import numpy as np
from model import crossings


@dataclass
class Track:
    id: int
    sign: int
    x: float
    unwrapped: float
    birth: float
    partner: int | None = None
    ancestry: str = "unknown"


class Tracker:
    def __init__(self, phi, h, time=0.0):
        self.h = h
        self.L = len(phi)*h
        self.prev = phi.copy()
        self.time = time
        self.live = {}
        self.next_id = 0
        self.events = []
        self.by_cell = {}
        for i, (x,sign) in crossings(phi,h).items():
            self.by_cell[i] = self._new(x, sign, time)
        self.check()

    def _new(self, x, sign, t, ancestry="unknown"):
        q = Track(self.next_id, sign, x, x, t, None, ancestry)
        self.next_id += 1
        self.live[q.id] = q
        return q.id

    def check(self):
        assert len(self.by_cell) == len(self.live)
        assert len(set(self.by_cell.values())) == len(self.live)
        assert set(self.by_cell.values()) == set(self.live)
        assert sum(q.sign for q in self.live.values()) == 0
        for q in self.live.values():
            if q.ancestry == "paired":
                p = self.live[q.partner]
                assert p.partner == q.id and p.ancestry == "paired" and p.sign == -q.sign

    def advance(self, phi, t):
        assert t > self.time and len(phi) == len(self.prev)
        if not np.isfinite(phi).all():
            raise FloatingPointError("nonfinite field")
        n = len(phi)
        old = self.by_cell
        new = crossings(phi,self.h)
        vertical = set(np.flatnonzero((self.prev >= 0) != (phi >= 0)).tolist())
        cells = set(old) | set(new) | vertical | {(i-1)%n for i in vertical}
        g = {}
        ambiguous = set()
        # Node types: 0 = previous spatial crossing, 1 = new crossing,
        # 2 = sign change at a fixed grid site through the time interval.
        for i in cells:
            j = (i+1)%n
            nodes = []
            if i in old: nodes.append((0,i))
            if i in new: nodes.append((1,i))
            if i in vertical: nodes.append((2,i))
            if j in vertical: nodes.append((2,j))
            assert len(nodes) in (0,2,4)
            if len(nodes)==4:
                ambiguous.update(nodes)
            for a in nodes:
                g.setdefault(a,set()).update(b for b in nodes if b != a)

        next_cells = {}
        seen = set()
        events = []
        to_remove = {}
        # Snapshot ancestry so simultaneous collision categories are evaluated
        # at the previous frame, not in arbitrary traversal order.
        before = {i:(q.ancestry,q.partner) for i,q in self.live.items()}
        for start in sorted(g):
            if start in seen: continue
            stack = [start]
            component = set()
            while stack:
                a = stack.pop()
                if a in component: continue
                component.add(a); stack.extend(g[a]-component)
            seen.update(component)
            a = sorted(i for side,i in component if side==0)
            b = sorted(i for side,i in component if side==1)
            ids = [old[i] for i in a]
            bad = bool(component & ambiguous)
            if not bad and len(a)==len(b)==1:
                q = self.live[ids[0]]
                x,sign = new[b[0]]
                if q.sign == sign:
                    dx = (x-q.x+self.L/2)%self.L-self.L/2
                    q.x = x; q.unwrapped += dx
                    next_cells[b[0]]=q.id
                    continue
                bad = True
            if not bad and len(a)==0 and len(b)==2 and new[b[0]][1] != new[b[1]][1]:
                born = [self._new(*new[i], t, "paired") for i in b]
                self.live[born[0]].partner = born[1]
                self.live[born[1]].partner = born[0]
                next_cells.update(zip(b,born))
                x0,x1 = (new[i][0] for i in b)
                sep = abs((x1-x0+self.L/2)%self.L-self.L/2)
                events.append(dict(t0=self.time,t1=t,event="birth",kind="",old_ids=[],new_ids=born,separation=sep))
                continue
            if not bad and len(a)==2 and len(b)==0 and self.live[ids[0]].sign != self.live[ids[1]].sign:
                s0,p0=before[ids[0]]; s1,p1=before[ids[1]]
                if "unknown" in (s0,s1): kind="unknown"
                elif p0==ids[1] and p1==ids[0]: kind="I"
                elif s0==s1=="paired": kind="III"
                elif s0==s1=="survivor": kind="IV"
                else: kind="II"
                to_remove.update({i:"confirmed" for i in ids})
                x0,x1=(self.live[i].x for i in ids)
                sep=abs((x1-x0+self.L/2)%self.L-self.L/2)
                events.append(dict(t0=self.time,t1=t,event="death",kind=kind,old_ids=ids,new_ids=[],separation=sep))
                continue
            # Closed loops with no sampled crossings and checkerboard ambiguity
            # cannot be interpreted reliably; do not fabricate a history.
            to_remove.update({i:"unresolved" for i in ids})
            born=[self._new(*new[i],t) for i in b]
            next_cells.update(zip(b,born))
            events.append(dict(t0=self.time,t1=t,event="unresolved",kind="checkerboard" if bad else "complex",
                               old_ids=ids,new_ids=born,separation=None))

        for i,reason in to_remove.items():
            q=self.live[i]
            if q.ancestry=="paired" and q.partner not in to_remove:
                p=self.live[q.partner]
                p.ancestry="survivor" if reason=="confirmed" else "unknown"
        for i in to_remove:
            del self.live[i]
        self.by_cell=next_cells
        self.prev=phi.copy()
        self.time=t
        self.check()
        assert len(new)==len(old)+sum(len(e["new_ids"])-len(e["old_ids"]) for e in events)
        return events

    def population(self):
        counts={k:0 for k in ("paired","survivor","unknown")}
        for q in self.live.values():
            counts[q.ancestry]+=1
        return counts
