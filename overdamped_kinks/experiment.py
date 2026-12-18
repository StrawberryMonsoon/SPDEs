"""A pair of independently seeded starts share a measurement cut and checkpoint."""
from dataclasses import asdict
import json
from pathlib import Path
from time import monotonic
from zipfile import BadZipFile
import numpy as np
import scipy

from settings import STARTS, TARGETS, VERSION, UNKNOWN_LIMIT, TAIL_LIMIT, LAGS, multiple
from simulation import Stream
from diagnostics import reduce_block, stability, assess
from storage import to_json


def block_file(folder, start, i):
    return Path(folder)/start/f"block_{i:05d}.npz"


def read_history(folder, count, c):
    groups = [[], []]
    for group, start in zip(groups, STARTS):
        for i in range(count):
            with np.load(block_file(folder,start,i), allow_pickle=False) as block:
                row = reduce_block(block,c)
            if row['index'] != i:
                raise ValueError("Block index mismatch")
            group.append(row)
    return groups


def save_checkpoint(budget, folder, streams, state):
    data = dict(state=to_json(state))
    for s in streams:
        data.update({s.start+'_'+k:v for k,v in s.snapshot().items()})
    budget.arrays(folder/f"checkpoint_{state['done']%2}.npz", **data)


def resume(folder, streams):
    candidates = []
    for path in folder.glob('checkpoint_*.npz'):
        try:
            with np.load(path, allow_pickle=False) as z:
                data = {k:z[k] for k in z.files}
            state = json.loads(str(data['state']))
            candidates.append((state['done'],state,data))
        except (ValueError, OSError, KeyError, BadZipFile, EOFError):
            print("Unreadable checkpoint",path)
    for _,state,data in sorted(candidates, key=lambda x:x[0], reverse=True):
        try:
            for s in streams:
                s.restore({k:data[s.start+'_'+k] for k in ('meta','phi','live')})
            return state
        except (ValueError, KeyError, AssertionError):
            print("Invalid checkpoint at block",state['done'])
    raise RuntimeError("No usable checkpoint. Preserve this folder and choose a new --root.")


def measured(history,cut):
    return [g[cut:] for g in history]


def decide(state, history, c, ref):
    """Update decisions only after a complete matched pair of blocks."""
    i = state['done']
    if state['cut'] is None:
        if c.demo:
            state.update(cut=i, status='measuring_demo')
            return
        w = state['window']
        if i>=2*w and i%w==0:
            check = stability(history,w,ref,c)
            state['warm_checks'].append(dict(time=i*c.block, **check))
            state['passes'] = state['passes']+1 if check['passed'] else 0
            if 'temporal_tail' in check['reasons']:
                state['window'] = min(2*w, multiple(c.max_window,c.block))
            if state['passes'] >= 2:
                state.update(cut=i,status='measuring')
                return
        if i >= multiple(c.max_warm,c.block):
            state.update(status='warm_limit', finished=True)
        return

    b = i-state['cut']
    at_limit = b>=multiple(c.max_measure,c.block)
    first = multiple(c.min_measure,c.block)
    if at_limit or (b>=first and (b-first)%multiple(c.check_every,c.block)==0):
        result = assess(measured(history,state['cut']),c,ref)
        state['analysis'] = result
        state['looks'].append(dict(time=b*c.block, issues=result['issues']))
        if c.demo:
            state.update(status='demo_only', finished=True)
        elif result['meets_planning_checks']:
            state.update(status='planning_targets_met', finished=True)
        elif at_limit:
            state.update(status='measurement_limit', finished=True)


def run_pair(c, budget, stop_after=None, quiet=False):
    c.validate()
    folder = budget.root/c.name
    folder.mkdir(parents=True,exist_ok=True)
    signature = dict(version=VERSION, config=asdict(c), targets=TARGETS, lags=list(LAGS),
                     tail=TAIL_LIMIT, unknown=UNKNOWN_LIMIT)
    manifest = folder/'config.json'
    if manifest.exists():
        if json.loads(manifest.read_text())['signature'] != signature:
            raise ValueError("This job's settings changed. Choose a separate --root.")
    elif any(p.suffix=='.npz' for p in folder.rglob('*')):
        raise ValueError("Missing config for an existing job. Choose a separate --root.")
    streams = [Stream(c,start) for start in STARTS]
    ref = streams[0].ref
    if not manifest.exists():
        budget.json(manifest, dict(signature=signature, reference=ref, numpy=np.__version__,
                                  scipy=scipy.__version__, grid_points=c.n,
                                  spatial_lags=streams[0].lags*c.dx, xi_sample=streams[0].xi_cell*c.dx))
    if list(folder.glob('checkpoint_*.npz')):
        state = resume(folder, streams)
    else:
        state = dict(done=0, cut=None, window=round(c.min_warm/(2*c.block)), passes=0,
                     status='warmup', finished=False, warm_checks=[], looks=[], analysis=None)
        save_checkpoint(budget,folder,streams,state)
    history = read_history(folder,state['done'],c)
    if not quiet:
        print(f"{c.name} | {state['status']} | restarting at t={state['done']*c.block:g}",flush=True)
    while not state['finished'] and (stop_after is None or state['done'] < stop_after):
        i = state['done']
        measuring = state['cut'] is not None
        if i%10==0:
            budget.refresh()
        begin = monotonic()
        for group,s in zip(history,streams):
            if not quiet:
                print(f"  {s.start} block {i+1}, t={(i+1)*c.block:g}",flush=True)
            payload = s.block(i, measuring, trace=(i==state['cut']))
            budget.arrays(block_file(folder,s.start,i),**payload)
            group.append(reduce_block(payload,c))
        state['done'] += 1
        decide(state,history,c,ref)
        # Commit both streams together. A replay replaces any uncommitted block.
        save_checkpoint(budget,folder,streams,state)
        budget.json(folder/'summary.json',state)
        if not quiet:
            print(f"  {state['status']} | {monotonic()-begin:.1f}s per pair | "
                  f"{budget.used/1e6:.1f} MB in results",flush=True)
    budget.json(folder/'summary.json',state)
    return folder,state,history
