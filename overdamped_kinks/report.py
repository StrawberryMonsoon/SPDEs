"""All summaries are regenerated from the committed blocks, without new simulation."""
import csv
from io import BytesIO, StringIO
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

from diagnostics import acf, field_acf, diffusion
from experiment import block_file, measured
from settings import STARTS, TARGETS, SIZES
from simulation import reference, spatial_lags, LIFE_BINS, DEATHS

COLORS = ('#086494','#c05a24')


def save_plot(fig, path, budget):
    data = BytesIO()
    try:
        fig.savefig(data, format='png', dpi=145, bbox_inches='tight')
        budget.write(path,data.getvalue())
    finally:
        plt.close(fig)


def table(rows,path,budget):
    if not rows:
        return
    f = StringIO()
    writer = csv.DictWriter(f,fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    budget.write(path,f.getvalue().encode())


def condition(c,state):
    return f"β = {c.beta:g}    L = {c.length:g}    h = {c.dx:g}    Δt = {c.dt:g}    |    {state['status'].replace('_',' ')}"


def report(c,folder,state,history,budget):
    ref = reference(c.beta,c.dx)
    blocks = []
    for start,group in zip(STARTS,history):
        for r in group:
            blocks.append(dict(start=start, phase='measurement' if r['measuring'] else 'warmup',
                               t_end=r['t_end'], density=r['N']/(2*c.length),
                               paired_density=r['P']/(2*c.length), survivor_density=r['S']/(2*c.length),
                               unknown_density=r['U']/(2*c.length), field_mean=r['phi'],
                               phi2=r['phi2'], C_xi=r['C_xi'], **r['events'],
                               **{'death_'+k:r['deaths'][k] for k in DEATHS}))
    table(blocks,folder/'blocks.csv',budget)
    groups = measured(history,state['cut']) if state['cut'] is not None else [[],[]]
    use = groups if groups[0] else history
    fig,axes = plt.subplots(2,2,figsize=(11,6),layout='constrained')
    fig.suptitle(condition(c,state))
    days,mm,space,tmp = axes.flat
    for name,color,h,g in zip(STARTS,COLORS,history,use):
        times = [r['t_end'] for r in h]
        days.plot(times,[r['N']/(2*c.length) for r in h],'.-',ms=3,label=name,color=color)
        mm.plot(times,[r['phi2'] for r in h],'.-',ms=3,color=color)
        space.plot(spatial_lags(c)*c.dx,np.mean([r['spatial'] for r in g],axis=0),color=color)
        curve = field_acf(g,len(g)//2)
        tmp.plot(np.arange(len(curve))*c.block,curve,'.-',ms=4,color=color)
    for ax in (days,mm):
        if state['cut'] is not None:
            ax.axvline(state['cut']*c.block,ls=':',color='0.35',lw=1)
    days.set(xlabel='Time',ylabel='Walls / (2L)')
    days.legend()
    mm.axhline(ref['phi2'],ls='--',lw=1,color='0.35',label='Lattice benchmark')
    mm.set(xlabel='Time',ylabel='Mean squared field')
    mm.legend()
    space.set(xlabel='Separation',ylabel='Spatial correlation')
    tmp.axhline(0,color='0.35',lw=.8)
    tmp.set(xlabel='Lag',ylabel='Normalized field overlap')
    save_plot(fig,folder/'comparison.png',budget)
    if not groups[0]:
        return
    fig,axes = plt.subplots(2,2,figsize=(11,6.5),layout='constrained')
    fig.suptitle(condition(c,state)+'    |    Observed contours')
    for group,start,ax in zip(groups,STARTS,axes[0]):
        for k,label,col in zip('PSU',('paired','survivor','unknown'),(*COLORS,'#707070')):
            ax.plot([r['t_end'] for r in group],[r[k]/(2*c.length) for r in group],
                    '.-',ms=3,color=col,label=label)
        ax.set(title=start.capitalize()+' start',xlabel='Time',ylabel='Density per species')
        ax.legend(fontsize=8)
    d = diffusion(groups[0]+groups[1])
    lags = np.asarray(d['lags'])
    axes[1,0].plot(lags,d['msd'],'o-',color=COLORS[0],label='Conditional MSD')
    if d['D'] is not None:
        idx = lags>=4
        line = np.polyfit(lags[idx],np.array(d['msd'])[idx].astype(float),1)
        axes[1,0].plot(lags[idx],np.polyval(line,lags[idx]),'--',color=COLORS[1],label='Slope fit')
    axes[1,0].set(xlabel='Lag',ylabel='Mean squared displacement')
    axes[1,0].legend()
    for j,label,col in zip(range(3),('total','paired','survivor'),('#707070',*COLORS)):
        curves = [acf(np.vstack([r['series'] for r in group])[:,j]) for group in groups]
        if all(map(len,curves)):
            a = np.mean(curves,axis=0)
            end = min(len(a),20001)
            axes[1,1].plot(np.arange(1,end+1),a[:end],label=label,color=col)
    axes[1,1].set(xscale='log',xlabel='1 + lag',ylabel='Population autocorrelation')
    axes[1,1].axhline(np.exp(-1),ls=':',lw=1,color='0.25')
    if axes[1,1].lines[1:]:
        axes[1,1].legend()
    save_plot(fig,folder/'dynamics.png',budget)
    fig,axes = plt.subplots(2,1,figsize=(11,6.5),layout='constrained')
    fig.suptitle(condition(c,state)+'\nKinks in blue and antikinks in orange')
    for start,ax in zip(STARTS,axes):
        with np.load(block_file(folder,start,state['cut']),allow_pickle=False) as z:
            trace = z['trace']
            meta = json.loads(str(z['meta']))
        tracks = {}
        for q in trace:
            tracks.setdefault((q['id'],q['sign']),[]).append((q['x'],q['t']))
        for sign,col in zip((1,-1),COLORS):
            segments = []
            for (_,s),points in tracks.items():
                if s==sign:
                    path = np.asarray(points)
                    segments.extend(np.split(path,np.flatnonzero(abs(np.diff(path[:,0]))>c.length/2)+1))
            if segments:
                ax.add_collection(LineCollection(segments,colors=col,linewidths=.85))
        ax.autoscale_view()
        ax.set(xlim=(0,c.length),xlabel='Position',ylabel='Time',
               title=start.capitalize()+' start'+(' (row cap reached)' if meta['trace_capped'] else ''))
    save_plot(fig,folder/'spacetime.png',budget)
    counts = np.sum([r['lifetimes'] for r in groups[0]+groups[1]],axis=0)
    table([dict(low=lo, high=hi, observed_deaths=n)
           for lo,hi,n in zip(LIFE_BINS[:-1],LIFE_BINS[1:],counts)],folder/'lifetimes.csv',budget)
    table([dict(lag=l,count=n,msd=v) for l,n,v in zip(lags,d['count'],d['msd'])],
          folder/'msd.csv',budget)


def compare(jobs, budget, study='all'):
    """Include only requested, matching configurations. Never pool different sizes."""
    rows = []
    for c in jobs:
        file = budget.root/c.name/'summary.json'
        if not file.exists():
            continue
        state = json.loads(file.read_text())
        a = state['analysis']
        for k in TARGETS:
            v = a['precision'][k] if a else {}
            rows.append(dict(job=c.name,beta=c.beta,length=c.length,dx=c.dx,dt=c.dt,
                             status=state['status'],metric=k,estimate=v.get('estimate'),
                             half_width_95=v.get('half_width'),target=TARGETS[k],
                             meets_target=v.get('meets_target'),measurement_time=a['duration_per_start'] if a else 0))
    table(rows,budget.root/f'{study}_study.csv',budget)
    size_rows = []
    for small,big in zip(SIZES,SIZES[1:]):
        for k,tol in TARGETS.items():
            pair = [next((r for r in rows if r['length']==size and r['beta']==7
                         and r['metric']==k),None) for size in (small,big)]
            if None in pair:
                continue
            a,b = pair
            diff = half = allowed = None
            verdict = 'inconclusive'
            if all(r['estimate'] is not None for r in pair):
                diff = b['estimate']-a['estimate']
                allowed = tol if k=='paired' else tol*abs(b['estimate'])
                if all(r['half_width_95'] is not None for r in pair):
                    half = float(np.hypot(a['half_width_95'],b['half_width_95']))
                    if all(r['status']=='planning_targets_met' for r in pair):
                        if abs(diff)+half <= allowed:
                            verdict = 'within_tolerance'
                        elif abs(diff)-half > allowed:
                            verdict = 'outside_tolerance'
            size_rows.append(dict(smaller=small,larger=big,metric=k,larger_minus_smaller=diff,
                                  approx_half_width=half,tolerance=allowed,screen=verdict))
    if size_rows:
        table(size_rows,budget.root/'size_check.csv',budget)


def detector_plot(rows, budget):
    fig, axes = plt.subplots(1, 3, figsize=(11,3.7), layout='constrained')
    fig.suptitle('Detector sensitivity on one mixed path   |   β = 6,  L = 1024,  duration = 400')
    for sigma,color in zip(sorted({r['sigma'] for r in rows}),(*COLORS,'#368167')):
        group = [r for r in rows if r['sigma']==sigma]
        for ax,key,title in zip(axes, ('mean_walls','raw_births','reached_4'),
                                ('Mean wall count','Observed births','Pairs reaching 4 units')):
            x = [r['track'] for r in group]
            ax.plot(x,[r[key] for r in group],'.-',color=color,label=f'σ = {sigma:g}',ms=9)
            ax.set(xticks=x, xlabel="Tracking interval",title=title,ylim=(0,1.10*max(1,max(r[key] for r in group))))
            ax.grid(axis='y',alpha=.18)
    axes[0].legend(ncols=1,fontsize=8)
    save_plot(fig,budget.root/'sensitivity.png',budget)
