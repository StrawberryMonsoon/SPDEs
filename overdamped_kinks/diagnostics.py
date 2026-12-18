"""Diagnostics for two independent starts. Precision limits are planning criteria."""
import json
import numpy as np
from scipy.stats import t as student_t
from scipy.fft import next_fast_len, rfft, irfft

from settings import LAGS, TARGETS, TAIL_LIMIT, UNKNOWN_LIMIT, multiple


def reduce_block(data, c):
    """Retain one-second counts only for autocorrelation analysis, in memory."""
    row = json.loads(str(data['meta']))
    for name in ('probe', 'spatial', 'msd_count', 'msd_ssq', 'lifetimes'):
        row[name] = data[name]
    pop = data['population']
    end = pop[multiple(1., c.track)-1::multiple(1., c.track)]
    row['series'] = np.stack([end[k] for k in ('N','P','S')], axis=1)
    return row


def mean(rows, name):
    return float(np.mean([r[name] for r in rows]))


def field_acf(rows, maxlag):
    """Raw temporal overlap, normalized at lag zero. Keep the magnetization mode."""
    samples = np.stack([r['probe'] for r in rows])
    scale = np.mean(samples**2)
    return np.array([np.mean(samples[:len(rows)-k]*samples[k:])/max(scale, 1e-15)
                     for k in range(min(maxlag+1, len(rows)))])


def stability(histories, w, ref, c):
    """Compare two consecutive windows within each start and the latest across starts."""
    if w < 2 or min(map(len,histories)) < 2*w:
        return dict(passed=False, reasons=['short_history'])
    issues = []
    tails = []
    pairs = []
    for j, h in enumerate(histories):
        old, recent = h[-2*w:-w], h[-w:]
        pairs.append((old,recent))
        if abs(mean(recent,'phi2')/ref['phi2']-1) > .03:
            issues.append('field_moment')
        if abs(mean(recent,'phi')) > .20:
            issues.append('magnetization')
        tail = float(np.mean(abs(field_acf(h[-2*w:], w)[max(1,3*w//4):])))
        tails.append(tail)
        if tail >= TAIL_LIMIT:
            issues.append('temporal_tail')
    pairs.append((histories[0][-w:], histories[1][-w:]))
    for a, b in pairs:
        n = .5*(mean(a,'N')+mean(b,'N'))
        if n <= 0 or abs(mean(a,'N')-mean(b,'N')) > .15*n:
            issues.append('density')
        for key, tolerance in [('phi',.2), ('phi2',.02), ('C_xi',.12)]:
            if abs(mean(a,key)-mean(b,key)) > tolerance:
                issues.append(key)
        ca, cb = [np.mean([r['spatial'] for r in z], axis=0) for z in (a,b)]
        if np.sqrt(np.mean((ca-cb)**2)) > .10:
            issues.append('spatial_curve')
    return dict(passed=not issues, reasons=sorted(set(issues)), tails=tails,
                window_time=w*c.block)


def acf(series):
    """Normalized sample autocovariance with a fixed denominator."""
    x = np.asarray(series, dtype=float)
    x = x-x.mean()
    if len(x) < 8 or np.max(np.abs(x)) == 0:
        return np.empty(0)
    n = next_fast_len(2*len(x))
    a = irfft(np.abs(rfft(x,n))**2, n)[:len(x)//2]
    return a/a[0]


def e_time(a):
    """First interpolated e-folding time in rescaled units on a 1-unit grid."""
    threshold = np.exp(-1)
    below = np.flatnonzero(a < threshold)
    if not len(below):
        return None
    i = int(below[0])
    return float(i-1+(a[i-1]-threshold)/(a[i-1]-a[i]))


def diffusion(rows):
    ssq = np.sum([r['msd_ssq'] for r in rows], axis=0)
    counts = np.sum([r['msd_count'] for r in rows], axis=0)
    msd = np.divide(ssq, counts, out=np.full(len(LAGS), np.nan), where=counts>0)
    lags = np.asarray(LAGS)
    use = lags >= 4
    out = dict(lags=LAGS, count=counts, msd=[float(x) if np.isfinite(x) else None for x in msd],
               D=None, exponent=None)
    if np.all(np.isfinite(msd[use])) and np.all(msd[use]>0):
        out['D'] = float(np.polyfit(lags[use], msd[use], 1)[0]/2)
        out['exponent'] = float(np.polyfit(np.log(lags[use]),np.log(msd[use]),1)[0])
    return out


def observed(groups,c):
    """Pool equal-length runs without crossing start boundaries for temporal statistics."""
    rows = [r for group in groups for r in group]
    n = mean(rows,'N')
    known = n-mean(rows,'U')
    metrics = dict(density=n/(2*c.length), D=diffusion(rows)['D'],
                   paired=mean(rows,'P')/known if known>0 else None,
                   birth_rate=sum(r['events']['birth'] for r in rows)/
                              (len(rows)*c.length*c.block))
    series = [np.vstack([r['series'] for r in group]) for group in groups]
    for j, key in enumerate(('tau_total','tau_paired','tau_survivor')):
        curves = [acf(x[:,j]) for x in series]
        metrics[key] = e_time(np.mean(curves,axis=0)) if all(map(len,curves)) else None
    return metrics


def interval(value, batches, target, absolute=False):
    """Nominal t half-width based on independent-batch approximation."""
    result = dict(estimate=value, half_width=None, relative_half_width=None, target=target,
                  scale="absolute" if absolute else "relative", meets_target=False)
    if value is None or value <= 0 or len(batches)<8 or any(x is None for x in batches):
        return result
    se = float(np.std(batches, ddof=1)/np.sqrt(len(batches)))
    if not np.isfinite(se) or se <= 0:
        return result
    half = float(student_t.ppf(.975,len(batches)-1)*se)
    result.update(half_width=half, relative_half_width=half/value,
                  meets_target=bool((half if absolute else half/value)<=target))
    return result


def assess(groups, c, ref):
    n = len(groups[0])
    assert n == len(groups[1]) and n>0
    rows = groups[0]+groups[1]
    pooled = observed(groups,c)
    per_start = [observed([group],c) for group in groups]
    # Larger of the e-folding time and a positive-lobe autocorrelation integral.
    # Estimate every series separately so the boundary between starts never enters.
    scales = []
    for g in groups:
        for series in np.vstack([r['series'] for r in g]).T:
            a = acf(series)
            tau = e_time(a)
            if tau is None:
                scales.append(n*c.block)
            else:
                stop = np.flatnonzero(a<=0)
                end = int(stop[0]) if len(stop) else len(a)
                scales.append(max(tau, .5+float(a[1:end].sum())))
    min_blocks = max(2, int(np.ceil(10*max(scales)/c.block)))
    # Prefer batches that divide the run. No short tail is used as a full batch.
    width = next((k for k in range(min_blocks, n//4+1) if n%k==0), None)
    samples = [] if width is None else [
        observed([g[i:i+width]],c) for g in groups for i in range(0,n,width)]
    precision = {k:interval(pooled[k], [s[k] for s in samples], tol, k=='paired')
                 for k,tol in TARGETS.items()}
    comparisons = {}
    for k in TARGETS:
        a,b = [v[k] for v in per_start]
        if a is None or b is None or pooled[k] is None or pooled[k]<=0:
            comparisons[k] = False
        else:
            scale = 1 if k=='paired' else pooled[k]
            comparisons[k] = bool(abs(a-b) <= 2*TARGETS[k]*scale)
    nwall = mean(rows,'N')
    unknown = [mean(g,'U')/mean(g,'N') if mean(g,'N')>0 else 1. for g in groups]
    bounds = [mean(rows,'P')/nwall, (mean(rows,'P')+mean(rows,'U'))/nwall] if nwall>0 else None
    stable = stability(groups, min(n//2,round(c.max_window/c.block)),ref,c)
    reasons = []
    if c.demo:
        reasons.append('demo_only')
    if n*c.block < c.min_measure:
        reasons.append('short_measurement')
    if max(unknown)>UNKNOWN_LIMIT:
        reasons.append('unknown_ancestry')
    if not stable['passed']:
        reasons.append('stationarity')
    if not samples:
        reasons.append('insufficient_batches')
    reasons.extend('precision_'+k for k,v in precision.items() if not v['meets_target'])
    reasons.extend('start_difference_'+k for k, ok in comparisons.items() if not ok)
    return dict(precision=precision, per_start=per_start, stability=stable,
                batches=len(samples), batch_duration=width*c.block if width else None,
                estimated_correlation_scale=max(scales), ancestry_unknown_by_start=unknown,
                paired_bounds_including_unknown=bounds, diffusion=diffusion(rows),
                duration_per_start=n*c.block, meets_planning_checks=not reasons,
                issues=reasons, field_second_moment=mean(rows,'phi2'),
                counts={key:sum(r['events'][key] for r in rows) for key in rows[0]['events']},
                deaths={key:sum(r['deaths'][key] for r in rows) for key in rows[0]['deaths']})
