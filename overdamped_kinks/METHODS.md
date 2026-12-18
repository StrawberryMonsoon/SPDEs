# Measurement definitions and validation

## Field and numerical references

The bare periodic overdamped equation in rescaled time is
`dφ_i = [(φ_{i-1} - 2φ_i + φ_{i+1})/h² + φ_i - φ_i³]dt + √(2/(βh)) dW_i`.
The site Wiener increments are independent. The explicit Euler–Maruyama update in model.evolve is tested against model.step with matched noise. There is no momentum, adjustable damping, counterterm or noise clipping. A timestep check about the stable vacua cannot guarantee stability of an explicit cubic drift for every noise path. Nonfinite results terminate the simulation.

The finite-h reference diagonalizes the symmetric quadrature kernel
`exp[-β((u-v)²/(2h) + h(V(u)+V(v))/2)]`, with `V(u)=(u²-1)²/4`. The leading eigenfunction gives the field second moment and the first two eigenvalues give `ξ=h/log(λ0/λ1)`. The continuum reference independently discretizes the transfer Hamiltonian. Neither reference includes the finite time-step error. Use the optional refinement runs and compare uncertainty across starts.

## Tracking and the conditional meaning of the results

Periodic Gaussian smoothing acts on copies for observation. A crossing location is linearly interpolated and oriented. Connections through two-edge space-time cells give persistent IDs. Checkerboards and other unresolved components break the affected histories. Positions unwrap by the minimum periodic displacement. A physical displacement exceeding half the box in one observation interval cannot be resolved by this rule.

An observed birth creates two reciprocal partners. A confirmed collision of one partner leaves the other a survivor. Unresolved partner losses produce unknown ancestry. Initial tracks also start unknown. The four recorded pre-frame collision classes are I, original partners, II, survivor with a paired wall, III, members of different pairs, and IV, two survivors. Events involving unknowns have a separate bucket. Simultaneous linked events have no resolved ordering within the observation interval. Every block verifies
`N_end − N_start = 2(births − deaths) + unresolved_delta`.
The solver keeps tracking continuously through the warm-up cut. Histograms count individual confirmed deaths with observed birth, including births during warm-up. The block summary records deaths without a known birth as left censored. Still-active tracks are right censored and the histogram omits them. Unresolved ID losses are counted separately. These histograms cannot be used directly as uncensored lifetime distributions.

The observed birth rate is the number of detected contour pair births divided by total ring length times observation duration, summed over both exposures. It is sensitive to recrossings. No persistence or separation rule is imposed on the population. The short validation study uses the same noise path for nine detector settings. Its reached_2 and reached_4 columns count original pairs that are seen at or above that minimum periodic separation at least once while both partners are alive. They are diagnostics only. Short sampling, censored histories and rapid recrossings can all affect these counts.

The one-species-equivalent densities use N/(2L), P/(2L) and S/(2L), with N=P+S+U. The estimated paired fraction is sum(P)/sum(P+S). The bounds [sum(P)/sum(N), sum(P+U)/sum(N)] allow every unknown to be either class. Neither classification nor stopping uses the theoretical two-thirds value.

For diffusion, retain unwrapped positions at integer rescaled times for up to 32 time units. Accumulate squared displacements and counts for lags 1, 2, 4, 8, 16 and 32. A displacement requires the same persistent ID at both ends within one block. The free-intercept slope over 4, 8, 16, 32 divided by two gives D. A separate log–log slope measures the exponent. These are conditional on track survival and include nearby interactions and localization jitter. Check the fit window and alter the detector before drawing physical conclusions. Missing lags have no estimate. No forced Brownian exponent enters the fit.

## Adaptive diagnostics

The rules below are engineering choices for this study. None is a requirement attributed to Professor Habib.

1. Each start uses an independent NumPy generator keyed by seed, inverse temperature, grid size, time step and start. Every 1,000-unit block produces mean field, squared field, density, one spatial lag near the predicted correlation length, 20 FFT correlation samples, and an end-of-block field probe on up to 1,024 equispaced sites. Warm-up discards the frame-by-frame data after summarizing each block.
2. Begin with two adjacent windows of 10,000 per start. Compare each start's old and recent windows and both recent windows across starts. The permitted density difference is 15% of their average. Absolute tolerances for mean field, second moment, correlation near ξ, and RMS difference of the spatial curves are 0.20, 0.02, 0.12 and 0.10. Each recent mean field must be within 0.20 of zero and its second moment within 3% of the finite-h reference.
3. Compute the temporal overlap of uncentered field probes normalized at zero lag over both windows. The mean absolute tail over lags from roughly 0.75 to 1 window must be below 0.20 in each start. Tail failure doubles the window up to 80,000. Review at multiples of the current window. Two consecutive joint passes are required. This empirical check cannot prove stationarity.
4. Take fresh measurements after acceptance. At the scheduled reviews, repeat the stability checks over two equal recent windows, each capped at 80,000. Compute total, paired and survivor autocorrelations separately within each start from counts at one time unit spacing, then average the two normalized curves. The characteristic time is the first interpolated crossing of exp(−1). Sub-unit decays are poorly resolved. This statistic is descriptive and is not necessarily an eigenmode of the population model.
5. Take the largest of the first e-folding times and the positive-lobe autocorrelation integrals across these six series. Batch duration must be at least ten times this scale and at least two blocks. Use the smallest qualifying whole-block divisor giving at least four complete batches per start. Unresolved correlation times, absent estimates or degenerate variance prevent a precision pass. The timescale of the counts may underestimate dependence for other observables. Inspect longer batches and independent repetitions before publication.
6. Recompute each statistic within each batch. The nominal 95% half-width is `t(0.975, B−1) s/sqrt(B)` from B batch estimates centered for the variance calculation at their batch mean. The reported point estimate uses the whole measurement history. Nonlinear statistics such as relaxation times can have finite-batch bias. Repeated reviews, estimated batch lengths and multiple comparisons preclude a guaranteed simultaneous or sequential 95% coverage statement.
7. Relative half-width goals are 2% for density, 5% for conditional D and observed birth rate, and 10% for each of the three relaxation times. The paired fraction goal is an absolute 0.02. Also require agreement between the two start estimates within twice the corresponding tolerance, unknown wall-time fraction at most 2% for each start, and the stability checks above. Failure at a time cap is reported explicitly.
8. For adjacent domain sizes at β = 7, combine half-widths in quadrature as an approximate independent-run comparison. Use the larger domain's estimate as the relative scale. Require both runs to have passed the planning checks and the entire nominal difference interval to lie within tolerance for a positive screen. A separate grid and timestep refinement is available. A precise estimate can still be systematically biased.

## Accessing the compact data

Each NPZ is readable with NumPy and contains no pickled objects. Indices start at zero. Read complete blocks in order up to the paired checkpoint count. For example, from the unpacked folder after a demo, use

```python
import json
from pathlib import Path
import numpy as np

folder = next(Path('results').glob('beta6_L512_*'))
state = json.loads((folder/'summary.json').read_text())
for index in range(state['done']):
    with np.load(folder/'mixed'/f'block_{index:05d}.npz', allow_pickle=False) as data:
        meta = json.loads(str(data['meta']))
        if meta['measuring']:
            p = data['population']
            print(p.dtype.names, p['N'].mean(), meta['events'])
```

Each 40-byte population row contains time, four int32 wall counts N/P/S/U, the spatial second moment and the correlation at the recorded nearest grid separation to ξ. All three floating-point fields are float64. Other arrays include spatial, probe, msd_ssq, msd_count, lifetimes and trace. The first measurement block stores up to 100 time units or 60,000 diagnostic track rows per start, whichever is reached first. Trace states p, s and u mean paired, survivor and unknown. A partner ID of −1 indicates no observed original partner. Raw long trajectories and full field movies cannot be reconstructed from these summaries. Preserve seeds and the same software environment if a controlled replay is needed.
