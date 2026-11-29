# Habib–Lythe: adaptive equilibrium checks

## Longer runs at beta = 6.5

The default maximum warm-up is now 500000 simulated time units per start.
This is a ceiling: measurement still begins as soon as both starts pass and
agree. The initial correlation window stays at 10000; automatic extension may
now reach 80000, resolving time lags up to 40000. Measurement also lasts 80000
per start so its correlation check can cover that same lag range.

All thresholds, the two-pass requirement, solver, seed, block storage, analysis,
and progress/final comparison.png behavior are unchanged. Longer windows and
runtime allow more evidence to be collected; they do not guarantee acceptance.
If the run still stops, inspect the final entries in ordered_checks.json and
mixed_checks.json for the actual failing criteria and consecutive-pass counts.
The plot alone does not show all checks.

Run `python equilibrium.py` for this experiment (without `--quick`). This starts
a new run; the previous version saved no field/RNG checkpoint to resume from.
Existing result folders are preserved. The ceilings and durations are simulation
time, not seconds of computer time; a long run can take substantially longer.

## New: block storage and density autocorrelation

Two updates help distinguish sampling noise from a reproducible discrepancy:

- `equilibrium.py` saves the spacing counts in separate time chunks. Previously
  one pooled histogram hid how much the spacing results varied over time.
- `analyze_results.py` now measures how strongly the wall density resembles its
  earlier values. Slow decay means nearby observations contain repeated information.
  This uses your existing trace CSVs: **no baseline rerun is needed for this plot**.

Run the updated analysis script next to your existing `results` folder, or put it
inside that folder and run it there. You can also specify a folder explicitly:

```bash
python analyze_results.py /path/to/results
```

All previous analysis outputs remain, with three additions in the new dated
`results/analysis/` directory:

- `density_autocorrelation.png`: ordered/mixed density memory curves for each run.
- `run_001_ordered_density_acf.csv` and corresponding run/start files: lag,
  normalized autocorrelation, and number of contributing time pairs.
- `density_autocorrelation_summary.csv`: observations, sampling interval,
  maximum lag, first 1/e crossing and whether a crossing was resolved.

Only post-equilibration data enter this calculation. For each start separately,
write d_i = rho_i - mean(rho). The plotted estimate is

    C(k) = [sum_i d_i*d_(i+k)/(N-k)] / [sum_i d_i**2/N].

The FFT is zero-padded to avoid linking the last sample to the first. Unlike the
field correlation for the symmetric potential, this **density** correlation must
subtract the nonzero mean density. Counts and density give the same normalized
ACF. `ACF_MAX_LAG_FRACTION = 0.25` limits the plotted lags to one quarter of the
measurement record. Long-lag estimates are noisy; subtracting an estimated mean
can produce negative tails. The first 1/e crossing is descriptive, not an
integrated correlation time, a guarantee of independent samples, or an automatic
equilibration test. For constant traces the normalized ACF is undefined (NaN).

For future simulations, `SPACING_BLOCK_TIME = 1000.0` is near the top of
`equilibrium.py`. With the default 80000-unit measurement this gives 80 blocks per start.
It must be a positive multiple of `SAMPLE_INTERVAL`. These small stored blocks
are **not assumed independent**: combine adjacent blocks for longer block sizes
when estimating errors. They do not alter the equilibration windows or criteria.

The new output files are:

- `ordered_blocks.csv` and `mixed_blocks.csv`: block number, absolute beginning
  and end times, snapshot count, sum of observed wall counts, mean wall count,
  density, and whether the block reached the requested duration.
- `spacing_blocks/ordered_block_0001.npz` and corresponding files: raw gap
  histogram, bin edges, each snapshot's absolute time and accepted wall count,
  block boundaries, snapshot count, physical length, sampling interval and
  `full_block` flag. Load these with `np.load(path, allow_pickle=False)`.

Blocks contain measurements only, with times in (begin, end]. A shorter final
block is saved with its actual snapshot count and `full_block=False`; do not
weight it as if it were a full block. Completed blocks are written as the run
proceeds. Their existence does not mean validation passed: check `metadata.json`
as before, especially after interruption or failed production checks.

To merge blocks, add their raw histograms and snapshot counts. The spacing
density is histogram / (snapshots * LENGTH * bin_width); the one-species density
is sum(wall_counts) / (2 * LENGTH * snapshots). Keeping both quantities together
allows future error calculations to account for the fact that the prediction
also uses measured density. Do not resample histogram counts and density
independently. Bin edges must match when combining blocks.

This update **saves the inputs for future spacing uncertainty estimates**; it
does not yet add spacing error bands. Older pooled histograms cannot recover
the missing time-block information. Existing runs remain usable by the updated
analysis script. Block saving adds no new SPDE steps or random draws, only small
periodic file writes.

Run `equilibrium.py` as before. Keep `correlations.py` and `outputs.py` beside it.
The physical settings, potential, seed and equilibration settings are near the
top of `equilibrium.py`. Extract this updated folder separately from your old
version so that old runs and settings remain available.

```bash
python -m pip install -r requirements.txt
python equilibrium.py
```

In PyCharm, run `equilibrium.py` without arguments. For a short software check:

```bash
python equilibrium.py --quick
```

**Quick mode is not an equilibrium experiment.** It usually reaches its short
limit without passing. It still writes the diagnostic plot. The default large
experiment has not been run to completion during development of this update.

## What changed

1. Each start warms up in successive time windows. The program compares spatial
   and temporal correlations, wall density, field mean, field mean square and
   kinetic temperature between neighbouring windows.
2. Both starts must pass their own checks, then agree with each other. A start
   which passes early is paused; its clock does not advance while the other runs.
   If they disagree, both continue warming up and are checked again.
3. Only then does each start collect a **new**, full `MEASUREMENT_TIME` interval.
   None of the warm-up spacing data enter this measurement histogram.
4. Measurement first/second halves, warm-up versus measurement, and the two
   measurement starts are compared again. Failure leaves the results explicitly
   unvalidated; it does not silently accept or trim inconvenient samples.

This supplies evidence of equilibration under specified tolerances, not a proof.
A temporal correlation decaying alone is insufficient: the spatial structure and
other statistics must also stop changing, and both starts must agree.

## Settings to know

| Setting | Default | Meaning |
| --- | ---: | --- |
| `SEED` | 12345 | Reproducible master seed; change for an independent repeat |
| `BETA`, `DAMPING` | 6.5, 1 | Inverse temperature and damping |
| `LENGTH`, `DX`, `DT` | 51200, 0.4, 0.02 | Physical length, mesh spacing and integration step |
| `MIN_EQUILIBRATION_TIME` | 20000 | Earliest time allowed by the minimum-time rule |
| `MAX_EQUILIBRATION_TIME` | 500000 | Maximum discarded simulation time per start |
| `CORRELATION_WINDOW` | 10000 | Initial duration of each diagnostic window |
| `MAX_CORRELATION_WINDOW` | 80000 | Largest window the automatic extension may use |
| `REQUIRED_PASSES` | 2 | Two passing transitions between windows; at least three windows |
| `MEASUREMENT_TIME` | 80000 | Fresh measurement duration per start after acceptance |
| `SAMPLE_INTERVAL` | 4 | Wall-count and temperature observation interval |
| `SPACING_BLOCK_TIME` | 1000 | Duration of stored measurement histogram/count blocks |
| `CORRELATION_INTERVAL` | 20 | Field correlation observation interval |
| `TEMPORAL_PROBES` | 512 | Fixed, randomly selected grid sites used for temporal correlations |
| `SPATIAL_MAX_DISTANCE` | 512 | Largest separation sampled, capped at L/4 |
| `MIXED_DOMAIN_SIZE` | 40 | Approximate initial distance between walls in the mixed start |
| `KINK_WIDTH` | 4 | Isolation distance used by the original wall counter |

The earliest possible acceptance with these defaults is **30000**, not 20000:
three 10000-time-unit windows are needed. Window extensions and failed checks can
increase it. If temporal memory persists, the program tries doubling the window,
resets its passing streak and requires new windows at that duration. It does so
only when the remaining time budget can accommodate the required comparisons.
Time lag is evaluated to half the window duration. At the maximum budget,
unresolved memory is reported as a failure, not assigned a finite relaxation time.

The cost is still dominated by the Numba SPDE solver. Correlations are sampled
infrequently, but longer equilibration can substantially increase total runtime.
There is no guaranteed 30-minute runtime. `python benchmark.py` estimates the
integration cost at the earliest possible acceptance on your machine. It excludes
correlation and output overhead. `MAX_EQUILIBRATION_TIME` is simulated time, not
minutes of computer time. No checkpoint/resume facility is included.

## How the correlation checks work

The SPDE remains

    phi_tt = KAPPA * phi_xx - V'(phi) - DAMPING * phi_t + sqrt(2*DAMPING/BETA) * xi
    V(phi) = -phi**2/2 + phi**4/4

where xi is space-time white noise. Periodic boundaries, float64 precision and
the compiled BAOAB integrator are retained. The discrete velocity equilibrium
variance is 1/(BETA*DX); kinetic temperature is DX*mean(velocity**2).

For a window, the spatial correlation is the average of
`phi(x,t)*phi(x+r,t)` over all grid sites and sampled times. It is computed by a
periodic FFT, then divided by its value at r=0. Up to 257 physical separations
are retained. The temporal correlation averages `phi(x,t)*phi(x,t+lag)` over the
fixed probe sites and all valid time origins in the window, then divides by its
zero-lag value. The temporal FFT is zero-padded: the end of a time window is
**not** connected to its beginning. Normalization uses the number of available
pairs at each lag.

These definitions use the **zero ensemble mean of the symmetric potential**.
They deliberately do not subtract a separate mean at every site or window:
that could hide domains which remain trapped near +1 or -1. The full field mean
is monitored separately. Changing to an asymmetric potential or an applied bias
requires rethinking this mean, the mean-size gate and the initial states;
editing V and V' alone is insufficient for those changes. Even for symmetric
potentials, changed field amplitudes or kink widths may require new tolerances.
Edit both potential functions together and restart Python after edits.

The 20-unit correlation sampling interval targets slow domain relaxation. It
does not resolve fast oscillations or relaxation shorter than that interval.
Reduce it (to a multiple of `SAMPLE_INTERVAL`) if those timescales matter.

`LIMITS` specifies practical, adjustable tolerances:

- Maximum difference between normalized spatial curves: 0.08.
- Maximum difference between normalized temporal curves at 65 common physical
  lags: 0.10. Different window lengths are compared on their common lag range.
- Relative density and field-power change: at most 10% each, divided by the
  larger magnitude of the two estimates.
- Field-mean change: at most 0.10; absolute field mean: at most 0.20.
- Kinetic temperature: within 3% of 1/BETA.
- Maximum absolute correlation in the last 20% of the sampled distance/lag
  range: 0.15 for space and 0.20 for time.
- Mean accepted wall count: at least 20, to reject an uninformative empty field.

Every applicable check must pass. The temporal-tail requirement is omitted for
comparing the two measurement halves, whose lag horizons are shorter; it remains
in force for warm-up and whole-measurement comparisons. All thresholds are
heuristic; they are not 95% confidence intervals. Do not loosen them solely to
obtain a passing result. Small systems, sparse low-temperature walls or an
insufficient spatial/temporal range may fail even if the underlying distribution
is stationary. Read the reported reasons before changing settings.

Saved spatial and temporal 1/e crossings are descriptive length/time scales.
They are not exponential fits or integrated autocorrelation times. `nan` means
no crossing was resolved. A field correlation time also need not equal the
correlation time of the measured kink density; retain the block-error analysis.

## Starting states and random numbers

Ordered: phi starts at +VACUUM everywhere. Mixed: a smooth periodic pattern of
alternating positive and negative domains, approximately `MIXED_DOMAIN_SIZE`
apart. At the default length this gives about 1280 initial walls, rather than
the old 16-domain mixed start. This deliberately makes the two starts more
different. Both have initially thermal Gaussian velocities.

`SeedSequence(SEED).spawn(3)` creates separate PCG64 streams for ordered dynamics,
mixed dynamics and the probe locations. Each trajectory keeps its generator as
it moves through the warm-up and measurement phases. Changing how long the
ordered trajectory runs does not consume the mixed trajectory's random numbers.
The same settings and seed reproduce the run in the same software environment;
bitwise agreement across different NumPy/Numba versions or hardware is not promised.
Changing the seed changes trajectories, not physical parameters.

## What appears in results

Each launch creates a new dated folder, preserving previous results.

| File | Contents |
| --- | --- |
| `comparison.png` | Four panels: time traces with separate cutoffs; spacing comparison; latest spatial curves; latest temporal curves |
| `summary.txt` | Status, actual discarded times, densities, correlation scales and interpretation notes |
| `metadata.json` | Actual settings, seed, separate cutoffs, cross-start and measurement check results |
| `ordered_trace.csv`, `mixed_trace.csv` | Entire traces, including discarded data; time, accepted-wall count, kinetic temperature |
| `ordered_checks.json`, `mixed_checks.json` | Warm-up decisions, failed criteria and numerical comparison metrics |
| `equilibration_checks.csv` | Per-window densities, field statistics, correlation tails and 1/e scales |
| `correlations/` | Spatial/temporal curves per warm-up window, whole measurement and measurement halves |
| `temporal_probe_indices.npy` | Fixed grid locations used for temporal correlations |
| `spacing.csv` | Pooled spacing histogram and bin-averaged model curve, **only if all checks pass** |
| `spacing_unvalidated.csv` | Provisional histogram if both measurements finish but validation fails |
| `settings_and_code.py`, helper copies | Archived simulation source; actual quick-mode overrides are in metadata |

In the density plot, **dashed segments are discarded** and solid segments are
measurements. Each start has its own coloured vertical cutoff and its own clock.
There is no single shared shaded discarded interval. Only display traces are
averaged for readability; analysis uses the unsmoothed CSV observations.
Correlation plots show the latest two windows; all previous curves are retained.
Their grey bands show tail tolerances, not statistical uncertainty bands.

The status is `checks_passed`, `equilibration_not_validated`,
`production_not_validated`, `interrupted_or_error`, or `quick_check_only`.
On failure, inspect the JSON decisions and correlation curves before extending a
run or changing resolution. Ordinary interruption attempts to preserve diagnostic
outputs; a force-quit/power loss may leave only the streamed trace files.
Full field histories and probe histories are not retained, so arbitrary new lag
analyses cannot be reconstructed later from these outputs.

## Spacing and the Habib–Lythe comparison

Counting remains the Alexander–Habib–Kovner isolated-zero-crossing rule: no
smoothing; linearly interpolate raw zero crossings; reject any crossing whose
raw neighbour on either side is within `KINK_WIDTH`, including across the
periodic boundary. Rejected crossings still exclude their neighbours. This is
not identity tracking, and rejected real walls can leave odd counts.

The density convention is rho = mean accepted walls/(2*L). The spacing curve is
`f(s) = (2*rho)**2 * exp(-2*rho*s)`, using the measured density. This tests the
spacing shape, not an independent prediction of the mean density. Bin-averaged
predictions are saved. Optional `PAIR_RATE` and `BIRTH_SEPARATION` remain None;
Eq. (9) absolute density needs independent inputs and the stated diffusion model.

Run the **bundled updated** `analyze_results.py` to analyse the `results/` folder:

```bash
python analyze_results.py
```

It reads separate ordered/mixed cutoffs from metadata, compares blocks using
time since each start's own cutoff, and excludes unvalidated adaptive runs.
It also understands the old fixed-cutoff output format. It does not rerun the
SPDE. Density block errors still assume sufficiently long, approximately
independent blocks. No spacing uncertainty bands can be inferred from one
pooled histogram. Older copies of the analysis script do not understand the
new per-start cutoffs; use the version in this ZIP.

## Files and verification

`equilibrium.py` controls the simulation and stopping decisions;
`correlations.py` contains the estimators and comparisons;
`outputs.py` produces plots/tables; `analyze_results.py` analyses completed runs.
`benchmark.py` is optional timing/reference code. `test_equilibrium.py`,
`test_correlations.py` and `test_blocks_acf.py` test numerics, control flow,
block reconstruction and autocorrelation; none runs automatically.

```bash
python -m unittest -v
```

Tests include FFT versus direct correlations, frozen-domain memory, seeded
streams, varying cutoffs, rejection of failed warm-up and production drift, the
original wall counter, and compiled steps versus the NumPy reference. Synthetic
observations in control-flow tests are explicitly software tests, not physical
equilibrium evidence. A small real-SPDE quick run checks the failure/output path.
Full-scale scientific validation and tolerance calibration remain for your runs.

References:
- Counting: https://arxiv.org/abs/hep-th/9308103
- Habib–Lythe model: https://arxiv.org/abs/cond-mat/9911228
