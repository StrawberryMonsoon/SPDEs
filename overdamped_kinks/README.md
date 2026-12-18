# Overdamped kinks

This update runs the three-temperature experiment on one physical ring length, with two independent starts per temperature. Disk use is limited by keeping block statistics, population traces, and short samples of individual trajectories. The original all-trajectory CSV exporter is gone.

## First run on a Mac

Use a clean folder after unzipping. From inside the folder containing this file, use Python 3.10 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python run.py
python run.py plan
```

The default command runs a short two-start demo (L = 512). It writes three figures and compact data inside `results/beta6_L512_.../`. The expected status is **demo_only**. The plan command estimates storage without starting a simulation. The virtual environment and installed dependencies are outside the output budget.

**Recommended first research check** — run the common-path detector comparison.

```bash
python run.py validate
```

Open `results/sensitivity.png` and `results/sensitivity.csv`. The included `examples/` folder contains a reference run. It shows why interpreting every observed pair as a physical nucleation is risky. The sensitivity run uses L = 1024 to match the earlier pilot. Neither the demo nor the detector check contributes data to the main runs.

## Start small on the full grid

```bash
python run.py main --beta 6 --blocks 1
```

This runs one warm-up block of 1,000 time units per start on 25,600 grid points. Compare the elapsed time printed after the pair with the durations in the table below. Check `comparison.png`, `blocks.csv` and `summary.json`. A single block cannot establish equilibrium. To continue the same job, remove the block limit.

```bash
python run.py main --beta 6
```

The solver runs locally. Keep the Mac awake during long runs. You can stop with Ctrl+C and run the same command again. The last **completed pair** of blocks is the restart point. A partially completed pair is recalculated. The program reuses completed cases by default. For an independent repetition, change SEED in `settings.py` and use the same results folder to share its storage limit.

## Studies

| Command | Work |
|---|---|
| `python run.py main` | β = 6, 6.5 and 7 at L = 10,240. Six trajectories of the full field, each processed in memory |
| `python run.py size` | β = 7 at L = 5,120, 10,240 and 20,480. Reuses the shared case |
| `python run.py all` | Main plus size, five distinct cases, ten starts |
| `python run.py refine` | Optional β = 6 control with h = 0.25 or Δt = 0.005, varied separately from baseline |
| `python run.py main --report-only` | Regenerate reports from already run cases. Add `--beta 6` for just one case |

The long commands can take hours or days. Start with the bounded full-grid check. Repeating `--blocks 1` resumes to a cumulative total of one block. Increase the number for longer trials. The short `validate` run restarts from its seed each time.

| Baseline setting | Value |
|---|---|
| Physical length and grid spacing | 10,240 and 0.4 |
| Time step and observation interval | 0.01 and 0.1 |
| Gaussian standard deviation | 1.0 in physical units |
| Estimated lattice correlation lengths | 39.65, 59.52, 90.04 |
| Starts | Uniform +1 and alternating domains, independent noise |
| Warm-up | First possible acceptance at 30,000, limit 240,000 per start |
| Fresh measurement | 80,000 to 320,000 per start, review every 20,000 |
| Output limit | 5 decimal GB shared by the jobs in one results folder |

Edit the main parameters at the top of `settings.py`. Keep the observation interval and smoothing length fixed for the main temperature comparison. These provisional choices are subject to detector validation. If changing definitions or software versions, preserve finished results separately and use a clean folder. The program refuses to mix incompatible saved settings.

## Managing storage

- `python run.py plan` allows roughly 1.64 GB for the combined main and size studies at the maximum durations. This is an estimate. The separate refinement study, other seeds and saved copies use additional space.
- The population data cost 40 bytes per measurement frame regardless of wall count. At the default cadence, the six main starts use 192 MB for 80,000 time units each or 768 MB at the maximum. Block metadata, plots and checkpoints use additional space.
- The writer checks the size of the existing folder, includes space for pending writes, and leaves at least 128 MB of free disk space when it writes. It stops on insufficient space. Set a smaller budget with e.g. `--budget-gb 2` and use that flag on all commands. Each `--root` has its own limit. Use one dedicated results folder. Working memory, installed packages and unrelated filesystem activity are outside this check.
- Keep both alternating checkpoints and both start directories for a job together. Archive entire finished job directories when making space. If interrupted, rerun the original command. A checkpoint includes the field, generator state, live tracks, partners and experiment progress. The program can fall back to the preceding checkpoint if the newest file is unreadable.

## Reading the results

- `summary.json` has the warm-up decisions, cut in blocks per start, nominal precision estimates, failed checks, population bounds and event counts. `config.json` records the actual grid, seed, parameters and independent benchmarks.
- `comparison.png` shows density and the field second moment by block, spatial correlations and temporal field overlap. The dotted vertical line marks the end of warm-up, if accepted. With only one block, the temporal panel contains just lag zero.
- `dynamics.png` shows paired, survivor and unknown densities, the conditional mean squared displacement (MSD), and autocorrelations. `spacetime.png` shows a bounded sample in the first measurement block. Both appear after measurement starts.
- `blocks.csv`, `msd.csv` and `lifetimes.csv` contain the main numerical summaries. The individual block files in `ordered/` and `mixed/` retain compact arrays. See METHODS.md for a Python example and definitions.
- `main_study.csv`, `size_study.csv`, `all_study.csv` or `refine_study.csv` summarize the corresponding commands. `size_check.csv` compares adjacent available sizes with uncertainty. A missing half-width or an inconclusive comparison is not evidence of convergence.

**Status guide.** `warmup` and `measuring` are in progress. `warm_limit` means the two starts failed to qualify before the cap, so there are no measurement results. `measurement_limit` means the precision or stability checks remain unmet. Inspect `analysis.issues` before interpreting estimates. `planning_targets_met` only concerns the numerical diagnostics for observed contours. It does not validate the detector, the continuum limit or a population theory. The full multi-temperature study has not been run in this distribution.
