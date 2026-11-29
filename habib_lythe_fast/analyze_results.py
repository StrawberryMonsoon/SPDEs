"""Run next to equilibrium.py, or put this file inside your results folder.

It reads metadata.json (new runs) or summary.txt (older runs), spacing.csv,
ordered_trace.csv and mixed_trace.csv. It does not run the SPDE or change
the saved results. New plots and tables go in results/analysis/.
Requires only NumPy and Matplotlib, already used by equilibrium.py.
"""

from pathlib import Path
from datetime import datetime
import csv
import json
import re
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# -------------------- SETTINGS YOU CAN CHANGE --------------------
RESULTS_DIR = Path(__file__).resolve().parent
if (RESULTS_DIR / "results").is_dir():
    RESULTS_DIR = RESULTS_DIR / "results"
NUMBER_OF_BLOCKS = 8               # 40000 measurement time / 8 = 5000
BLOCK_COUNTS_TO_CHECK = (4, 8, 16, 32, 64)
MAX_SCALED_GAP = 4.0               # plot u = 2*rho*s from 0 to this value
ACF_MAX_LAG_FRACTION = 0.25        # only show lags up to 1/4 of the measurement record
# ----------------------------------------------------------------


def read_number(text, name):
    """Read one setting from the saved summary, not the current simulation."""
    match = re.search(r"(?<!\w)" + re.escape(name) + r"\s*=\s*([-+0-9.eE]+)", text)
    if match is None:
        raise ValueError(f"Cannot find {name!r} in summary.txt")
    return float(match.group(1))


def read_csv(path):
    values = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
    if values.shape[1] != 3 or not np.all(np.isfinite(values)):
        raise ValueError(f"Expected three finite numerical columns in {path.name}")
    return values


def block_statistics(time, density, number):
    """Standard error = standard deviation of block means / sqrt(blocks).

    Use equal-sized, consecutive blocks. A few final samples may be unused
    when their number is not divisible by the number of blocks.
    """
    size = len(density) // number
    if number < 2 or size < 2:
        raise ValueError("Too few samples for the requested number of blocks")
    used = size * number
    means = density[:used].reshape(number, size).mean(axis=1)
    centres = time[:used].reshape(number, size).mean(axis=1)
    duration = size * float(np.median(np.diff(time)))
    error = float(np.std(means, ddof=1) / np.sqrt(number))
    return centres, means, error, duration, used


def density_autocorrelation(density, interval, max_lag_fraction=0.25):
    """Correlate density FLUCTUATIONS about this start's measurement mean.

    C(k) = mean[(rho_i-mean_rho)*(rho_{i+k}-mean_rho)] / variance(rho).
    Use N-k valid pairs, zero-padding in time (no periodic time wraparound).
    A constant trace has undefined normalized ACF, returned as NaNs.
    """
    values = np.asarray(density, dtype=float)
    if values.ndim != 1 or len(values) < 4 or not np.all(np.isfinite(values)):
        raise ValueError("Density ACF needs at least four finite observations")
    if not np.isfinite(interval) or interval <= 0 or not 0 < max_lag_fraction <= 0.5:
        raise ValueError("Use a positive interval and an ACF lag fraction in (0, 0.5]")
    n = len(values)
    max_lag = int(max_lag_fraction * n)
    lags = interval * np.arange(max_lag+1)
    pairs = n - np.arange(max_lag+1)
    if np.ptp(values) == 0:
        return lags, np.full(max_lag+1, np.nan), pairs
    centred = values - values.mean()
    size = 1 << (2*n-1).bit_length()
    spectrum = np.fft.rfft(centred, n=size)
    covariance = np.fft.irfft(abs(spectrum)**2, n=size)[:max_lag+1] / pairs
    return lags, covariance/covariance[0], pairs


def first_1e_crossing(lags, acf):
    """Descriptive first crossing only, NOT an integrated correlation time."""
    hits = np.flatnonzero(acf <= np.exp(-1))
    if not len(hits):
        return float("nan")
    j = int(hits[0])
    if j == 0:
        return float(lags[0])
    weight = (acf[j-1]-np.exp(-1))/(acf[j-1]-acf[j])
    return float(lags[j-1] + weight*(lags[j]-lags[j-1]))


def load_run(folder):
    metadata_path = folder / "metadata.json"
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text())
        if metadata.get("status") != "checks_passed" or metadata.get("quick", False):
            raise ValueError("adaptive equilibration/measurement checks did not pass")
        beta, damping, length, dx, dt = [metadata[key] for key in
                                        ("beta", "damping", "length", "dx", "dt")]
        discarded = metadata["discarded_times"]
        width = metadata["kink_width"]
    else:
        summary = (folder / "summary.txt").read_text(encoding="utf-8")
        if "QUICK CHECK" in summary:
            raise ValueError("quick software check, not an equilibrium run")
        beta, damping, length, dx, dt = [
            read_number(summary, key) for key in ("beta", "damping", "L", "dx", "dt")]
        cutoff = read_number(summary, "discarded time")
        discarded = {"ordered": cutoff, "mixed": cutoff}
        # Read the setting; never execute the archived simulation.
        saved_code = (folder / "settings_and_code.py").read_text(encoding="utf-8")
        width = read_number(saved_code, "KINK_WIDTH")
    if min(beta, damping, length, dx, dt, width) <= 0 or min(discarded.values()) < 0:
        raise ValueError("Invalid saved physical settings or discarded times")
    traces = {}
    for start in ("ordered", "mixed"):
        data = read_csv(folder / f"{start}_trace.csv")
        data = data[data[:, 0] > discarded[start]]
        if len(data) < 2 * NUMBER_OF_BLOCKS:
            raise ValueError(f"Too few post-equilibration samples for {start}")
        intervals = np.diff(data[:, 0])
        if intervals.min() <= 0 or not np.allclose(intervals, intervals[0]):
            raise ValueError(f"{start} observations must be ordered and equally spaced")
        if np.any(data[:, 1] < 0):
            raise ValueError("Negative detected wall count")
        traces[start] = data
    clocks = [traces[start][:, 0] - discarded[start] for start in ("ordered", "mixed")]
    if clocks[0].shape != clocks[1].shape or not np.allclose(*clocks):
        raise ValueError("The two starts have different measurement times")
    rho = float(np.mean([data[:, 1].mean() / (2 * length) for data in traces.values()]))
    spacing = read_csv(folder / "spacing.csv")
    if np.any(spacing < 0) or np.any(np.diff(spacing[:, 0]) <= 0):
        raise ValueError("Invalid spacing histogram")
    label = f"beta={beta:g}, damping={damping:g}, dx={dx:g}, dt={dt:g}"
    return dict(folder=folder, label=label, beta=beta, length=length, dx=dx,
                dt=dt, damping=damping, discarded=discarded, width=width,
                traces=traces, rho=rho, spacing=spacing)


def save_table(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(root):
    if NUMBER_OF_BLOCKS < 2 or MAX_SCALED_GAP <= 0:
        raise ValueError("Use at least two blocks and a positive MAX_SCALED_GAP")
    if not 0 < ACF_MAX_LAG_FRACTION <= 0.5:
        raise ValueError("ACF_MAX_LAG_FRACTION must lie in (0, 0.5]")
    runs, skipped = [], []
    for path in sorted(root.rglob("spacing.csv")):
        if "analysis" in path.relative_to(root).parts:
            continue
        try:
            runs.append(load_run(path.parent))
        except (OSError, ValueError) as error:
            message = f"Skipped {path.parent.name}: {error}"
            skipped.append(message)
            print(message)
    if not runs:
        print("\nNo complete runs found. Put this script in the results folder.")
        print("Keep each run's two trace CSVs, spacing.csv, summary.txt and settings_and_code.py together.")
        return

    output = root / "analysis" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True)
    density_rows, block_rows, check_rows = [], [], []
    acf_rows = []
    notes = [
        "BLOCK ANALYSIS OF SAVED RESULTS",
        "Error bars are +/- one estimated standard error, NOT 95% confidence intervals.",
        "They assume stationarity and approximately independent block means.",
        "Look for SE estimates that roughly level off as block duration increases.",
        "Estimates based on only a few blocks are noisy; no automatic equilibrium verdict is made.",
        "Mean density uses all measured samples; SE may omit a few final samples to make equal blocks.",
        "First/second-half and kinetic-temperature values are diagnostics, not proof of equilibrium.",
        "Spacing curves retain the original measurement interval and measured-density normalization.",
        "Spacing residuals use the saved BIN-AVERAGED prediction, not its value at the bin centre.",
        "Bins centred at or below KINK_WIDTH are omitted; filtering can also affect larger gaps.",
        "Only u <= MAX_SCALED_GAP is shown. No spacing uncertainty bands can be recovered from a pooled histogram.",
        "Do not interpret a smoother pooled histogram as many independent samples.",
        "Density ACF uses ONLY post-cutoff observations and subtracts each start's own measurement mean.",
        "The ACF is pair-normalized and shown only up to ACF_MAX_LAG_FRACTION of the record.",
        "Long-lag ACF estimates are noisy; estimated-mean subtraction can produce negative tails.",
        "A first 1/e crossing is descriptive: it is NOT a guaranteed independent-sampling interval,",
        "an integrated correlation time, or an automatic test of equilibration. No ACF confidence bands are supplied.",
        "Constant density: normalized ACF undefined. No resolved 1/e crossing: reported as NaN.",
        "New spacing_blocks files are saved for future uncertainty analysis; this script does not yet fit spacing error bands.",
        "",
    ]
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig_checks, axes = plt.subplots(len(runs), 2, figsize=(12, 3.5 * len(runs)), squeeze=False, layout="constrained")
    fig_density, ax_density = plt.subplots(figsize=(max(8, 2 * len(runs)), 5), layout="constrained")
    fig_spacing, (ax_shape, ax_residual) = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    fig_acf, acf_axes = plt.subplots(len(runs), 1, figsize=(9, 3.7*len(runs)), squeeze=False, layout="constrained")

    for index, run in enumerate(runs):
        name = f"Run {index + 1}"
        notes.extend([f"{name}: {run['folder']}", run["label"]])
        for j, (start, data) in enumerate(run["traces"].items()):
            time = data[:, 0] - run["discarded"][start]
            density = data[:, 1] / (2 * run["length"])
            interval = float(np.median(np.diff(time)))
            lags, acf, pairs = density_autocorrelation(density, interval, ACF_MAX_LAG_FRACTION)
            tau_1e = first_1e_crossing(lags, acf)
            acf_rows.append(dict(run=name, folder=str(run["folder"]), start=start,
                                 discarded_time=run["discarded"][start], observations=len(density),
                                 sample_interval=interval, maximum_lag=float(lags[-1]),
                                 first_1e_time=tau_1e,
                                 status="constant_density" if not np.isfinite(acf[0]) else
                                        "crossing_resolved" if np.isfinite(tau_1e) else "crossing_not_resolved"))
            np.savetxt(output / f"run_{index+1:03d}_{start}_density_acf.csv",
                       np.c_[lags, acf, pairs], delimiter=",", header="lag,normalized_density_acf,valid_pairs", comments="")
            if np.isfinite(acf[0]):
                acf_axes[index, 0].plot(lags, acf, color=f"C{j}", label=start)
            else:
                acf_axes[index, 0].plot([], [], color=f"C{j}", label=f"{start}: constant density (ACF undefined)")
            notes.append(f"  {start}: density ACF first 1/e time={tau_1e:.6g}; maximum plotted lag={lags[-1]:g}")
            centres, means, se, duration, used = block_statistics(time, density, NUMBER_OF_BLOCKS)
            first, second = np.array_split(density, 2)
            row = dict(run=name, folder=str(run["folder"]), start=start,
                       beta=run["beta"], damping=run["damping"], dx=run["dx"], dt=run["dt"],
                       length=run["length"], discarded_time=run["discarded"][start],
                       rho=float(density.mean()), block_standard_error=se,
                       blocks=NUMBER_OF_BLOCKS, block_duration=duration,
                       samples_used_for_se=used, samples_unused_for_se=len(density) - used,
                       first_half_rho=float(first.mean()), second_half_rho=float(second.mean()),
                       kinetic_temperature=float(data[:, 2].mean()), target_temperature=1 / run["beta"])
            density_rows.append(row)
            for k, (centre, value) in enumerate(zip(centres, means)):
                block_rows.append(dict(run=name, start=start, block=k + 1,
                                       centre_time=float(centre), rho=float(value)))
            axes[index, 0].plot(centres, means, "o-", label=start)
            ax_density.errorbar(index + (j - 0.5) * 0.16, density.mean(), yerr=se,
                                fmt="o", capsize=5, color=f"C{j}", label=start if index == 0 else None)

            checks = []
            for count in sorted(set(BLOCK_COUNTS_TO_CHECK) | {NUMBER_OF_BLOCKS}):
                if count < 2 or len(density) // count < 2:
                    continue
                _, _, error, block_time, used_here = block_statistics(time, density, count)
                checks.append((block_time, error))
                check_rows.append(dict(run=name, start=start, blocks=count,
                                       block_duration=block_time, standard_error=error,
                                       samples_used=used_here))
            checks.sort()
            axes[index, 1].plot([x[0] for x in checks], [x[1] for x in checks], "o-", label=start)
            axes[index, 1].scatter([duration], [se], s=100, facecolors="none", edgecolors=f"C{j}")
            notes.append(f"  {start}: rho={density.mean():.8g}, estimated SE={se:.3g}; "
                         f"first/second half={first.mean():.8g}, {second.mean():.8g}; "
                         f"kinetic T={data[:, 2].mean():.6g}, target={1 / run['beta']:.6g}")

        axes[index, 0].set(title=f"{name}: {run['label']}", xlabel="Time since this start passed equilibration",
                           ylabel="Block mean detected density")
        axes[index, 1].set(title=f"{name}: uncertainty versus block duration",
                           xlabel="Block duration (longer blocks = fewer blocks)",
                           ylabel="Estimated standard error", xscale="log")
        for ax in axes[index]:
            ax.legend()
            ax.grid(alpha=0.2)
        acf_ax = acf_axes[index, 0]
        acf_ax.axhline(0, color="black", lw=0.8)
        acf_ax.axhline(np.exp(-1), color="0.5", ls=":", label="1/e")
        acf_ax.set(title=f"{name}: {run['label']}", xlabel="Time lag (simulation units)",
                   ylabel="Normalized density autocorrelation")
        acf_ax.legend()
        acf_ax.grid(alpha=0.2)

        gap, observed, predicted = run["spacing"].T
        rho = run["rho"]
        if rho > 0:
            u = 2 * rho * gap
            valid = (gap > run["width"]) & (u <= MAX_SCALED_GAP) & (predicted > 0)
            ax_shape.plot(u[valid], observed[valid] / (2 * rho)**2, label=name)
            ax_residual.plot(u[valid], 100 * (observed[valid] / predicted[valid] - 1), label=name)
        else:
            notes.append("  No detected walls: spacing comparison omitted.")
        notes.append("")

    ax_density.set_xticks(range(len(runs)), [f"Run {i + 1}\n{run['label'].replace(', ', chr(10))}" for i, run in enumerate(runs)])
    ax_density.set(ylabel="Mean detected density per species", title=f"Density comparison: +/- 1 estimated SE ({NUMBER_OF_BLOCKS} blocks)")
    ax_density.legend()
    ax_density.grid(axis="y", alpha=0.2)
    u_curve = np.linspace(0, MAX_SCALED_GAP, 400)
    ax_shape.plot(u_curve, np.exp(-u_curve), "k--", label="Prediction: exp(-u)")
    ax_shape.set(title="Spacing shapes at a common scale", xlabel="u = 2 rho s", ylabel="F(u) = f(s) / (2 rho)^2", xlim=(0, MAX_SCALED_GAP))
    ax_residual.axhline(0, color="black", linestyle="--")
    ax_residual.set(title="Spacing residuals (no uncertainty bands)", xlabel="u = 2 rho s",
                    ylabel="100 x (observed / predicted - 1) [%]", xlim=(0, MAX_SCALED_GAP))
    for ax in (ax_shape, ax_residual):
        ax.legend()
        ax.grid(alpha=0.2)
    fig_checks.suptitle(f"Density diagnostics: {NUMBER_OF_BLOCKS} blocks on the left; selected SE estimates circled on the right")
    fig_acf.suptitle("Memory of density fluctuations after equilibration")
    for fig, filename in ((fig_checks, "density_checks.png"), (fig_density, "density_comparison.png"),
                          (fig_spacing, "spacing_comparison.png"), (fig_acf, "density_autocorrelation.png")):
        fig.savefig(output / filename, dpi=170)
        plt.close(fig)
    save_table(output / "density_summary.csv", density_rows)
    save_table(output / "block_means.csv", block_rows)
    save_table(output / "blocking_check.csv", check_rows)
    save_table(output / "density_autocorrelation_summary.csv", acf_rows)
    notes.extend(skipped)
    (output / "analysis_notes.txt").write_text("\n".join(notes) + "\n", encoding="utf-8")
    print("\n".join(notes))
    print(f"\nSaved analysis of {len(runs)} runs to:\n{output}")


if __name__ == "__main__":
    # An optional folder argument is useful when running from a terminal.
    main(Path(sys.argv[1]).expanduser().resolve() if len(sys.argv) > 1 else RESULTS_DIR)
