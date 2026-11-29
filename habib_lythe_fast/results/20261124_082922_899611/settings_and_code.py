"""Adaptive equilibration checks for the periodic phi-four SPDE.
Run this file normally; --quick only checks software, not equilibrium.
"""
from pathlib import Path
from datetime import datetime
import argparse
import csv
import json
import shutil
import time
from typing import Any, Callable
import numpy as np
from numpy.typing import NDArray
from numba import njit
from correlations import Window, describe, compare, spatial_products
from outputs import save_outputs

FloatArray = NDArray[np.float64]

# ---------------------- PHYSICAL SETTINGS ----------------------
BETA = 6.0
DAMPING = 1.0
KAPPA = 1.0
LENGTH = 51200.0
DX = 0.25
DT = 0.02
SEED = 12345                    # same seed + settings reproduces a run
VACUUM = 1.0
KINK_WIDTH = 4.0                # detector exclusion distance, physical units
MIXED_DOMAIN_SIZE = 40.0        # many initial domains, rather than only 16
MEASUREMENT_TIME = 80000.0      # full duration AFTER both starts pass
SAMPLE_INTERVAL = 4.0
SPACING_BLOCK_TIME = 1000.0      # save small blocks; combine them later if needed


def potential(phi):
    return -0.5 * phi**2 + 0.25 * phi**4


@njit(cache=True)
def potential_derivative(phi):
    return -phi + phi**3         # change this along with potential


# -------------------- EQUILIBRATION SETTINGS --------------------
MIN_EQUILIBRATION_TIME = 20000.0
MAX_EQUILIBRATION_TIME = 500000.0   # per-start ceiling; measurement starts sooner if checks pass
CORRELATION_WINDOW = 10000.0       # compare consecutive, non-overlapping windows
MAX_CORRELATION_WINDOW = 80000.0   # automatically lengthen; resolves lags up to 40000
CORRELATION_INTERVAL = 20.0       # save correlation samples this often
SPATIAL_MAX_DISTANCE = 512.0
TEMPORAL_PROBES = 512             # fixed sampled positions; full field for spatial G
REQUIRED_PASSES = 2               # two stable transitions need at least 3 windows

# Absolute differences for normalized correlation curves; relative for density/power.
# These are practical tolerances, NOT significance levels or mathematical guarantees.
LIMITS = dict(spatial_change=0.08, temporal_change=0.10, density_change=0.10,
              field_power_change=0.10, field_mean_change=0.10,
              temperature_error=0.03, field_mean_size=0.20,
              spatial_tail=0.15, temporal_tail=0.20, minimum_walls=20)

# Optional population-density prediction, requiring independently supplied inputs.
PAIR_RATE: float | None = None
BIRTH_SEPARATION: float | None = None
# ----------------------------------------------------------------

def force(phi: FloatArray) -> FloatArray:
    laplacian = (np.roll(phi, 1) - 2.0 * phi + np.roll(phi, -1)) / DX**2
    return KAPPA * laplacian - potential_derivative(phi)


@njit(cache=True)
def advance(phi: FloatArray, velocity: FloatArray, old_force: FloatArray,
            steps: int, dt: float, dx: float, kappa: float, decay: float,
            noise: float, rng: np.random.Generator) -> None:
    """The same BAOAB steps, compiled and performed without temporary arrays.

    Finish updating ALL field sites before evaluating the new spatial force.
    Parameters are arguments, so changes are not frozen into compiled globals.
    The random generator is used serially; no shared parallel random state.
    """
    n = phi.size
    half_dt = 0.5 * dt
    for _ in range(steps):
        for i in range(n):
            v = velocity[i] + half_dt * old_force[i]
            p = phi[i] + half_dt * v
            v = decay * v + noise * rng.standard_normal()
            phi[i] = p + half_dt * v
            velocity[i] = v
        for i in range(n):
            left = n - 1 if i == 0 else i - 1
            right = 0 if i == n - 1 else i + 1
            laplacian = (phi[left] - 2.0 * phi[i] + phi[right]) / dx**2
            old_force[i] = kappa * laplacian - potential_derivative(phi[i])
            velocity[i] += half_dt * old_force[i]


def kink_positions(phi: FloatArray, dx: float, width: float) -> FloatArray:
    """Alexander–Habib–Kovner (1993), Sec. II: isolated zero crossings.

    Inspect the raw field, without smoothing. Reject every crossing with
    another crossing within `width` on either side, including across the
    periodic boundary. Interpolate positions linearly between grid points.
    Exactly zero grid values are assigned the nonnegative sign.
    """
    right = np.roll(phi, -1)
    cells = np.flatnonzero((phi >= 0.0) != (right >= 0.0))
    if cells.size == 0:
        return np.empty(0, dtype=np.float64)
    positions = dx * (cells + phi[cells] / (phi[cells] - right[cells]))
    length = phi.size * dx
    # Test against ALL raw crossings, not just the ones already accepted.
    gaps = np.diff(np.append(positions, positions[0] + length))
    isolated = (gaps > width) & (np.roll(gaps, 1) > width)
    return np.asarray(positions[isolated], dtype=np.float64)


def population_density(pair_rate: float, separation: float, diffusion: float,
                       alpha: float = 8.0) -> float:
    """Steady state of Habib–Lythe Eq. (9); rho counts ONE wall species."""
    if pair_rate < 0.0 or min(separation, diffusion, alpha) <= 0.0:
        raise ValueError("Use Gamma >= 0 and b, D, alpha > 0.")
    return float(np.sqrt(3.0 * separation * pair_rate / (4.0 * alpha * diffusion)))


def kink_diffusion() -> float:
    """Zero-temperature profile estimate; default: D = 1 / (beta eta E_k)."""
    q = np.linspace(-VACUUM, VACUUM, 4001)
    relative_v = potential(q) - potential(np.array([VACUUM]))[0]
    if float(relative_v.min()) < -1e-10:
        raise ValueError("VACUUM must locate a global potential minimum.")
    energy = float(np.trapezoid(np.sqrt(2.0 * KAPPA * np.maximum(relative_v, 0.0)), q))
    if energy <= 0.0:
        raise ValueError("A nonzero kink energy is required.")
    return KAPPA / (BETA * DAMPING * energy)


class Runner:
    """One start, with its own random stream, clock and diagnostic history."""
    def __init__(self, name, rng, probes, offsets, output):
        self.name, self.rng, self.probes = name, rng, probes
        self.offsets, self.output = offsets, output
        n = round(LENGTH / DX)
        x = DX * np.arange(n)
        self.phi = np.full(n, VACUUM, dtype=float)
        if name == "mixed":
            periods = max(1, round(LENGTH / (2 * MIXED_DOMAIN_SIZE)))
            wave_number = 2 * np.pi * periods / LENGTH
            self.phi = VACUUM * np.tanh(np.sin(wave_number*x + 0.2)
                                       / (wave_number * np.sqrt(2*KAPPA)))
        self.velocity = rng.normal(0, np.sqrt(1/(BETA*DX)), n)
        self.force = force(self.phi)
        self.time = 0.0
        self.window_time = CORRELATION_WINDOW
        self.history: list[Window] = []
        self.trace: list[list[float]] = []
        self.decisions: list[dict[str, Any]] = []
        self.histogram = np.zeros(round(LENGTH / 4.0))
        self.snapshots = self.odd_counts = 0
        self.block_number = 0
        self.discarded: float | None = None
        self.production: Window | None = None
        self.production_halves: tuple[Window, Window] | None = None
        self.refresh_plot: Callable[[], None] | None = None
        with (output / f"{name}_trace.csv").open("w") as f:
            f.write("time,total_detected_walls,kinetic_temperature\n")

    def save_spacing_block(self, bins, histogram, rows, begin):
        """Keep raw counts so longer blocks can be reconstructed without rerunning."""
        folder = self.output / "spacing_blocks"
        folder.mkdir(exist_ok=True)
        self.block_number += 1
        data = np.asarray(rows)
        counts = data[:, 1].astype(np.int64)
        end = float(data[-1, 0])
        full = len(rows) == round(SPACING_BLOCK_TIME / SAMPLE_INTERVAL)
        np.savez_compressed(folder / f"{self.name}_block_{self.block_number:04d}.npz",
                            bin_edges=bins, histogram=histogram, times=data[:, 0],
                            wall_counts=counts, begin=begin, end=end, snapshots=len(rows),
                            length=LENGTH, sample_interval=SAMPLE_INTERVAL, full_block=full)
        path = self.output / f"{self.name}_blocks.csv"
        new = not path.exists()
        with path.open("a", newline="") as f:
            writer = csv.writer(f)
            if new:
                writer.writerow(["block", "begin", "end", "snapshots", "total_wall_observations",
                                 "mean_walls", "rho", "full_block"])
            writer.writerow([self.block_number, begin, end, len(rows), int(counts.sum()),
                             float(counts.mean()), float(counts.mean()/(2*LENGTH)), int(full)])

    def collect(self, duration, phase):
        begin = self.time
        rows, fields, spatial, means = [], [], [], []
        decay = np.exp(-DAMPING*DT)
        noise = np.sqrt((1-decay**2)/(BETA*DX))
        steps = round(SAMPLE_INTERVAL / DT)
        every = round(CORRELATION_INTERVAL / SAMPLE_INTERVAL)
        bins = np.linspace(0, LENGTH, len(self.histogram)+1)
        block_histogram = np.zeros(len(self.histogram), dtype=np.int64)
        block_rows = []
        block_begin = begin
        block_samples = round(SPACING_BLOCK_TIME / SAMPLE_INTERVAL)
        total_samples = round(duration / SAMPLE_INTERVAL)
        last_update = time.perf_counter()
        with (self.output / f"{self.name}_trace.csv").open("a", newline="") as f:
            writer = csv.writer(f)
            for j in range(total_samples):
                advance(self.phi, self.velocity, self.force, steps, DT, DX, KAPPA, decay, noise, self.rng)
                self.time = begin + (j+1)*SAMPLE_INTERVAL
                if not np.all(np.isfinite(self.phi)):
                    raise RuntimeError("Field diverged: reduce DT and check the potential.")
                walls = kink_positions(self.phi, DX, KINK_WIDTH)
                row = [self.time, int(walls.size), DX*float(np.mean(self.velocity**2))]
                rows.append(row)
                self.trace.append(row)
                writer.writerow(row)
                if phase == "measurement":
                    self.snapshots += 1
                    self.odd_counts += int(walls.size % 2)
                    if walls.size:
                        gaps = np.diff(np.append(walls, walls[0]+LENGTH))
                        gap_counts = np.histogram(gaps, bins=bins)[0]
                        self.histogram += gap_counts
                        block_histogram += gap_counts
                    block_rows.append(row)
                    if len(block_rows) == block_samples or j == total_samples-1:
                        self.save_spacing_block(bins, block_histogram, block_rows, block_begin)
                        block_rows.clear()
                        block_histogram.fill(0)
                        block_begin = self.time
                if (j+1) % every == 0:
                    fields.append(self.phi[self.probes].copy())
                    spatial.append(spatial_products(self.phi, self.offsets))
                    means.append(float(self.phi.mean()))
                if time.perf_counter()-last_update > 30:
                    print(f"{self.name}: {phase}, t={self.time:g}, window ends at {begin+duration:g}", flush=True)
                    f.flush()
                    last_update = time.perf_counter()
        rows, fields, spatial, means = map(np.asarray, (rows, fields, spatial, means))
        window = describe(begin, self.time, fields, spatial, rows, means,
                          DX*self.offsets, CORRELATION_INTERVAL, LENGTH)
        self.history.append(window)
        tag = f"{self.name}_{phase}_{int(self.time):09d}"
        folder = self.output / "correlations"
        np.savetxt(folder / f"{tag}_spatial.csv", np.c_[window.distance, window.spatial],
                   delimiter=",", header="distance,normalized_G", comments="")
        np.savetxt(folder / f"{tag}_temporal.csv", np.c_[window.lag, window.temporal],
                   delimiter=",", header="lag,normalized_C", comments="")
        if phase == "measurement":
            halves = []
            for part in (0, 1):
                fs = slice(part*len(fields)//2, (part+1)*len(fields)//2)
                rs = slice(part*len(rows)//2, (part+1)*len(rows)//2)
                halves.append(describe(begin+part*duration/2, begin+(part+1)*duration/2,
                                       fields[fs], spatial[fs], rows[rs], means[fs],
                                       DX*self.offsets, CORRELATION_INTERVAL, LENGTH))
            self.production_halves = (halves[0], halves[1])
            for k, half in enumerate(halves):
                np.savetxt(folder / f"{tag}_half{k+1}_spatial.csv", np.c_[half.distance, half.spatial], delimiter=",", header="distance,normalized_G", comments="")
                np.savetxt(folder / f"{tag}_half{k+1}_temporal.csv", np.c_[half.lag, half.temporal], delimiter=",", header="lag,normalized_C", comments="")
        return window

    def warm_up(self):
        previous = self.history[-1] if self.history else None
        streak = 0
        while self.time + self.window_time <= MAX_EQUILIBRATION_TIME:
            current = self.collect(self.window_time, "equilibration")
            if self.refresh_plot is not None:
                self.refresh_plot()
            if previous is not None:
                reasons, errors = compare(previous, current, LIMITS, BETA, LENGTH)
                passed = not reasons and self.time >= MIN_EQUILIBRATION_TIME
                streak = streak+1 if passed else 0
                self.decisions.append(dict(time=self.time, window=self.window_time,
                                           passed=passed, consecutive_passes=streak,
                                           reasons=reasons, metrics=errors))
                (self.output / f"{self.name}_checks.json").write_text(json.dumps(self.decisions, indent=2))
                print(f"{self.name}: t={self.time:g}; passes={streak}/{REQUIRED_PASSES}; "
                      + (", ".join(reasons) if reasons else "window checks passed"), flush=True)
                if streak >= REQUIRED_PASSES:
                    return True
                # A short lag range cannot resolve a long memory. Extend the next
                # windows, without changing DT or treating a censored time as known.
                if "temporal_tail" in reasons and self.window_time < MAX_CORRELATION_WINDOW:
                    proposed = min(2*self.window_time, MAX_CORRELATION_WINDOW)
                    if self.time + (REQUIRED_PASSES+1)*proposed <= MAX_EQUILIBRATION_TIME:
                        self.window_time = proposed
                        previous = None
                        streak = 0
                        print(f"{self.name}: extending correlation windows to {proposed:g}.", flush=True)
                        continue
            previous = current
        return False


def validate():
    if not isinstance(SEED, int) or SEED < 0 or not isinstance(REQUIRED_PASSES, int) or REQUIRED_PASSES < 1 or not isinstance(TEMPORAL_PROBES, int) or TEMPORAL_PROBES < 2:
        raise ValueError("Use a nonnegative integer seed and positive check/probe counts.")
    if min(BETA, DAMPING, KAPPA, LENGTH, DX, DT, SAMPLE_INTERVAL, CORRELATION_INTERVAL,
           CORRELATION_WINDOW, MAX_CORRELATION_WINDOW, MEASUREMENT_TIME, MIXED_DOMAIN_SIZE, VACUUM,
           SPACING_BLOCK_TIME) <= 0:
        raise ValueError("Physical and time settings must be positive.")
    for value, unit in ((LENGTH, DX), (SAMPLE_INTERVAL, DT), (CORRELATION_INTERVAL, SAMPLE_INTERVAL),
                        (CORRELATION_WINDOW, CORRELATION_INTERVAL), (MAX_CORRELATION_WINDOW, CORRELATION_INTERVAL),
                        (MEASUREMENT_TIME, 2*CORRELATION_INTERVAL), (SPACING_BLOCK_TIME, SAMPLE_INTERVAL)):
        if not np.isclose(value/unit, round(value/unit), rtol=0, atol=1e-8):
            raise ValueError("Grid/time intervals must divide their respective lengths/durations exactly.")
    if CORRELATION_WINDOW < 8*CORRELATION_INTERVAL or MEASUREMENT_TIME < 16*CORRELATION_INTERVAL:
        raise ValueError("Need at least eight correlation samples in every diagnostic window/measurement half.")
    if not 0 < KINK_WIDTH < LENGTH/2 or SPATIAL_MAX_DISTANCE <= KINK_WIDTH:
        raise ValueError("Check KINK_WIDTH and SPATIAL_MAX_DISTANCE.")
    if not 0 <= MIN_EQUILIBRATION_TIME <= MAX_EQUILIBRATION_TIME or MAX_CORRELATION_WINDOW < CORRELATION_WINDOW:
        raise ValueError("Invalid equilibration/window limits.")
    if MAX_EQUILIBRATION_TIME < (REQUIRED_PASSES+1)*CORRELATION_WINDOW:
        raise ValueError("Maximum equilibration time is too short for the required checks.")
    if DT >= DX/np.sqrt(KAPPA):
        raise ValueError("Reduce DT below DX/sqrt(KAPPA) and check numerical convergence.")
    if (PAIR_RATE is None) != (BIRTH_SEPARATION is None):
        raise ValueError("Supply both PAIR_RATE and BIRTH_SEPARATION or leave both None.")
    if not all(np.isfinite(value) and value > 0 for value in LIMITS.values()):
        raise ValueError("Every diagnostic tolerance must be finite and positive.")
    if PAIR_RATE is not None and BIRTH_SEPARATION is not None:
        population_density(PAIR_RATE, BIRTH_SEPARATION, kink_diffusion())


def main(quick=False):
    global LENGTH, MIN_EQUILIBRATION_TIME, MAX_EQUILIBRATION_TIME
    global CORRELATION_WINDOW, MAX_CORRELATION_WINDOW, MEASUREMENT_TIME
    global SAMPLE_INTERVAL, CORRELATION_INTERVAL
    if quick:
        LENGTH = 128.0
        MIN_EQUILIBRATION_TIME, MAX_EQUILIBRATION_TIME = 20.0, 80.0
        CORRELATION_WINDOW, MAX_CORRELATION_WINDOW = 20.0, 20.0
        MEASUREMENT_TIME = 40.0
        SAMPLE_INTERVAL = CORRELATION_INTERVAL = 1.0
    validate()
    output = Path(__file__).resolve().parent / "results" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    (output / "correlations").mkdir(parents=True)
    for name in ("equilibrium.py", "correlations.py", "outputs.py"):
        shutil.copyfile(Path(__file__).with_name(name), output / ("settings_and_code.py" if name == "equilibrium.py" else name))
    streams = np.random.SeedSequence(SEED).spawn(3)
    n = round(LENGTH / DX)
    probes = np.sort(np.random.default_rng(streams[2]).choice(n, min(n, TEMPORAL_PROBES), replace=False))
    np.save(output / "temporal_probe_indices.npy", probes)
    max_offset = min(n//4, round(SPATIAL_MAX_DISTANCE / DX))
    offsets = np.unique(np.linspace(0, max_offset, min(257, max_offset+1)).astype(int))
    runners = [Runner(name, np.random.default_rng(stream), probes, offsets, output)
               for name, stream in zip(("ordered", "mixed"), streams[:2])]
    metadata: dict[str, Any] = dict(format_version=3, seed=SEED, beta=BETA, damping=DAMPING, kappa=KAPPA,
                    length=LENGTH, dx=DX, dt=DT, measurement_time=MEASUREMENT_TIME,
                    sample_interval=SAMPLE_INTERVAL, correlation_interval=CORRELATION_INTERVAL,
                    spacing_block_time=SPACING_BLOCK_TIME,
                    min_equilibration_time=MIN_EQUILIBRATION_TIME, max_equilibration_time=MAX_EQUILIBRATION_TIME,
                    initial_correlation_window=CORRELATION_WINDOW, max_correlation_window=MAX_CORRELATION_WINDOW,
                    mixed_domain_size=MIXED_DOMAIN_SIZE, kink_width=KINK_WIDTH, limits=LIMITS,
                    temporal_probes=len(probes), spatial_max_distance=float(DX*offsets[-1]),
                    required_passes=REQUIRED_PASSES, quick=quick, status="running", discarded_times={},
                    numpy_version=np.__version__, rng="PCG64; SeedSequence.spawn children 0,1; probes child 2")
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2))
    print(f"Seed={SEED}. Results: {output}\nCompiling solver on first use...", flush=True)
    def refresh_plot():
        # Plotting only: no random draws, simulation steps or saved-data changes.
        save_outputs(output, runners, metadata, population_density, kink_diffusion,
                     PAIR_RATE, BIRTH_SEPARATION, plot_only=True)
    for runner in runners:
        runner.refresh_plot = refresh_plot
    cross_history = []
    validated = False
    try:
        refresh_plot()
        print(f"Progress plot: {output / 'comparison.png'}", flush=True)
        while True:
            passed = [runner.warm_up() for runner in runners]
            if not all(passed):
                metadata["status"] = "equilibration_not_validated"
                break
            reasons, errors = compare(runners[0].history[-1], runners[1].history[-1], LIMITS, BETA, LENGTH)
            cross_history.append(dict(times=[r.time for r in runners], reasons=reasons, metrics=errors))
            if not reasons:
                for runner in runners:
                    runner.discarded = runner.time
                validated = True
                break
            print("Starts do not yet agree: " + ", ".join(reasons) + ". Continuing warm-up.", flush=True)
        if validated:
            metadata["discarded_times"] = {r.name:r.discarded for r in runners}
            metadata["status"] = "measuring"
            (output / "metadata.json").write_text(json.dumps(metadata, indent=2))
            refresh_plot()
            post_checks = {}
            for runner in runners:
                warm = runner.history[-1]
                runner.production = runner.collect(MEASUREMENT_TIME, "measurement")
                assert runner.production_halves is not None
                half_reasons, half_errors = compare(*runner.production_halves, LIMITS, BETA, LENGTH, require_decay=False)
                full_reasons, full_errors = compare(warm, runner.production, LIMITS, BETA, LENGTH)
                post_checks[runner.name] = dict(halves=half_reasons, warm_vs_measurement=full_reasons,
                                              half_metrics=half_errors, warm_vs_measurement_metrics=full_errors)
                refresh_plot()
            reasons, errors = compare(runners[0].production, runners[1].production, LIMITS, BETA, LENGTH)
            metadata["production_checks"] = post_checks
            metadata["production_between_starts"] = reasons
            metadata["production_between_start_metrics"] = errors
            good = not reasons and all(not v["halves"] and not v["warm_vs_measurement"] for v in post_checks.values())
            metadata["status"] = "checks_passed" if good else "production_not_validated"
    except (KeyboardInterrupt, Exception) as error:
        metadata["status"] = "interrupted_or_error"
        metadata["error"] = str(error) or "KeyboardInterrupt"
        raise
    finally:
        metadata["between_start_checks"] = cross_history
        metadata["end_times"] = {r.name:r.time for r in runners}
        if quick:
            metadata["status"] = "quick_check_only"
        (output / "metadata.json").write_text(json.dumps(metadata, indent=2))
        save_outputs(output, runners, metadata, population_density, kink_diffusion, PAIR_RATE, BIRTH_SEPARATION)
    print(f"\n{metadata['status']}. Inspect comparison.png, summary.txt and correlations/.\n{output}")
    print(f"Saved comparison plot: {output / 'comparison.png'}", flush=True)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true")
    main(parser.parse_args().quick)
