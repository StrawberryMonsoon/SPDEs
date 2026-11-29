"""Checks for new measurement blocks and retrospective density autocorrelation."""
from contextlib import redirect_stdout
import csv
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import analyze_results as analysis
import equilibrium as model
import test_correlations


class BlockAndACFChecks(unittest.TestCase):
    def test_fft_acf_matches_direct_pairs_with_nonzero_mean(self):
        values = 20 + np.random.default_rng(10).normal(size=101)
        lag, acf, pairs = analysis.density_autocorrelation(values, 4.0)
        centred = values - values.mean()
        expected = [np.mean(centred[:len(values)-k]*centred[k:])/np.mean(centred**2)
                    for k in range(len(acf))]
        np.testing.assert_allclose(acf, expected, atol=1e-13)
        np.testing.assert_array_equal(lag, 4*np.arange(26))
        np.testing.assert_array_equal(pairs, 101-np.arange(26))

    def test_counts_and_density_have_the_same_acf(self):
        counts = np.random.default_rng(3).integers(400, 600, size=300)
        _, counts_acf, _ = analysis.density_autocorrelation(counts, 4)
        _, density_acf, _ = analysis.density_autocorrelation(counts/(2*51200), 4)
        np.testing.assert_allclose(counts_acf, density_acf, atol=1e-13)

    def test_constant_trace_and_unresolved_crossing(self):
        lag, acf, _ = analysis.density_autocorrelation(np.ones(40), 4)
        self.assertTrue(np.isnan(acf).all())
        self.assertTrue(np.isnan(analysis.first_1e_crossing(lag, acf)))
        self.assertTrue(np.isnan(analysis.first_1e_crossing(lag, np.ones_like(acf))))
        self.assertAlmostEqual(analysis.first_1e_crossing(lag, np.exp(-lag/20)), 20)

    def test_known_correlated_process(self):
        rng = np.random.default_rng(44)
        values = np.empty(40000)
        values[0] = rng.normal()/np.sqrt(1-0.9**2)
        for j in range(1, len(values)):
            values[j] = 0.9*values[j-1] + rng.normal()
        _, acf, _ = analysis.density_autocorrelation(values, 1, 0.005)
        np.testing.assert_allclose(acf[:11], 0.9**np.arange(11), atol=0.05)

    def test_saved_blocks_reconstruct_measurements_and_preserve_dynamics(self):
        with tempfile.TemporaryDirectory() as tmp, patch.multiple(model, LENGTH=128.,
                    SAMPLE_INTERVAL=1., CORRELATION_INTERVAL=1.):
            runners = []
            for block_time in (7., 10.):
                folder = Path(tmp)/str(block_time)
                (folder/"correlations").mkdir(parents=True)
                runner = model.Runner("mixed", np.random.default_rng(22), np.arange(320), np.arange(81), folder)
                with patch.object(model, "SPACING_BLOCK_TIME", block_time):
                    runner.collect(20., "equilibration")
                    self.assertFalse((folder/"spacing_blocks").exists())
                    runner.discarded = runner.time
                    runner.collect(20., "measurement")
                files = sorted((folder/"spacing_blocks").glob("*.npz"))
                counts, times, histograms, sizes, full = [], [], [], [], []
                previous_end = 20.
                for path in files:
                    with np.load(path, allow_pickle=False) as block:
                        self.assertEqual(float(block["begin"]), previous_end)
                        previous_end = float(block["end"])
                        self.assertEqual(block["histogram"].sum(), block["wall_counts"].sum())
                        self.assertGreater(float(block["times"][0]), float(block["begin"]))
                        self.assertEqual(float(block["times"][-1]), float(block["end"]))
                        histograms.append(block["histogram"])
                        counts.extend(block["wall_counts"])
                        times.extend(block["times"])
                        sizes.append(int(block["snapshots"]))
                        full.append(bool(block["full_block"]))
                np.testing.assert_array_equal(np.sum(histograms, axis=0), runner.histogram)
                np.testing.assert_array_equal(times, np.asarray(runner.trace)[-20:, 0])
                np.testing.assert_array_equal(counts, np.asarray(runner.trace)[-20:, 1])
                self.assertEqual(sizes, [7, 7, 6] if block_time == 7 else [10, 10])
                self.assertEqual(full, [True, True, False] if block_time == 7 else [True, True])
                with (folder/"mixed_blocks.csv").open() as f:
                    summaries = list(csv.DictReader(f))
                self.assertEqual(len(summaries), len(files))
                self.assertEqual(sum(int(row["total_wall_observations"]) for row in summaries), sum(counts))
                runners.append(runner)
            for attr in ("phi", "velocity", "force", "histogram", "trace"):
                np.testing.assert_array_equal(getattr(runners[0], attr), getattr(runners[1], attr))
            np.testing.assert_array_equal(runners[0].rng.random(10), runners[1].rng.random(10))

    def test_existing_run_without_block_files_still_gets_acf(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder, info = test_correlations.CorrelationChecks().run_synthetic(Path(tmp), "pass")
            # Distinct cutoffs; no block files. Add variation ONLY after each cutoff.
            for start in ("ordered", "mixed"):
                path = folder/f"{start}_trace.csv"
                trace = np.loadtxt(path, delimiter=",", skiprows=1)
                kept = trace[:, 0] > info["discarded_times"][start]
                trace[kept, 1] += 2*np.sin(np.arange(kept.sum())/3)
                np.savetxt(path, trace, delimiter=",", header="time,total_detected_walls,kinetic_temperature", comments="")
            with redirect_stdout(io.StringIO()):
                analysis.main(folder.parent)
            output = next((folder.parent/"analysis").iterdir())
            self.assertTrue((output/"density_autocorrelation.png").exists())
            for start in ("ordered", "mixed"):
                acf = np.loadtxt(output/f"run_001_{start}_density_acf.csv", delimiter=",", skiprows=1)
                self.assertEqual(acf[0, 2], 40)  # warm-up did not enter the ACF
                self.assertAlmostEqual(acf[0, 1], 1)


if __name__ == "__main__":
    unittest.main()
