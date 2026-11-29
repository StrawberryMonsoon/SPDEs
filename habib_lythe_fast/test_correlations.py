"""Check correlation normalization, frozen fields, and adaptive output decisions."""
from contextlib import redirect_stdout
from dataclasses import replace
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import equilibrium as model
import analyze_results
from correlations import Window, spatial_products, temporal_products, compare, crossing


def stationary(begin=0, end=20, rho=0.02):
    distance = np.linspace(0, 256, 257)
    lag = np.arange(11, dtype=float)
    return Window(begin, end, distance, np.exp(-distance/40), lag,
                  np.exp(-lag/2), rho, 1/model.BETA, 0.0, 1.0)


class CorrelationChecks(unittest.TestCase):
    def test_spatial_fft_matches_periodic_direct_average(self):
        field = np.random.default_rng(2).normal(size=37)
        offsets = np.arange(37)
        direct = [np.mean(field*np.roll(field, -k)) for k in offsets]
        np.testing.assert_allclose(spatial_products(field, offsets), direct, atol=1e-14)

    def test_temporal_fft_matches_nonperiodic_all_origin_average(self):
        fields = np.random.default_rng(3).normal(size=(39, 7))
        direct = [np.mean(fields[:len(fields)-k]*fields[k:]) for k in range(20)]
        np.testing.assert_allclose(temporal_products(fields), direct, atol=1e-14)

    def test_frozen_domains_are_not_mistaken_for_decorrelation(self):
        rng = np.random.default_rng(4)
        fields = np.tile([-1., 1., -1., 1.], (200, 1)) + 0.05*rng.normal(size=(200, 4))
        correlation = temporal_products(fields)
        self.assertGreater(float((correlation/correlation[0]).min()), 0.98)

    def test_stationary_curves_pass_but_drift_memory_and_no_walls_fail(self):
        a = stationary()
        self.assertEqual(compare(a, a, model.LIMITS, model.BETA, 1024)[0], [])
        self.assertIn("density_change", compare(a, replace(a, rho=0.04), model.LIMITS, model.BETA, 1024)[0])
        frozen = replace(a, temporal=np.ones_like(a.temporal))
        self.assertIn("temporal_tail", compare(frozen, frozen, model.LIMITS, model.BETA, 1024)[0])
        empty = replace(a, rho=0.0)
        self.assertIn("too_few_walls", compare(empty, empty, model.LIMITS, model.BETA, 1024)[0])

    def test_crossing_censored_and_resolved(self):
        x = np.arange(21, dtype=float)
        self.assertAlmostEqual(crossing(x, np.exp(-x/5)), 5.0)
        self.assertTrue(np.isnan(crossing(x, np.ones_like(x))))

    def test_unresolved_memory_extends_windows_and_restarts_pass_streak(self):
        durations = []
        def collect(runner, duration, phase):
            durations.append(duration)
            window = stationary(runner.time, runner.time+duration)
            if duration == 20:
                window = replace(window, temporal=np.ones_like(window.temporal))
            runner.time += duration
            runner.history.append(window)
            return window
        with tempfile.TemporaryDirectory() as tmp, patch.multiple(model, LENGTH=1024.,
                    MIN_EQUILIBRATION_TIME=20., MAX_EQUILIBRATION_TIME=160.,
                    CORRELATION_WINDOW=20., MAX_CORRELATION_WINDOW=40.), \
                patch.object(model.Runner, "collect", collect), redirect_stdout(io.StringIO()):
            r = model.Runner("ordered", np.random.default_rng(5), np.arange(10), np.arange(10), Path(tmp))
            self.assertTrue(r.warm_up())
            self.assertEqual(durations, [20., 20., 40., 40., 40.])
            self.assertEqual(r.time, 160.)

    def test_seeded_starts_and_probe_stream_are_independent(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(model, "LENGTH", 128.):
            folder = Path(tmp)
            offsets = np.arange(20)
            children = np.random.SeedSequence(model.SEED).spawn(3)
            probes = np.random.default_rng(children[2]).choice(320, 20, replace=False)
            a = model.Runner("ordered", np.random.default_rng(children[0]), probes, offsets, folder)
            b = model.Runner("ordered", np.random.default_rng(children[0]), probes, offsets, folder)
            c = model.Runner("mixed", np.random.default_rng(children[1]), probes, offsets, folder)
            np.testing.assert_array_equal(a.velocity, b.velocity)
            self.assertFalse(np.array_equal(a.velocity, c.velocity))
            self.assertFalse(np.array_equal(a.phi, c.phi))

    def test_real_collector_excludes_warmup_and_counts_measurement_gaps(self):
        with tempfile.TemporaryDirectory() as tmp, patch.multiple(model, LENGTH=128.,
                    SAMPLE_INTERVAL=1., CORRELATION_INTERVAL=1.):
            folder = Path(tmp)
            (folder/"correlations").mkdir()
            runner = model.Runner("mixed", np.random.default_rng(22), np.arange(320), np.arange(81), folder)
            warm = runner.collect(20., "equilibration")
            self.assertEqual(runner.snapshots, 0)
            self.assertEqual(float(runner.histogram.sum()), 0.)
            runner.discarded = warm.end
            measured = runner.collect(20., "measurement")
            self.assertEqual(runner.snapshots, 20)
            self.assertEqual(runner.histogram.sum(), sum(row[1] for row in runner.trace[-20:]))
            self.assertGreater(runner.trace[-20][0], warm.end)
            self.assertEqual((measured.begin, measured.end), (20., 40.))
            self.assertEqual(runner.production_halves[0].end, runner.production_halves[1].begin)

    def run_synthetic(self, folder, mode):
        """Exercise decisions/output using controlled observations, NOT SPDE evidence."""
        for name in ("equilibrium.py", "correlations.py", "outputs.py"):
            shutil.copyfile(Path(model.__file__).with_name(name), folder/name)
        def collect(runner, duration, phase):
            begin = runner.time
            runner.time += duration
            rho = 0.04 if runner.name == "mixed" and begin == 0 else 0.02
            window = stationary(begin, runner.time, rho)
            if mode == "fail":
                window = replace(window, temporal=np.ones_like(window.temporal))
            if mode == "disagree" and runner.name == "mixed":
                window = replace(window, rho=0.04)
            if mode == "drift" and phase == "measurement":
                window = replace(window, rho=0.04)
            runner.history.append(window)
            rows = [[begin+j+1, window.rho*2*model.LENGTH, 1/model.BETA] for j in range(round(duration))]
            runner.trace.extend(rows)
            with (runner.output/f"{runner.name}_trace.csv").open("a") as f:
                np.savetxt(f, rows, delimiter=",")
            if phase == "measurement":
                runner.snapshots = len(rows)
                edges = np.linspace(0, model.LENGTH, len(runner.histogram)+1)
                rate = 2*window.rho
                runner.histogram = len(rows)*model.LENGTH*rate*(np.exp(-rate*edges[:-1])-np.exp(-rate*edges[1:]))
                runner.production_halves = (replace(window, end=begin+duration/2),
                                            replace(window, begin=begin+duration/2))
            return window
        settings = dict(__file__=str(folder/"equilibrium.py"), LENGTH=1024., DX=0.4,
                        SAMPLE_INTERVAL=1., CORRELATION_INTERVAL=1.,
                        MIN_EQUILIBRATION_TIME=20., MAX_EQUILIBRATION_TIME=100.,
                        CORRELATION_WINDOW=20., MAX_CORRELATION_WINDOW=20., MEASUREMENT_TIME=40.)
        with patch.multiple(model, **settings), patch.object(model.Runner, "collect", collect), redirect_stdout(io.StringIO()):
            output = model.main()
        return output, json.loads((output/"metadata.json").read_text())

    def test_distinct_cutoffs_and_analysis_compatibility(self):
        with tempfile.TemporaryDirectory() as tmp:
            output, info = self.run_synthetic(Path(tmp), "pass")
            self.assertEqual(info["status"], "checks_passed")
            self.assertEqual(info["discarded_times"], {"ordered": 60., "mixed": 80.})
            run = analyze_results.load_run(output)
            self.assertEqual(len(run["traces"]["ordered"]), 40)
            self.assertAlmostEqual(run["rho"], 0.02)
            self.assertTrue((output/"comparison.png").is_file())

    def test_failed_warmup_and_disagreement_prevent_measurement(self):
        for mode in ("fail", "disagree"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                output, info = self.run_synthetic(Path(tmp), mode)
                self.assertEqual(info["status"], "equilibration_not_validated")
                self.assertEqual(info["discarded_times"], {})
                self.assertFalse((output/"spacing.csv").exists())
                self.assertFalse((output/"spacing_unvalidated.csv").exists())

    def test_production_drift_is_not_exported_as_accepted_spacing(self):
        with tempfile.TemporaryDirectory() as tmp:
            output, info = self.run_synthetic(Path(tmp), "drift")
            self.assertEqual(info["status"], "production_not_validated")
            self.assertFalse((output/"spacing.csv").exists())
            self.assertTrue((output/"spacing_unvalidated.csv").exists())
            with self.assertRaises(ValueError):
                analyze_results.load_run(output)


if __name__ == "__main__":
    unittest.main()
