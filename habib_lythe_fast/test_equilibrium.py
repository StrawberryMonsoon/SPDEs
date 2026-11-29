"""Small numerical checks. Run: python -m unittest -v"""

import unittest
from unittest.mock import patch

import numpy as np

import equilibrium as model
from benchmark import advance_numpy


class NumericalChecks(unittest.TestCase):
    def test_compiled_steps_match_numpy_and_preserve_random_stream(self) -> None:
        for dt, dx, kappa in [(0.02, 0.4, 1.0), (0.01, 0.3, 0.5)]:
            initial = np.random.default_rng(8)
            phi = initial.normal(0.0, 0.8, 31)
            velocity = initial.normal(0.0, 0.2, phi.size)
            force = kappa * (np.roll(phi, 1) - 2 * phi + np.roll(phi, -1)) / dx**2
            force -= model.potential_derivative.py_func(phi)
            expected_rng = np.random.default_rng(91)
            actual_rng = np.random.default_rng(91)
            decay = float(np.exp(-dt))
            noise = float(np.sqrt((1 - decay**2) / (6 * dx)))
            args = (200, dt, dx, kappa, decay, noise)
            expected = advance_numpy(phi.copy(), velocity.copy(), force.copy(), *args, expected_rng)
            model.advance(phi, velocity, force, *args, actual_rng)
            for left, right in zip(expected, (phi, velocity, force)):
                np.testing.assert_allclose(left, right, rtol=1e-10, atol=1e-11)
            np.testing.assert_array_equal(expected_rng.random(8), actual_rng.random(8))

    def test_splitting_steps_into_observation_chunks_changes_nothing(self) -> None:
        phi = np.linspace(-1.0, 1.0, 32)
        velocity = np.zeros_like(phi)
        force = model.force(phi)
        whole = (phi.copy(), velocity.copy(), force.copy())
        chunks = (phi.copy(), velocity.copy(), force.copy())
        decay = float(np.exp(-model.DAMPING * model.DT))
        noise = float(np.sqrt((1 - decay**2) / (model.BETA * model.DX)))
        args = (model.DT, model.DX, model.KAPPA, decay, noise)
        model.advance(*whole, 100, *args, np.random.default_rng(2))
        rng = np.random.default_rng(2)
        for _ in range(4):
            model.advance(*chunks, 25, *args, rng)
        for left, right in zip(whole, chunks):
            np.testing.assert_array_equal(left, right)

    def test_potential_and_derivative(self) -> None:
        q = np.array([-1.3, -1.0, 0.0, 0.7, 1.0])
        h = 1e-5
        numerical = (model.potential(q + h) - model.potential(q - h)) / (2.0 * h)
        np.testing.assert_allclose(numerical, model.potential_derivative(q), atol=1e-8)
        np.testing.assert_allclose(model.potential(np.array([-1.0, 0.0, 1.0])), [-0.25, 0.0, -0.25])

    def test_no_walls_in_uniform_field(self) -> None:
        self.assertEqual(model.kink_positions(np.ones(100), 0.5, 4.0).size, 0)

    def test_well_separated_pair_including_periodic_boundary(self) -> None:
        phi = np.ones(100)
        phi[:50] = -1.0
        np.testing.assert_allclose(model.kink_positions(phi, 0.5, 4.0), [24.75, 49.75])

    def test_close_pair_is_rejected(self) -> None:
        phi = np.ones(100)
        phi[40:44] = -1.0
        self.assertEqual(model.kink_positions(phi, 0.5, 4.0).size, 0)

    def test_close_pair_across_boundary_is_rejected(self) -> None:
        phi = np.ones(100)
        phi[:2] = phi[-2:] = -1.0
        self.assertEqual(model.kink_positions(phi, 0.5, 4.0).size, 0)

    def test_rejected_crossings_still_exclude_neighbours(self) -> None:
        phi = np.ones(100)
        phi[20:22] = -1.0
        phi[24:60] = -1.0
        # Three nearby raw crossings must ALL be rejected, leaving one.
        # Do not force an even count: the paper's filter does not preserve it.
        np.testing.assert_allclose(model.kink_positions(phi, 0.5, 4.0), [29.75])

    def test_width_is_in_physical_units(self) -> None:
        for dx in (0.5, 0.25):
            x = dx * np.arange(round(50.0 / dx), dtype=np.float64)
            phi = np.where((x >= 10.0) & (x < 15.0), -1.0, 1.0)
            self.assertEqual(model.kink_positions(phi, dx, 4.0).size, 2)
            self.assertEqual(model.kink_positions(phi, dx, 6.0).size, 0)

    def test_population_density_solves_both_rate_equations(self) -> None:
        gamma, b, diffusion, alpha = 0.0001, 3.0, 0.2, 8.0
        rho = model.population_density(gamma, b, diffusion, alpha)
        paired, survivor = 2.0 * rho / 3.0, rho / 3.0
        self.assertAlmostEqual(gamma - 2.0 * alpha * diffusion * rho * paired / b, 0.0)
        self.assertAlmostEqual(diffusion * alpha**2 * rho**2 * (paired - 2.0 * survivor), 0.0)

    def test_default_kink_energy_and_constant_shift(self) -> None:
        expected = 1.0 / (model.BETA * model.DAMPING * (2.0 * np.sqrt(2.0) / 3.0))
        self.assertAlmostEqual(model.kink_diffusion(), expected, places=6)
        original = model.potential
        with patch.object(model, "potential", side_effect=lambda q: original(q) + 0.25):
            self.assertAlmostEqual(model.kink_diffusion(), expected, places=6)


if __name__ == "__main__":
    unittest.main()
