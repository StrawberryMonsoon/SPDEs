"""Compare the original NumPy loop with the compiled loop at the actual grid size.

Run: python benchmark.py
This short timing experiment is NOT an equilibrium simulation.
"""
import platform
import time
import numba
import numpy as np
import equilibrium as model


def advance_numpy(phi, velocity, old_force, steps, dt, dx, kappa, decay, noise, rng):
    """Reference: the operations in the original NumPy time-stepping loop."""
    for _ in range(steps):
        velocity += 0.5 * dt * old_force
        phi += 0.5 * dt * velocity
        velocity = decay * velocity + noise * rng.standard_normal(phi.size)
        phi += 0.5 * dt * velocity
        laplacian = (np.roll(phi, 1) - 2.0 * phi + np.roll(phi, -1)) / dx**2
        old_force = kappa * laplacian - model.potential_derivative.py_func(phi)
        velocity += 0.5 * dt * old_force
    return phi, velocity, old_force


def main():
    n = round(model.LENGTH / model.DX)
    steps = 200
    decay = np.exp(-model.DAMPING * model.DT)
    noise = np.sqrt((1.0 - decay**2) / (model.BETA * model.DX))
    rng = np.random.default_rng(90)
    x = model.DX * np.arange(n)
    # Alternating signs and fluctuating values exercise the nonlinear force.
    initial_phi = np.tanh(3.0 * np.sin(x / 20.0)) + rng.normal(0.0, 0.1, n)
    initial_v = rng.normal(0.0, np.sqrt(1.0 / (model.BETA * model.DX)), n)
    initial_force = model.force(initial_phi)
    args = (steps, model.DT, model.DX, model.KAPPA, decay, noise)
    print(f"Python {platform.python_version()}, NumPy {np.__version__}, Numba {numba.__version__}")
    print(f"Grid: {n:,} sites; {steps} steps per trial; three alternating trials.", flush=True)
    model.advance(initial_phi.copy(), initial_v.copy(), initial_force.copy(),
                  0, model.DT, model.DX, model.KAPPA, decay, noise, np.random.default_rng(1))
    times: dict[str, list[float]] = {"NumPy": [], "Numba": []}
    final_states = {}
    for repeat in range(3):
        for name, solver in (("NumPy", advance_numpy), ("Numba", model.advance)):
            phi, velocity, force = initial_phi.copy(), initial_v.copy(), initial_force.copy()
            generator = np.random.default_rng(100 + repeat)
            t0 = time.perf_counter()
            result = solver(phi, velocity, force, *args, generator)
            times[name].append(time.perf_counter() - t0)
            final_states[name] = (phi, velocity, force) if result is None else result
            print(f"Trial {repeat + 1}, {name}: {times[name][-1]:.4f} s", flush=True)
        for old, new in zip(final_states["NumPy"], final_states["Numba"]):
            np.testing.assert_allclose(old, new, rtol=1e-10, atol=1e-11)
    slow, fast = (float(np.median(times[name])) for name in ("NumPy", "Numba"))
    total_steps = 2 * round((max(model.MIN_EQUILIBRATION_TIME, (model.REQUIRED_PASSES+1)*model.CORRELATION_WINDOW) + model.MEASUREMENT_TIME) / model.DT)
    print(f"Median speedup: {slow / fast:.2f}x")
    print("Short trajectories agree within rtol=1e-10, atol=1e-11 with identical random seeds.")
    print(f"Projected integration time at EARLIEST acceptance for BOTH starts: NumPy {slow * total_steps / steps / 3600:.2f} h; "
          f"Numba {fast * total_steps / steps / 3600:.2f} h.")
    print("Adaptive checks may require longer runs. Projection excludes diagnostics, compilation and output; thermals/load may change it.")


if __name__ == "__main__":
    main()
