# Kink dynamics in the stochastic φ⁴ field

**Can a model that predicts the spacing between kinks also explain how they move and disappear?**

On a ring, the field fluctuates between $\phi = -1$ and $\phi = +1$. Moving along the ring, an upward zero crossing marks a **kink** and a downward crossing an **antikink**.

![A positive domain forms inside a negative one. A field profile through the domain shows the two zero crossings.](SPDE_README/figures/pair.png)

*Overdamped pilot at $\beta=6$. Time runs upward. The white curves trace zeros of the smoothed field. The central pair encloses a positive domain from $t=306.8$ to $319.0$. The right panel shows the dashed slice.*

## Equilibrium spacing

We integrated the underdamped Langevin equation with **BAOAB** on a ring of length $51{,}200$. We compared ordered and mixed starts using block averages and field correlations. The two largest eigenvalues of the lattice transfer operator gave an independent prediction for the correlation length $\xi=h/\log(\lambda_0/\lambda_1)$ at grid spacing $h$.

![Four rescaled spacing curves closely follow an exponential. The residuals show an excess of the shortest gaps.](SPDE_README/figures/spacing_comparison.png)

*Runs 1–4 show the baseline, lower temperature, finer spatial grid and smaller time step. Each gap $s$ is scaled by the measured mean gap, so $u=2\bar\rho s$, where $\bar\rho$ is the density per species.*

The curves follow $e^{-u}$ closely, with a 10–15% excess in the shortest retained bin. Refining $h$ from 0.4 to 0.25 lowered the detected density by **7.6%**. The rescaled curves test the shape of the spacing distribution. They cannot independently predict the wall count.

## Tracking births and collisions

For the tracking study, we dropped inertia and rescaled time. At inverse temperature $\beta$, the field evolves according to

$$
\partial_t\phi=\partial_{xx}\phi+\phi-\phi^3+\sqrt{2/\beta}\,\eta(x,t),
$$

where $\eta$ is space–time white noise. Each **Euler–Maruyama** step adds independent noise at each site with standard deviation $\sqrt{2\Delta t/(\beta h)}$. We smooth the field with a Gaussian of width $\sigma$, interpolate its zero crossings and track each wall and its original partner across the periodic boundary. Ambiguous histories remain unclassified.

![Across nine detector settings, the mean wall count changes little while the number of observed births depends strongly on the sampling interval.](SPDE_README/figures/sensitivity.png)

*On one pilot path at $\sigma=1$, halving the observation interval raised the birth count from **432 to 631**. Only **27** and **28** pairs, respectively, reached a separation of four units.*

The physical nucleation rate remains unresolved. We used the four-unit cutoff only to check sensitivity.

## What the temperature study will test

A **paired** wall becomes a **survivor** when its original partner annihilates with another wall. Their densities are $n_p$ and $n_s$, respectively. At nonzero equilibrium, [Habib and Lythe’s Eq. (9)](https://arxiv.org/pdf/cond-mat/9911228#page=4) predicts $n_p=2n_s$, so **two-thirds of the population should be paired**.

Across $\beta\in\{6,6.5,7\}$ we hold $L=10{,}240$ fixed. We will test that prediction, measure population relaxation, and estimate diffusivity from the slope of $\mathrm{MSD}(\tau)\approx 2D\tau$ for continuously tracked walls. Whether [equilibrium lattice corrections](https://arxiv.org/abs/hep-lat/9903007) also improve these dynamical measurements remains open.

To reproduce the detector comparison, run `python run.py validate` from the `overdamped_kinks` directory.
