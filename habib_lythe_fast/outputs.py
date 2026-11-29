"""Plots and tables; no simulation or equilibration decisions happen here."""
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from correlations import crossing, tail


def save_outputs(folder, runners, info, population_density, kink_diffusion,
                 pair_rate, birth_separation, *, plot_only=False):
    length, beta = info["length"], info["beta"]
    accepted = info["status"] == "checks_passed"
    complete = all(r.production is not None for r in runners)
    title = str({"checks_passed": "Equilibration diagnostics passed",
             "running": "IN PROGRESS — checking equilibration",
             "measuring": "IN PROGRESS — collecting measurements; not yet validated",
             "equilibration_not_validated": "Equilibration not validated — no measurement",
             "production_not_validated": "Measurement drift/agreement checks failed",
             "quick_check_only": "QUICK SOFTWARE CHECK — not an equilibrium result",
             "interrupted_or_error": "Run interrupted — not validated"}.get(info["status"], info["status"]))
    if info.get("quick") and info["status"] in ("running", "measuring"):
        title = "QUICK SOFTWARE CHECK — in progress; not an equilibrium result"
    notes = [title, f"Status: {info['status']}; seed={info['seed']}",
             f"beta={beta:g}, damping={info['damping']:g}, L={length:g}, dx={info['dx']:g}, dt={info['dt']:g}",
             f"Requested measurement time per start={info['measurement_time']:g}",
             "Each start has its own discarded time, saved in metadata.json.",
             "Diagnostics use explicit tolerances; passing is evidence, not proof of equilibrium."]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), layout="constrained")
    ax_density, ax_spacing, ax_space, ax_time = axes.ravel()
    fig.suptitle(title, fontsize=15)
    table = []
    for index, runner in enumerate(runners):
        color = f"C{index}"
        trace = np.asarray(runner.trace)
        cutoff = runner.discarded
        notes.append(f"{runner.name}: discarded time = {cutoff if cutoff is not None else 'NOT ACCEPTED'}; "
                     f"final simulated time={runner.time:g}")
        if trace.size:
            # Average only for display, without mixing discarded/measurement data.
            keep = trace[:, 0] > cutoff if cutoff is not None else np.zeros(len(trace), dtype=bool)
            for measured, style in ((False, "--"), (True, "-")):
                section = trace[keep == measured]
                if not len(section):
                    continue
                chunks = np.array_split(section, min(120, len(section)))
                smooth = np.asarray([chunk.mean(axis=0) for chunk in chunks])
                ax_density.plot(smooth[:, 0], smooth[:, 1]/(2*length), style, color=color,
                                label=f"{runner.name}: {'measurement' if measured else 'discarded'}")
        if cutoff is not None:
            ax_density.axvline(cutoff, color=color, alpha=0.7, lw=1.3)
            notes.append(f"  {runner.name} measurement interval: ({cutoff:g}, "
                         f"{cutoff + info['measurement_time']:g}]")
        for window in runner.history:
            table.append(dict(start=runner.name, begin=window.begin, end=window.end,
                              phase="measurement" if window is runner.production else "equilibration",
                              rho=window.rho, kinetic_temperature=window.temperature,
                              mean_phi=window.mean_phi, mean_phi_squared=window.phi_squared,
                              spatial_1e_length=crossing(window.distance, window.spatial),
                              temporal_1e_time=crossing(window.lag, window.temporal),
                              spatial_tail=tail(window.spatial), temporal_tail=tail(window.temporal)))
        # Show the most recent two windows. All older curves are saved as CSVs.
        for j, window in enumerate(runner.history[-2:]):
            latest = window is runner.history[-1]
            label = f"{runner.name}: {window.begin:g}–{window.end:g}"
            for ax, x, y in ((ax_space, window.distance, window.spatial),
                              (ax_time, window.lag, window.temporal)):
                ax.plot(x, y, "-" if latest else "--", color=color,
                        alpha=1 if latest else 0.55, label=label)
        if runner.production is not None:
            p = runner.production
            notes.extend([f"  measured rho={p.rho:.9g}; kinetic T={p.temperature:.7g} (target {1/beta:.7g})",
                          f"  mean phi={p.mean_phi:.6g}; mean phi^2={p.phi_squared:.6g}",
                          f"  spatial 1/e length={crossing(p.distance, p.spatial):.6g}; "
                          f"temporal 1/e time={crossing(p.lag, p.temporal):.6g}",
                          f"  Odd accepted wall counts: {100*runner.odd_counts/max(1, runner.snapshots):.2f}%"])
    if table and not plot_only:
        with (folder / "equilibration_checks.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
    if complete:
        bins = np.linspace(0, length, len(runners[0].histogram)+1)
        mid, widths = (bins[:-1]+bins[1:])/2, np.diff(bins)
        snapshots = sum(r.snapshots for r in runners)
        rho = sum(r.production.rho*r.snapshots for r in runners)/snapshots
        observed = sum(r.histogram for r in runners)/(snapshots*length*widths)
        rate = 2*rho
        predicted = rate * (np.exp(-rate*bins[:-1])-np.exp(-rate*bins[1:]))/widths
        filename = "spacing.csv" if accepted else "spacing_unvalidated.csv"
        if not plot_only:
            np.savetxt(folder / filename, np.c_[mid, observed, predicted], delimiter=",",
                       header="separation,observed,predicted", comments="")
        for index, r in enumerate(runners):
            density = r.histogram/(r.snapshots*length*widths)
            ax_spacing.step(mid, density, where="mid", color=f"C{index}", alpha=0.8, label=f"SPDE: {r.name}")
        ax_spacing.plot(mid, predicted, color="black", label="Habib–Lythe: measured density")
        ax_spacing.axvline(info["kink_width"], color="0.5", ls=":", label="isolation distance")
        ax_spacing.set_xlim(0, min(length, 4/rate) if rate > 0 else length/4)
        ax_spacing.set_title("Equilibrium spacing shape" if accepted else "PROVISIONAL spacing — not validated")
        notes.extend([f"Pooled measured rho={rho:.9g}",
                      "Spacing prediction uses measured rho: its shape, not absolute density, is tested."])
        if accepted and pair_rate is not None:
            prediction = population_density(pair_rate, birth_separation, kink_diffusion())
            notes.append(f"Eq. (9) density from supplied Gamma and b, with profile-estimated D: {prediction:.9g}")
        else:
            notes.append("Eq. (9) absolute density NOT tested: no validated comparison with independent Gamma and b.")
    else:
        ax_spacing.set_title("Spacing comparison unavailable")
        ax_spacing.text(0.5, 0.5, "Measurement begins only after BOTH starts pass.\n"
                        "No complete, validated pair of measurements is available.",
                        ha="center", va="center", transform=ax_spacing.transAxes)
    cuts = ", ".join(f"{r.name}={r.discarded:g}" for r in runners if r.discarded is not None)
    ax_density.set(title="Discarded: dashed; measurement: solid" + (f"\nCutoffs: {cuts}" if cuts else ""),
                   xlabel="Simulation time (each start has its own clock)", ylabel="Detected density per species")
    ax_spacing.set(xlabel="Consecutive detected-wall separation", ylabel="Occurrences / (length × separation)")
    ax_space.set(title="Spatial correlation: latest two windows", xlabel="Distance r", ylabel="G(r) / G(0)")
    ax_time.set(title="Temporal correlation: latest two windows", xlabel="Time lag τ", ylabel="C(τ) / C(0)")
    for ax, limit in ((ax_space, info["limits"]["spatial_tail"]), (ax_time, info["limits"]["temporal_tail"])):
        ax.axhspan(-limit, limit, color="0.5", alpha=0.10)
        ax.axhline(0, color="0.5", lw=0.7)
    for ax in axes.ravel():
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=8)
        ax.grid(alpha=0.15)
    # Keep the last complete image if saving a refresh is interrupted.
    pending_plot = folder / ".comparison.tmp.png"
    fig.savefig(pending_plot, dpi=170)
    plt.close(fig)
    pending_plot.replace(folder / "comparison.png")
    if plot_only:
        return
    notes.extend(["", "The detector can discard real walls; this is not a topological count.",
                  "Nearby samples are correlated. Use analyze_results.py for density block-error estimates.",
                  "1/e scales describe first crossings, not fitted exponential scales or integrated correlation times.",
                  "NaN means no 1/e crossing was resolved, not a zero correlation length/time.",
                  "Shaded correlation bands mark the tail tolerance; only the last 20% of each curve is tested against it.",
                  "See each *_checks.json for decision metrics; metadata.json records between-start and measurement checks."])
    (folder / "summary.txt").write_text("\n".join(notes)+"\n", encoding="utf-8")
