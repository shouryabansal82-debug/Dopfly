
from __future__ import annotations

from dataclasses import replace
import numpy as np
import pandas as pd

from .lif_engine import run_lif, LIFConfig


def run_paired_experiment(
    A_fast,
    A_da,
    nodes,
    base_cfg,
    dopamine_level=0.7,
    repetitions=10,
    baseline_level=1.0,
):
    if repetitions < 2:
        raise ValueError("Use at least two repetitions.")

    baseline_runs = []
    perturbed_runs = []

    for r in range(repetitions):

        seed = base_cfg.seed + r

        baseline_cfg = replace(
            base_cfg,
            seed=seed,
            dopamine_multiplier=baseline_level
        )

        perturbed_cfg = replace(
            base_cfg,
            seed=seed,
            dopamine_multiplier=dopamine_level
        )

        baseline_runs.append(
            run_lif(A_fast, A_da, baseline_cfg)
        )

        perturbed_runs.append(
            run_lif(A_fast, A_da, perturbed_cfg)
        )

    def average(key, runs):
        return np.mean(
            np.stack([run[key] for run in runs]),
            axis=0
        )

    baseline_rates = average("neuron_rate_hz", baseline_runs)
    perturbed_rates = average("neuron_rate_hz", perturbed_runs)

    baseline_sd = np.std(
        np.stack([x["neuron_rate_hz"] for x in baseline_runs]),
        axis=0,
        ddof=1
    )

    perturbed_sd = np.std(
        np.stack([x["neuron_rate_hz"] for x in perturbed_runs]),
        axis=0,
        ddof=1
    )

    summary = pd.DataFrame({
        "neuron_id": nodes,
        "baseline_rate_hz": baseline_rates,
        "perturbed_rate_hz": perturbed_rates,
        "delta_rate_hz": perturbed_rates - baseline_rates,
        "baseline_sd_hz": baseline_sd,
        "perturbed_sd_hz": perturbed_sd,
    })

    summary["absolute_change_hz"] = summary["delta_rate_hz"].abs()

    summary = summary.sort_values(
        "absolute_change_hz",
        ascending=False
    ).reset_index(drop=True)

    return {
        "baseline_runs": baseline_runs,
        "perturbed_runs": perturbed_runs,
        "summary": summary,

        "baseline_population_rate": average(
            "population_rate_hz", baseline_runs
        ),

        "perturbed_population_rate": average(
            "population_rate_hz", perturbed_runs
        ),

        "time_ms": baseline_runs[0]["time_ms"],
        "repetitions": repetitions,
        "baseline_level": baseline_level,
        "perturbation_level": dopamine_level,
    }


def run_dose_response(
    A_fast,
    A_da,
    nodes,
    base_cfg,
    levels=None,
    repetitions=5,
):
    """
    Run matched-seed simulations across DA multipliers.
    Returns a dose-response summary and individual runs.
    """

    if levels is None:
        levels = [1.0, 0.8, 0.6, 0.4, 0.2, 0.0]

    rows = []
    all_runs = {}

    for level in levels:

        runs = []

        for r in range(repetitions):

            cfg = replace(
                base_cfg,
                seed=base_cfg.seed + r,
                dopamine_multiplier=float(level)
            )

            runs.append(
                run_lif(A_fast, A_da, cfg)
            )

        all_runs[float(level)] = runs

        rates = [
            np.mean(x["population_rate_hz"])
            for x in runs
        ]

        da_currents = [
            x["mean_da_current"] for x in runs
        ]

        da_activity = [
            x["mean_da_activity"] for x in runs
        ]

        active_fraction = [
            x["active_fraction"] for x in runs
        ]

        rows.append({
            "dopamine_multiplier": float(level),
            "mean_population_rate_hz": float(np.mean(rates)),
            "sd_population_rate_hz": float(np.std(rates, ddof=1))
                if repetitions > 1 else 0.0,
            "mean_da_current": float(np.mean(da_currents)),
            "mean_da_activity": float(np.mean(da_activity)),
            "active_fraction": float(np.mean(active_fraction)),
        })

    return {
        "dose_response": pd.DataFrame(rows),
        "runs": all_runs,
    }


def synchrony_index(spikes):

    if spikes.shape[1] < 2:
        return float("nan")

    x = spikes.astype(float)
    keep = x.std(axis=0) > 0

    if keep.sum() < 2:
        return float("nan")

    c = np.corrcoef(x[:, keep].T)
    values = c[np.triu_indices_from(c, k=1)]

    return float(np.nanmean(values))


def experiment_metrics(result):

    def calculate(runs):

        rows = []

        for run in runs:

            rows.append({
                "mean_population_rate_hz": float(
                    np.mean(run["population_rate_hz"])
                ),

                "population_rate_sd_hz": float(
                    np.std(run["population_rate_hz"])
                ),

                "active_neurons_fraction": float(
                    run["active_fraction"]
                ),

                "synchrony_index": synchrony_index(
                    run["spikes"]
                ),

                "mean_da_current": float(
                    run["mean_da_current"]
                ),

                "mean_da_activity": float(
                    run["mean_da_activity"]
                ),
            })

        return pd.DataFrame(rows)

    baseline = calculate(result["baseline_runs"])
    perturbed = calculate(result["perturbed_runs"])

    rows = []

    for col in baseline.columns:

        rows.append({
            "metric": col,
            "baseline_mean": baseline[col].mean(),
            "baseline_sd": baseline[col].std(ddof=1),
            "perturbed_mean": perturbed[col].mean(),
            "perturbed_sd": perturbed[col].std(ddof=1),
            "difference": (
                perturbed[col].mean() - baseline[col].mean()
            )
        })

    return pd.DataFrame(rows)
