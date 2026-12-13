
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from .lif_engine import run_lif


def _validate_inputs(nodes, repetitions):
    if repetitions < 2:
        raise ValueError("Use at least two repetitions.")

    if len(nodes) == 0:
        raise ValueError("The connectome contains no neurons.")


def _average(runs, key):
    return np.mean(
        np.stack([run[key] for run in runs]),
        axis=0,
    )


def run_paired_experiment(
    A_fast,
    A_da,
    nodes,
    base_cfg,
    dopamine_level=0.7,
    repetitions=10,
    baseline_level=1.0,
):
    _validate_inputs(nodes, repetitions)

    if not 0 <= dopamine_level <= 2:
        raise ValueError("Perturbation multiplier must be between 0 and 2.")

    if not 0 <= baseline_level <= 2:
        raise ValueError("Baseline multiplier must be between 0 and 2.")

    baseline_runs = []
    perturbed_runs = []

    for repetition in range(repetitions):
        seed = base_cfg.seed + repetition

        baseline_cfg = replace(
            base_cfg,
            seed=seed,
            dopamine_multiplier=float(baseline_level),
        )

        perturbed_cfg = replace(
            base_cfg,
            seed=seed,
            dopamine_multiplier=float(dopamine_level),
        )

        baseline_runs.append(
            run_lif(A_fast, A_da, baseline_cfg)
        )

        perturbed_runs.append(
            run_lif(A_fast, A_da, perturbed_cfg)
        )

    baseline_rates = _average(
        baseline_runs, "neuron_rate_hz"
    )

    perturbed_rates = _average(
        perturbed_runs, "neuron_rate_hz"
    )

    baseline_sd = np.std(
        np.stack([
            run["neuron_rate_hz"] for run in baseline_runs
        ]),
        axis=0,
        ddof=1,
    )

    perturbed_sd = np.std(
        np.stack([
            run["neuron_rate_hz"] for run in perturbed_runs
        ]),
        axis=0,
        ddof=1,
    )

    summary = pd.DataFrame({
        "neuron_id": nodes,
        "baseline_rate_hz": baseline_rates,
        "perturbed_rate_hz": perturbed_rates,
        "delta_rate_hz": perturbed_rates - baseline_rates,
        "baseline_sd_hz": baseline_sd,
        "perturbed_sd_hz": perturbed_sd,
    })

    summary["absolute_change_hz"] = (
        summary["delta_rate_hz"].abs()
    )

    summary = summary.sort_values(
        "absolute_change_hz",
        ascending=False,
    ).reset_index(drop=True)

    return {
        "baseline_runs": baseline_runs,
        "perturbed_runs": perturbed_runs,
        "summary": summary,

        "baseline_population_rate": _average(
            baseline_runs, "population_rate_hz"
        ),

        "perturbed_population_rate": _average(
            perturbed_runs, "population_rate_hz"
        ),

        "time_ms": baseline_runs[0]["time_ms"],
        "repetitions": int(repetitions),
        "baseline_level": float(baseline_level),
        "perturbation_level": float(dopamine_level),
    }


def run_dose_response(
    A_fast,
    A_da,
    nodes,
    base_cfg,
    levels=None,
    repetitions=5,
):
    _validate_inputs(nodes, repetitions)

    if levels is None:
        levels = [1.0, 0.8, 0.6, 0.4, 0.2, 0.0]

    levels = [float(level) for level in levels]

    if any(level < 0 or level > 2 for level in levels):
        raise ValueError("All multipliers must be between 0 and 2.")

    rows = []
    all_runs = {}

    for level in levels:
        runs = []

        for repetition in range(repetitions):
            cfg = replace(
                base_cfg,
                seed=base_cfg.seed + repetition,
                dopamine_multiplier=level,
            )

            runs.append(run_lif(A_fast, A_da, cfg))

        all_runs[level] = runs

        population_rates = [
            np.mean(run["population_rate_hz"])
            for run in runs
        ]

        da_currents = [
            run["mean_da_current"] for run in runs
        ]

        da_activity = [
            run["mean_da_activity"] for run in runs
        ]

        active_fractions = [
            run["active_fraction"] for run in runs
        ]

        rows.append({
            "dopamine_multiplier": level,
            "mean_population_rate_hz": float(
                np.mean(population_rates)
            ),
            "sd_population_rate_hz": float(
                np.std(population_rates, ddof=1)
            ) if repetitions > 1 else 0.0,
            "mean_da_current": float(np.mean(da_currents)),
            "mean_da_activity": float(np.mean(da_activity)),
            "active_fraction": float(np.mean(active_fractions)),
        })

    return {
        "dose_response": pd.DataFrame(rows),
        "runs": all_runs,
    }


def synchrony_index(spikes):
    if spikes.shape[1] < 2:
        return float("nan")

    active_columns = spikes.astype(float)
    variable = active_columns.std(axis=0) > 0

    if variable.sum() < 2:
        return float("nan")

    correlation = np.corrcoef(
        active_columns[:, variable].T
    )

    values = correlation[
        np.triu_indices_from(correlation, k=1)
    ]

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

    for column in baseline.columns:
        rows.append({
            "metric": column,
            "baseline_mean": float(baseline[column].mean()),
            "baseline_sd": float(baseline[column].std(ddof=1)),
            "perturbed_mean": float(perturbed[column].mean()),
            "perturbed_sd": float(perturbed[column].std(ddof=1)),
            "difference": float(
                perturbed[column].mean()
                - baseline[column].mean()
            ),
        })

    return pd.DataFrame(rows)



