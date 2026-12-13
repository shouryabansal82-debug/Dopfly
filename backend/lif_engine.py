
from __future__ import annotations

from dataclasses import dataclass, asdict
import numpy as np
import scipy.sparse as sp


@dataclass
class LIFConfig:
    duration_ms: float = 300.0
    dt_ms: float = 1.0

    external_current: float = 18.0
    noise_std: float = 0.15

    synaptic_gain: float = 0.015

    dopamine_multiplier: float = 0.7
    dopamine_gain: float = 1.0
    dopamine_sign: float = 1.0

    tau_m_ms: float = 20.0
    tau_syn_ms: float = 5.0

    threshold_mv: float = -50.0
    reset_mv: float = -65.0
    leak_mv: float = -65.0

    refractory_ms: float = 2.0

    seed: int = 7

    plasticity: bool = False
    learning_rate: float = 0.0005
    weight_min: float = 0.0
    weight_max: float = 5.0

    # Matrix orientation:
    # post_by_pre: rows=postsynaptic, columns=presynaptic
    # pre_by_post: rows=presynaptic, columns=postsynaptic
    matrix_orientation: str = "post_by_pre"

    def validate(self):
        if self.duration_ms <= 0 or self.dt_ms <= 0:
            raise ValueError("Duration and timestep must be positive.")

        if self.tau_m_ms <= 0 or self.tau_syn_ms <= 0:
            raise ValueError("Time constants must be positive.")

        if self.dt_ms > self.tau_m_ms:
            raise ValueError("dt_ms should not exceed tau_m_ms.")

        if self.noise_std < 0 or self.synaptic_gain < 0:
            raise ValueError("Noise and gain cannot be negative.")

        if not 0 <= self.dopamine_multiplier <= 2:
            raise ValueError("DA multiplier must be between 0 and 2.")

        if self.weight_min > self.weight_max:
            raise ValueError("weight_min cannot exceed weight_max.")

        if self.matrix_orientation not in (
            "post_by_pre", "pre_by_post"
        ):
            raise ValueError("Invalid matrix_orientation.")


def _synaptic_input(matrix, trace, orientation):
    if orientation == "post_by_pre":
        return np.asarray(matrix @ trace).ravel()

    return np.asarray(matrix.T @ trace).ravel()


def run_lif(
    fast_matrix,
    da_matrix,
    config: LIFConfig,
    stimulus_indices=None,
    stimulus_amplitude=0.0,
    stimulus_start_ms=0.0,
    stimulus_end_ms=None,
):
    config.validate()

    if fast_matrix.shape != da_matrix.shape:
        raise ValueError("Fast and DA matrices must have identical shapes.")

    if fast_matrix.shape[0] != fast_matrix.shape[1]:
        raise ValueError("Connectivity matrices must be square.")

    rng = np.random.default_rng(config.seed)

    n = fast_matrix.shape[0]
    dt = config.dt_ms

    steps = max(
        1, int(round(config.duration_ms / dt))
    )

    fast = fast_matrix.copy().tocsr().astype(np.float64)
    da = da_matrix.copy().tocsr().astype(np.float64)

    # Keep original DA connectivity unchanged.
    plastic_fast = fast.copy()
    plastic_da = da.copy()

    voltage = np.full(
        n, config.leak_mv, dtype=np.float64
    )

    refractory = np.zeros(n, dtype=np.int32)

    fast_trace = np.zeros(n, dtype=np.float64)
    da_trace = np.zeros(n, dtype=np.float64)

    spikes = np.zeros((steps, n), dtype=np.uint8)
    voltage_hist = np.zeros(
        (steps, n), dtype=np.float32
    )

    fast_alpha = np.exp(-dt / config.tau_syn_ms)
    da_alpha = np.exp(-dt / (config.tau_syn_ms * 3.0))

    alpha_m = dt / config.tau_m_ms

    refractory_steps = max(
        1, int(round(config.refractory_ms / dt))
    )

    # Plasticity traces.
    pre_trace = np.zeros(n, dtype=np.float64)
    post_trace = np.zeros(n, dtype=np.float64)

    pre_decay = np.exp(-dt / 20.0)
    post_decay = np.exp(-dt / 20.0)

    fcoo = plastic_fast.tocoo()
    dcoo = plastic_da.tocoo()

    fr, fc = fcoo.row, fcoo.col
    dr, dc = dcoo.row, dcoo.col

    fv = fcoo.data.copy()
    dv = dcoo.data.copy()

    plasticity_trace = []

    # Stimulus configuration.
    stimulus_mask = np.zeros(n, dtype=bool)

    if stimulus_indices is not None:
        valid_idx = np.asarray(
            list(stimulus_indices), dtype=int
        )

        valid_idx = valid_idx[
            (valid_idx >= 0) & (valid_idx < n)
        ]

        stimulus_mask[valid_idx] = True

    stim_start = max(
        0, int(round(stimulus_start_ms / dt))
    )

    stim_end = (
        steps
        if stimulus_end_ms is None
        else min(
            steps,
            int(round(stimulus_end_ms / dt))
        )
    )

    # Diagnostics.
    da_activity_history = np.zeros(steps)
    da_current_history = np.zeros(steps)
    fast_current_history = np.zeros(steps)

    for t in range(steps):

        fast_trace *= fast_alpha
        da_trace *= da_alpha

        # Apply correct connectivity orientation.
        fast_current = _synaptic_input(
            plastic_fast,
            fast_trace,
            config.matrix_orientation
        )

        da_current_raw = _synaptic_input(
            plastic_da,
            da_trace,
            config.matrix_orientation
        )

        # DA modulation is applied independently
        # of the underlying connectivity matrix.
        da_current = (
            config.dopamine_multiplier
            * config.dopamine_gain
            * config.dopamine_sign
            * da_current_raw
        )

        da_activity_history[t] = np.mean(
            np.abs(da_current_raw)
        )

        da_current_history[t] = np.mean(
            np.abs(da_current)
        )

        fast_current_history[t] = np.mean(
            np.abs(fast_current)
        )

        noise = (
            rng.normal(0, config.noise_std, n)
            if config.noise_std > 0
            else np.zeros(n)
        )

        active = refractory <= 0

        stimulus = np.zeros(n, dtype=np.float64)

        if (
            stim_start <= t < stim_end
            and np.any(stimulus_mask)
        ):
            stimulus[stimulus_mask] = stimulus_amplitude

        total_current = (
            config.external_current
            + stimulus
            + config.synaptic_gain * fast_current
            + config.synaptic_gain * da_current
            + noise
        )

        # LIF membrane integration.
        voltage[active] += (
            -(voltage[active] - config.leak_mv)
            + total_current[active]
        ) * alpha_m

        refractory[refractory > 0] -= 1

        fired = (
            (voltage >= config.threshold_mv)
            & active
        )

        spikes[t, fired] = 1

        voltage[fired] = config.reset_mv
        refractory[fired] = refractory_steps

        # Update synaptic traces.
        fast_trace[fired] += 1.0
        da_trace[fired] += 1.0

        voltage_hist[t] = voltage

        # Optional plasticity.
        if config.plasticity and np.any(fired):

            pre_trace *= pre_decay
            post_trace *= post_decay

            if fr.size:
                delta = config.learning_rate * (
                    pre_trace[fr] * fired[fc]
                    - post_trace[fc] * fired[fr]
                )

                signs = np.sign(fv)

                magnitudes = np.clip(
                    np.abs(fv) + delta,
                    config.weight_min,
                    config.weight_max
                )

                fv = signs * magnitudes

            if dr.size:
                delta_da = config.learning_rate * (
                    pre_trace[dr] * fired[dc]
                    - post_trace[dc] * fired[dr]
                )

                dv = np.sign(dv) * np.clip(
                    np.abs(dv)
                    + config.dopamine_multiplier
                    * config.dopamine_gain
                    * delta_da,
                    config.weight_min,
                    config.weight_max
                )

            pre_trace[fired] += 1.0
            post_trace[fired] += 1.0

            plasticity_trace.append({
                "step": t,
                "mean_fast_weight": (
                    float(np.mean(fv))
                    if fv.size else 0.0
                ),
                "mean_da_weight": (
                    float(np.mean(dv))
                    if dv.size else 0.0
                )
            })

            if fr.size:
                plastic_fast = sp.coo_matrix(
                    (fv, (fr, fc)),
                    shape=(n, n)
                ).tocsr()

            if dr.size:
                plastic_da = sp.coo_matrix(
                    (dv, (dr, dc)),
                    shape=(n, n)
                ).tocsr()

    # Firing rates.
    duration_seconds = steps * dt / 1000.0

    rates = (
        spikes.sum(axis=0) / duration_seconds
    )

    population_rate = (
        spikes.sum(axis=1) / n
    ) * (1000.0 / dt)

    return {
        "spikes": spikes,
        "voltage": voltage_hist,
        "rates": rates,
        "population_rate_hz": population_rate,
        "time_ms": np.arange(steps) * dt,

        "mean_rate": float(np.mean(rates)),
        "mean_population_rate_hz": float(
            np.mean(population_rate)
        ),

        "active_fraction": float(
            np.mean(rates > 0)
        ),

        "total_spikes": int(spikes.sum()),

        "fast_weights_initial": fast,
        "da_weights_initial": da,
        "fast_weights_final": plastic_fast,
        "da_weights_final": plastic_da,

        "plasticity_trace": plasticity_trace,

        "mean_da_activity": float(
            np.mean(da_activity_history)
        ),

        "mean_da_current": float(
            np.mean(da_current_history)
        ),

        "mean_fast_current": float(
            np.mean(fast_current_history)
        ),

        "da_activity_history": da_activity_history,
        "da_current_history": da_current_history,
        "fast_current_history": fast_current_history,

        "da_matrix_nonzero": int(da.nnz),
        "fast_matrix_nonzero": int(fast.nnz),

        "dopamine_multiplier": float(
            config.dopamine_multiplier
        ),

        "config": asdict(config),
    }

