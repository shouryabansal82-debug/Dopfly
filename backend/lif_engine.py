
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
import scipy.sparse as sp


@dataclass
class LIFConfig:
    duration_ms: float = 1000.0
    dt_ms: float = 1.0

    external_current: float = 18.0
    noise_std: float = 0.15

    synaptic_gain: float = 0.015

    dopamine_multiplier: float = 1.0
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

    def validate(self):
        if self.duration_ms <= 0 or self.dt_ms <= 0:
            raise ValueError("Duration and dt must be positive.")

        if self.tau_m_ms <= 0 or self.tau_syn_ms <= 0:
            raise ValueError("Time constants must be positive.")

        if self.dt_ms > self.tau_m_ms:
            raise ValueError("dt must not exceed tau_m_ms.")

        if self.noise_std < 0 or self.synaptic_gain < 0:
            raise ValueError("Noise and synaptic gain cannot be negative.")

        if not 0 <= self.dopamine_multiplier <= 2:
            raise ValueError("DA multiplier must be between 0 and 2.")

        if self.dopamine_gain < 0:
            raise ValueError("Dopamine gain cannot be negative.")

        if self.refractory_ms < 0:
            raise ValueError("Refractory period cannot be negative.")

        if self.learning_rate < 0:
            raise ValueError("Learning rate cannot be negative.")

        if self.weight_min < 0 or self.weight_min > self.weight_max:
            raise ValueError("Invalid weight limits.")


def run_lif(
    fast_matrix,
    da_matrix,
    config: LIFConfig,
    stimulus_indices=None,
    stimulus_amplitude=0.0,
    stimulus_start_ms=0.0,
    stimulus_end_ms=None,
):
    """
    Connectome-constrained leaky integrate-and-fire network.

    Matrix convention:
        rows = postsynaptic neurons
        columns = presynaptic neurons

    DA multiplier:
        1.0 = reference model contribution
        0.5 = half of reference model contribution
        0.0 = no DA-mediated current

    This is a simplified exploratory model, not a receptor-specific
    dopamine model or a validated disease model.
    """

    config.validate()

    fast = fast_matrix.copy().tocsr().astype(float)
    da = da_matrix.copy().tocsr().astype(float)

    if fast.shape != da.shape:
        raise ValueError("Fast and DA matrices must have equal shapes.")

    if fast.shape[0] != fast.shape[1]:
        raise ValueError("Connectivity matrices must be square.")

    n = fast.shape[0]

    if n == 0:
        raise ValueError("The network contains no neurons.")

    dt = float(config.dt_ms)
    steps = max(1, int(round(config.duration_ms / dt)))

    rng = np.random.default_rng(config.seed)

    voltage = np.full(n, config.leak_mv, dtype=float)
    refractory = np.zeros(n, dtype=int)

    fast_trace = np.zeros(n, dtype=float)
    da_trace = np.zeros(n, dtype=float)

    spikes = np.zeros((steps, n), dtype=np.uint8)
    voltage_history = np.zeros((steps, n), dtype=np.float32)

    fast_decay = np.exp(-dt / config.tau_syn_ms)
    da_decay = np.exp(-dt / (config.tau_syn_ms * 3.0))

    alpha_m = dt / config.tau_m_ms

    refractory_steps = max(
        0, int(round(config.refractory_ms / dt))
    )

    stimulus_mask = np.zeros(n, dtype=bool)

    if stimulus_indices is not None:
        indices = np.asarray(list(stimulus_indices), dtype=int)
        indices = indices[(indices >= 0) & (indices < n)]
        stimulus_mask[indices] = True

    stim_start = max(
        0, int(round(stimulus_start_ms / dt))
    )

    stim_end = (
        steps
        if stimulus_end_ms is None
        else min(steps, int(round(stimulus_end_ms / dt)))
    )

    if stim_end < stim_start:
        raise ValueError("Stimulus end must be after stimulus start.")

    plastic_fast = fast.copy()
    plastic_da = da.copy()

    fcoo = plastic_fast.tocoo()
    dcoo = plastic_da.tocoo()

    # Post-by-pre matrices:
    # row = post, col = pre.
    fast_post, fast_pre = fcoo.row, fcoo.col
    da_post, da_pre = dcoo.row, dcoo.col

    fast_values = fcoo.data.copy()
    da_values = dcoo.data.copy()

    pre_trace = np.zeros(n, dtype=float)
    post_trace = np.zeros(n, dtype=float)

    pre_decay = np.exp(-dt / 20.0)
    post_decay = np.exp(-dt / 20.0)

    plasticity_history = []

    da_activity_history = np.zeros(steps)
    da_current_history = np.zeros(steps)
    fast_current_history = np.zeros(steps)

    for t in range(steps):
        fast_trace *= fast_decay
        da_trace *= da_decay

        fast_current = np.asarray(
            plastic_fast @ fast_trace
        ).ravel()

        da_activity = np.asarray(
            plastic_da @ da_trace
        ).ravel()

        da_current = (
            config.dopamine_multiplier
            * config.dopamine_gain
            * config.dopamine_sign
            * da_activity
        )

        da_activity_history[t] = np.mean(np.abs(da_activity))
        da_current_history[t] = np.mean(np.abs(da_current))
        fast_current_history[t] = np.mean(np.abs(fast_current))

        if config.noise_std > 0:
            noise = rng.normal(0, config.noise_std, n)
        else:
            noise = np.zeros(n)

        stimulus = np.zeros(n, dtype=float)

        if (
            stim_start <= t < stim_end
            and np.any(stimulus_mask)
        ):
            stimulus[stimulus_mask] = stimulus_amplitude

        total_current = (
            config.external_current
            + stimulus
            + config.synaptic_gain * fast_current
            + da_current
            + noise
        )

        active = refractory <= 0

        voltage[active] += (
            -(voltage[active] - config.leak_mv)
            + total_current[active]
        ) * alpha_m

        refractory[refractory > 0] -= 1

        fired = (voltage >= config.threshold_mv) & active

        spikes[t, fired] = 1

        voltage[fired] = config.reset_mv
        refractory[fired] = refractory_steps

        fast_trace[fired] += 1.0
        da_trace[fired] += 1.0

        voltage_history[t] = voltage

        if config.plasticity:
            pre_trace *= pre_decay
            post_trace *= post_decay

            if np.any(fired):
                # Pair-based STDP:
                # potentiation: presynaptic trace + postsynaptic spike
                # depression: postsynaptic trace + presynaptic spike
                if fast_values.size:
                    delta = config.learning_rate * (
                        pre_trace[fast_pre] * fired[fast_post]
                        - post_trace[fast_post] * fired[fast_pre]
                    )

                    signs = np.sign(fast_values)

                    fast_values = signs * np.clip(
                        np.abs(fast_values) + delta,
                        config.weight_min,
                        config.weight_max,
                    )

                if da_values.size:
                    delta_da = config.learning_rate * (
                        pre_trace[da_pre] * fired[da_post]
                        - post_trace[da_post] * fired[da_pre]
                    )

                    signs_da = np.sign(da_values)

                    da_values = signs_da * np.clip(
                        np.abs(da_values)
                        + config.dopamine_multiplier * delta_da,
                        config.weight_min,
                        config.weight_max,
                    )

                pre_trace[fired] += 1.0
                post_trace[fired] += 1.0

                if fast_values.size:
                    plastic_fast = sp.coo_matrix(
                        (
                            fast_values,
                            (fast_post, fast_pre)
                        ),
                        shape=(n, n),
                    ).tocsr()

                if da_values.size:
                    plastic_da = sp.coo_matrix(
                        (
                            da_values,
                            (da_post, da_pre)
                        ),
                        shape=(n, n),
                    ).tocsr()

                plasticity_history.append({
                    "step": int(t),
                    "mean_fast_weight": (
                        float(np.mean(fast_values))
                        if fast_values.size else 0.0
                    ),
                    "mean_da_weight": (
                        float(np.mean(da_values))
                        if da_values.size else 0.0
                    ),
                })

    duration_seconds = steps * dt / 1000.0

    neuron_rates = spikes.sum(axis=0) / duration_seconds

    population_rate = (
        spikes.sum(axis=1) / n
    ) * (1000.0 / dt)

    return {
        "spikes": spikes,
        "voltage": voltage_history,

        "rates": neuron_rates,
        "neuron_rate_hz": neuron_rates,
        "population_rate_hz": population_rate,
        "time_ms": np.arange(steps) * dt,

        "mean_rate": float(np.mean(neuron_rates)),
        "mean_population_rate_hz": float(np.mean(population_rate)),
        "active_fraction": float(np.mean(neuron_rates > 0)),
        "total_spikes": int(spikes.sum()),

        "mean_da_activity": float(np.mean(da_activity_history)),
        "mean_da_current": float(np.mean(da_current_history)),
        "mean_fast_current": float(np.mean(fast_current_history)),

        "da_activity_history": da_activity_history,
        "da_current_history": da_current_history,
        "fast_current_history": fast_current_history,

        "da_matrix_nonzero": int(da.nnz),
        "fast_matrix_nonzero": int(fast.nnz),

        "fast_weights_initial": fast,
        "da_weights_initial": da,
        "fast_weights_final": plastic_fast,
        "da_weights_final": plastic_da,

        "plasticity_trace": plasticity_history,
        "config": asdict(config),
    }

