
from pathlib import Path
import io
import json
import zipfile

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from backend.connectome import (
    load_edges,
    build_matrices,
    edge_summary
)

from backend.lif_engine import LIFConfig

from backend.experiments import (
    run_paired_experiment,
    run_dose_response,
    experiment_metrics
)


st.set_page_config(
    page_title="DopaFly Research Workbench",
    page_icon="🧠",
    layout="wide"
)

st.title("🧠 DopaFly Research Workbench")

st.caption(
    "Connectome-constrained computational investigation "
    "of dopaminergic network modulation"
)

st.warning(
    "Research prototype only. Outputs are simulated LIF predictions, "
    "not measured physiology, clinical outcomes or validated "
    "Parkinson's disease predictions."
)


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.header("1. Connectome data")

    uploaded = st.file_uploader(
        "Upload FlyWire edge CSV",
        type=["csv"]
    )

    default_path = (
        Path(__file__).parent / "data" / "connections.csv"
    )

    use_sample = st.checkbox(
        "Use included example edge export",
        value=default_path.exists()
    )

    max_nodes = st.slider(
        "Maximum neurons",
        50, 500, 250, 25
    )

    st.divider()
    st.header("2. LIF parameters")

    duration = st.slider(
        "Duration (ms)", 200, 3000, 1000, 100
    )

    dt = st.select_slider(
        "Time step (ms)",
        options=[0.25, 0.5, 1.0, 2.0],
        value=1.0
    )

    tau = st.slider(
        "Membrane time constant (ms)",
        5, 50, 20
    )

    current = st.slider(
        "External drive",
        0.0, 30.0, 18.0, 0.5
    )

    noise = st.slider(
        "Input noise SD",
        0.0, 5.0, 0.15, 0.05
    )

    syn_gain = st.slider(
        "Fast synaptic gain",
        0.0, 1.0, 0.015, 0.005
    )

    da_gain = st.slider(
        "DA modulation gain",
        0.0, 5.0, 1.0, 0.1
    )

    da_sign = st.selectbox(
        "Assumed DA effect sign",
        [1, -1],
        format_func=lambda x:
            "Increase excitability (+)"
            if x == 1 else "Decrease excitability (-)"
    )


# --------------------------------------------------
# LOAD CONNECTOME
# --------------------------------------------------

try:

    if uploaded is not None:
        edges = load_edges(uploaded)

    elif use_sample and default_path.exists():
        edges = load_edges(default_path)

    else:
        st.info("Upload a connectome CSV to begin.")
        st.stop()

    nodes, A_fast, A_da, used_edges = build_matrices(
        edges,
        max_neurons=max_nodes
    )

except Exception as exc:

    st.error(f"Dataset error: {exc}")
    st.stop()


summary = edge_summary(edges)

c1, c2, c3, c4 = st.columns(4)

c1.metric("Edge records", f"{summary['edge_records']:,}")
c2.metric("Observed neurons", f"{summary['unique_neurons']:,}")
c3.metric("Model neurons", f"{len(nodes):,}")
c4.metric("DA-labelled connections", f"{A_da.nnz:,}")


if A_da.nnz == 0:
    st.error(
        "No dopamine-labelled connections were identified. "
        "DA perturbation cannot influence this network until "
        "appropriate transmitter annotations are available."
    )


# --------------------------------------------------
# TABS
# --------------------------------------------------

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Experiment design",
    "Neurodynamics",
    "Circuit explorer",
    "Biological interpretation",
    "Export"
])


# --------------------------------------------------
# EXPERIMENT DESIGN
# --------------------------------------------------

with tab1:

    st.subheader("Paired DA perturbation")

    a, b, c = st.columns(3)

    with a:
        da_level = st.slider(
            "Perturbed DA multiplier",
            0.0, 1.5, 0.5, 0.05
        )

    with b:
        repetitions = st.select_slider(
            "Independent repetitions",
            options=[2, 5, 10, 20],
            value=5
        )

    with c:
        seed = st.number_input(
            "Random seed",
            min_value=0,
            max_value=100000,
            value=7
        )

    st.write(
        f"Reference: **1.00** | "
        f"Perturbed: **{da_level:.2f}** | "
        f"Repetitions: **{repetitions}**"
    )

    run_button = st.button(
        "Run paired experiment",
        type="primary"
    )

    dose_button = st.button(
        "Run complete DA dose-response"
    )

    cfg = LIFConfig(
        duration_ms=float(duration),
        dt_ms=float(dt),
        tau_m_ms=float(tau),
        external_current=float(current),
        noise_std=float(noise),
        synaptic_gain=float(syn_gain),
        dopamine_gain=float(da_gain),
        dopamine_sign=float(da_sign),
        seed=int(seed)
    )

    if run_button:

        with st.spinner("Running paired simulations..."):

            result = run_paired_experiment(
                A_fast,
                A_da,
                nodes,
                cfg,
                dopamine_level=float(da_level),
                repetitions=int(repetitions)
            )

            metrics = experiment_metrics(result)

            st.session_state["result"] = result
            st.session_state["metrics"] = metrics
            st.session_state["config"] = cfg.__dict__.copy()

        st.success("Paired simulation completed.")

    if dose_button:

        with st.spinner("Running DA dose-response simulations..."):

            dose = run_dose_response(
                A_fast,
                A_da,
                nodes,
                cfg,
                levels=[1.0, 0.8, 0.6, 0.4, 0.2, 0.0],
                repetitions=int(repetitions)
            )

            st.session_state["dose"] = dose

        st.success("Dose-response simulations completed.")

    if "result" in st.session_state:

        r = st.session_state["result"]

        st.subheader("Paired experiment metrics")

        st.dataframe(
            st.session_state["metrics"],
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "Download neuron-level results",
            r["summary"].to_csv(index=False).encode(),
            "dopafly_neuron_results.csv",
            "text/csv"
        )

        st.subheader("DA pathway diagnostics")

        base_run = r["baseline_runs"][0]
        pert_run = r["perturbed_runs"][0]

        d1, d2, d3 = st.columns(3)

        d1.metric(
            "Reference DA current",
            f"{base_run['mean_da_current']:.6f}"
        )

        d2.metric(
            "Perturbed DA current",
            f"{pert_run['mean_da_current']:.6f}"
        )

        d3.metric(
            "DA matrix connections",
            f"{base_run['da_matrix_nonzero']:,}"
        )

        st.caption(
            "At a zero DA multiplier, mean DA current must be zero. "
            "This does not guarantee a change in firing rate."
        )

    if "dose" in st.session_state:

        st.divider()
        st.subheader("DA dose-response")

        dose_df = st.session_state["dose"]["dose_response"]

        fig = go.Figure()

        fig.add_trace(
            go.Scatter(
                x=dose_df["dopamine_multiplier"],
                y=dose_df["mean_population_rate_hz"],
                error_y=dict(
                    type="data",
                    array=dose_df["sd_population_rate_hz"],
                    visible=True
                ),
                mode="lines+markers",
                name="Population firing rate"
            )
        )

        fig.update_layout(
            xaxis_title="DA modulation multiplier",
            yaxis_title="Mean population firing rate (Hz)",
            xaxis_autorange="reversed"
        )

        st.plotly_chart(fig, use_container_width=True)

        st.dataframe(
            dose_df,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "Download dose-response CSV",
            dose_df.to_csv(index=False).encode(),
            "dopafly_dose_response.csv",
            "text/csv"
        )


# --------------------------------------------------
# NEURODYNAMICS
# --------------------------------------------------

with tab2:

    st.subheader("Network neurodynamics")

    if "result" not in st.session_state:

        st.info("Run a paired experiment first.")

    else:

        r = st.session_state["result"]

        fig = go.Figure()

        fig.add_trace(
            go.Scatter(
                x=r["time_ms"],
                y=r["baseline_population_rate"],
                name="Reference"
            )
        )

        fig.add_trace(
            go.Scatter(
                x=r["time_ms"],
                y=r["perturbed_population_rate"],
                name="DA perturbed"
            )
        )

        fig.update_layout(
            xaxis_title="Time (ms)",
            yaxis_title="Population firing rate (Hz)"
        )

        st.plotly_chart(fig, use_container_width=True)

        st.subheader("DA current over time")

        base = r["baseline_runs"][0]
        pert = r["perturbed_runs"][0]

        da_fig = go.Figure()

        da_fig.add_trace(
            go.Scatter(
                x=r["time_ms"],
                y=base["da_current_history"],
                name="Reference DA current"
            )
        )

        da_fig.add_trace(
            go.Scatter(
                x=r["time_ms"],
                y=pert["da_current_history"],
                name="Perturbed DA current"
            )
        )

        da_fig.update_layout(
            xaxis_title="Time (ms)",
            yaxis_title="Mean absolute DA current"
        )

        st.plotly_chart(da_fig, use_container_width=True)

        st.subheader("Neuron-wise response")

        top = r["summary"].head(25)

        bar = px.bar(
            top,
            x="delta_rate_hz",
            y="neuron_id",
            orientation="h",
            labels={
                "delta_rate_hz": "Change in firing rate (Hz)",
                "neuron_id": "Neuron"
            }
        )

        st.plotly_chart(bar, use_container_width=True)


# --------------------------------------------------
# CIRCUIT EXPLORER
# --------------------------------------------------

with tab3:

    st.subheader("Connectome structure")

    tx = (
        used_edges.groupby("transmitter", as_index=False)
        .weight.sum()
        .sort_values("weight", ascending=False)
    )

    st.plotly_chart(
        px.bar(
            tx,
            x="transmitter",
            y="weight",
            title="Synaptic weight by transmitter label"
        ),
        use_container_width=True
    )

    neuropil = (
        used_edges.groupby("neuropil", as_index=False)
        .weight.sum()
        .sort_values("weight", ascending=False)
    )

    st.plotly_chart(
        px.bar(
            neuropil,
            x="neuropil",
            y="weight",
            title="Synaptic weight by neuropil"
        ),
        use_container_width=True
    )

    st.dataframe(
        used_edges.head(100),
        use_container_width=True
    )


# --------------------------------------------------
# BIOLOGICAL INTERPRETATION
# --------------------------------------------------

with tab4:

    st.subheader("Biological interpretation")

    st.markdown("""
    ### What the model investigates

    - Changes in simulated network activity under DA modulation.
    - Sensitivity of recorded neurons to model perturbations.
    - Differences in firing rate, active-neuron fraction and synchrony.
    - Whether the network is robust or sensitive to the assumed DA input.

    ### Biological limitations

    - Transmitter-labelled edges do not identify receptor expression.
    - The current model does not distinguish Dop1R1, Dop1R2 or Dop2R.
    - DA multiplier is a dimensionless model parameter, not a dopamine concentration.
    - LIF firing rates are not validated behavioural or clinical predictions.

    ### Important interpretation

    A large firing-rate change is not automatically evidence of a
    biologically accurate Parkinson's disease mechanism. Receptor-specific
    claims require independent fly-specific expression and functional data.
    """)

    st.info(
        "DopaFly is intended as a preliminary in-silico screening "
        "framework supporting the 3Rs, not as a replacement for "
        "all biological experimentation."
    )


# --------------------------------------------------
# EXPORT
# --------------------------------------------------

with tab5:

    st.subheader("Experiment provenance")

    st.json({
        "dataset": summary,
        "fast_matrix_connections": int(A_fast.nnz),
        "DA_matrix_connections": int(A_da.nnz),
        "model": "Connectome-constrained LIF",
        "config": st.session_state.get("config", {})
    })

    if "result" in st.session_state:

        r = st.session_state["result"]

        buffer = io.BytesIO()

        with zipfile.ZipFile(
            buffer,
            "w",
            zipfile.ZIP_DEFLATED
        ) as archive:

            archive.writestr(
                "neuron_results.csv",
                r["summary"].to_csv(index=False)
            )

            archive.writestr(
                "metrics.csv",
                st.session_state["metrics"].to_csv(index=False)
            )

            archive.writestr(
                "config.json",
                json.dumps(
                    st.session_state.get("config", {}),
                    indent=2
                )
            )

            if "dose" in st.session_state:
                archive.writestr(
                    "dose_response.csv",
                    st.session_state["dose"][
                        "dose_response"
                    ].to_csv(index=False)
                )

            archive.writestr(
                "README.txt",
                "DopaFly simulated LIF outputs. "
                "Not measured biological or clinical data."
            )

        st.download_button(
            "Download complete experiment bundle",
            buffer.getvalue(),
            "DopaFly_results.zip",
            "application/zip",
            type="primary"
        )


st.divider()

st.caption(
    "DopaFly | Connectome input + explicitly parameterised "
    "LIF assumptions | Research prototype"
)
