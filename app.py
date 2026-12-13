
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
    edge_summary,
)

from backend.lif_engine import LIFConfig

from backend.experiments import (
    run_paired_experiment,
    run_dose_response,
    experiment_metrics,
)


st.set_page_config(
    page_title="DopaFly Research Workbench",
    page_icon="🧠",
    layout="wide",
)

st.title("🧠 DopaFly Research Workbench")

st.caption(
    "Connectome-constrained computational investigation "
    "of dopaminergic network modulation"
)

st.warning(
    "Research prototype only. Outputs are simulated LIF predictions, "
    "not measured physiology, clinical outcomes, or validated "
    "Parkinson's disease predictions."
)


# --------------------------------------------------
# DATA INPUT
# --------------------------------------------------

sample_path = (
    Path(__file__).resolve().parent
    / "DopaFly_1000_neuron_edges.csv"
)

with st.sidebar:
    st.header("1. Connectome data")

    uploaded = st.file_uploader(
        "Upload FlyWire edge CSV",
        type=["csv"],
    )

    use_sample = st.checkbox(
        "Use included example edge export",
        value=sample_path.exists(),
        disabled=not sample_path.exists(),
    )

    max_nodes = st.slider(
        "Maximum neurons",
        min_value=50,
        max_value=500,
        value=250,
        step=25,
    )

    st.divider()
    st.header("2. LIF parameters")

    duration = st.slider(
        "Duration (ms)", 200, 3000, 1000, 100
    )

    dt = st.select_slider(
        "Time step (ms)",
        options=[0.25, 0.5, 1.0, 2.0],
        value=1.0,
    )

    tau = st.slider(
        "Membrane time constant (ms)",
        5, 50, 20,
    )

    current = st.slider(
        "External drive",
        0.0, 30.0, 18.0, 0.5,
    )

    noise = st.slider(
        "Input noise SD",
        0.0, 5.0, 0.15, 0.05,
    )

    syn_gain = st.slider(
        "Fast synaptic gain",
        0.0, 1.0, 0.015, 0.005,
    )

    da_gain = st.slider(
        "DA modulation gain",
        0.0, 5.0, 1.0, 0.1,
    )

    da_sign = st.selectbox(
        "Assumed DA effect sign",
        [1, -1],
        format_func=lambda value: (
            "Increase excitability (+)"
            if value == 1
            else "Decrease excitability (-)"
        ),
    )


# --------------------------------------------------
# LOAD AND BUILD NETWORK
# --------------------------------------------------

try:
    if uploaded is not None:
        edges = load_edges(uploaded)
        dataset_label = uploaded.name

    elif use_sample and sample_path.exists():
        edges = load_edges(sample_path)
        dataset_label = sample_path.name

    else:
        st.info(
            "Upload a connectome CSV or select the included example dataset."
        )
        st.stop()

    nodes, A_fast, A_da, used_edges = build_matrices(
        edges,
        max_neurons=max_nodes,
    )

    summary = edge_summary(edges)

except Exception as exc:
    st.error(f"Dataset or network construction error: {exc}")
    st.stop()


if len(nodes) == 0:
    st.error("No neurons were found after network construction.")
    st.stop()


# Clear stale results when the loaded network changes.
network_signature = (
    dataset_label,
    len(nodes),
    int(A_fast.nnz),
    int(A_da.nnz),
    int(max_nodes),
)

if st.session_state.get("network_signature") != network_signature:
    for key in (
        "result",
        "metrics",
        "dose",
        "config",
    ):
        st.session_state.pop(key, None)

    st.session_state["network_signature"] = network_signature


# --------------------------------------------------
# OVERVIEW
# --------------------------------------------------

c1, c2, c3, c4 = st.columns(4)

c1.metric("Edge records", f"{summary['edge_records']:,}")
c2.metric("Observed neurons", f"{summary['unique_neurons']:,}")
c3.metric("Model neurons", f"{len(nodes):,}")
c4.metric("DA-labelled connections", f"{A_da.nnz:,}")

st.caption(
    f"Dataset: {dataset_label} | "
    f"Fast matrix: {A_fast.nnz:,} connections | "
    f"DA matrix: {A_da.nnz:,} connections"
)

if A_da.nnz == 0:
    st.error(
        "No dopamine-labelled connections were detected. "
        "The DA parameter cannot influence the model without "
        "appropriate transmitter annotations."
    )


# --------------------------------------------------
# TABS
# --------------------------------------------------

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Experiment design",
    "Neurodynamics",
    "Circuit explorer",
    "Biological interpretation",
    "Export",
])


# --------------------------------------------------
# EXPERIMENT DESIGN
# --------------------------------------------------

with tab1:
    st.subheader("Paired DA-parameter comparison")

    col1, col2, col3 = st.columns(3)

    with col1:
        da_level = st.slider(
            "Perturbed DA multiplier",
            0.0, 2.0, 0.5, 0.05,
        )

    with col2:
        repetitions = st.select_slider(
            "Independent repetitions",
            options=[2, 5, 10, 20],
            value=5,
        )

    with col3:
        seed = st.number_input(
            "Random seed",
            min_value=0,
            max_value=100000,
            value=7,
        )

    st.write(
        f"Reference: **1.00** | "
        f"Perturbed: **{da_level:.2f}** | "
        f"Repetitions: **{repetitions}**"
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
        seed=int(seed),
    )

    run_button = st.button(
        "Run paired experiment",
        type="primary",
    )

    dose_button = st.button(
        "Run complete DA parameter sweep",
    )

    if run_button:
        try:
            with st.spinner("Running paired simulations..."):
                result = run_paired_experiment(
                    A_fast,
                    A_da,
                    nodes,
                    cfg,
                    dopamine_level=float(da_level),
                    repetitions=int(repetitions),
                )

                metrics = experiment_metrics(result)

                st.session_state["result"] = result
                st.session_state["metrics"] = metrics
                st.session_state["config"] = cfg.__dict__.copy()

            st.success("Paired simulation completed.")

        except Exception as exc:
            st.error(f"Experiment failed: {exc}")

    if dose_button:
        try:
            with st.spinner("Running parameter sweep..."):
                dose = run_dose_response(
                    A_fast,
                    A_da,
                    nodes,
                    cfg,
                    levels=[1.0, 0.8, 0.6, 0.4, 0.2, 0.0],
                    repetitions=int(repetitions),
                )

                st.session_state["dose"] = dose
                st.session_state["config"] = cfg.__dict__.copy()

            st.success("Parameter sweep completed.")

        except Exception as exc:
            st.error(f"Parameter sweep failed: {exc}")

    if "result" in st.session_state:
        result = st.session_state["result"]

        st.subheader("Paired experiment metrics")

        st.dataframe(
            st.session_state["metrics"],
            use_container_width=True,
            hide_index=True,
        )

        st.download_button(
            "Download neuron-level results",
            result["summary"].to_csv(index=False).encode("utf-8"),
            "dopafly_neuron_results.csv",
            "text/csv",
        )

        st.subheader("DA pathway diagnostics")

        baseline_run = result["baseline_runs"][0]
        perturbed_run = result["perturbed_runs"][0]

        d1, d2, d3 = st.columns(3)

        d1.metric(
            "Reference DA current",
            f"{baseline_run['mean_da_current']:.6f}",
        )

        d2.metric(
            "Perturbed DA current",
            f"{perturbed_run['mean_da_current']:.6f}",
        )

        d3.metric(
            "DA matrix connections",
            f"{baseline_run['da_matrix_nonzero']:,}",
        )

        st.caption(
            "A zero DA multiplier must produce zero DA-mediated current. "
            "It does not necessarily produce zero firing or a changed "
            "population firing rate."
        )

    if "dose" in st.session_state:
        st.divider()
        st.subheader("DA parameter sensitivity curve")

        dose_df = st.session_state["dose"]["dose_response"]

        fig = go.Figure()

        fig.add_trace(
            go.Scatter(
                x=dose_df["dopamine_multiplier"],
                y=dose_df["mean_population_rate_hz"],
                error_y={
                    "type": "data",
                    "array": dose_df["sd_population_rate_hz"],
                    "visible": True,
                },
                mode="lines+markers",
                name="Population firing rate",
            )
        )

        fig.update_layout(
            xaxis_title="DA model multiplier",
            yaxis_title="Mean population firing rate (Hz)",
            xaxis_autorange="reversed",
        )

        st.plotly_chart(fig, use_container_width=True)

        st.dataframe(
            dose_df,
            use_container_width=True,
            hide_index=True,
        )

        st.download_button(
            "Download parameter sweep CSV",
            dose_df.to_csv(index=False).encode("utf-8"),
            "dopafly_parameter_sweep.csv",
            "text/csv",
        )


# --------------------------------------------------
# NEURODYNAMICS
# --------------------------------------------------

with tab2:
    st.subheader("Network neurodynamics")

    if "result" not in st.session_state:
        st.info("Run a paired experiment first.")

    else:
        result = st.session_state["result"]

        fig = go.Figure()

        fig.add_trace(
            go.Scatter(
                x=result["time_ms"],
                y=result["baseline_population_rate"],
                name="Reference",
            )
        )

        fig.add_trace(
            go.Scatter(
                x=result["time_ms"],
                y=result["perturbed_population_rate"],
                name="Perturbed",
            )
        )

        fig.update_layout(
            xaxis_title="Time (ms)",
            yaxis_title="Population firing rate (Hz)",
        )

        st.plotly_chart(fig, use_container_width=True)

        st.subheader("DA-mediated current")

        baseline_run = result["baseline_runs"][0]
        perturbed_run = result["perturbed_runs"][0]

        da_fig = go.Figure()

        da_fig.add_trace(
            go.Scatter(
                x=result["time_ms"],
                y=baseline_run["da_current_history"],
                name="Reference",
            )
        )

        da_fig.add_trace(
            go.Scatter(
                x=result["time_ms"],
                y=perturbed_run["da_current_history"],
                name="Perturbed",
            )
        )

        da_fig.update_layout(
            xaxis_title="Time (ms)",
            yaxis_title="Mean absolute DA-mediated current",
        )

        st.plotly_chart(da_fig, use_container_width=True)

        st.subheader("Neuron-wise response")

        top = result["summary"].head(25).copy()

        bar = px.bar(
            top,
            x="delta_rate_hz",
            y="neuron_id",
            orientation="h",
            labels={
                "delta_rate_hz": "Change in firing rate (Hz)",
                "neuron_id": "Neuron",
            },
        )

        st.plotly_chart(bar, use_container_width=True)


# --------------------------------------------------
# CIRCUIT EXPLORER
# --------------------------------------------------

with tab3:
    st.subheader("Connectome structure")

    tx = (
        used_edges.groupby("transmitter", as_index=False)["weight"]
        .sum()
        .sort_values("weight", ascending=False)
    )

    st.plotly_chart(
        px.bar(
            tx,
            x="transmitter",
            y="weight",
            title="Synaptic weight by transmitter annotation",
        ),
        use_container_width=True,
    )

    neuropil = (
        used_edges.groupby("neuropil", as_index=False)["weight"]
        .sum()
        .sort_values("weight", ascending=False)
    )

    st.plotly_chart(
        px.bar(
            neuropil,
            x="neuropil",
            y="weight",
            title="Synaptic weight by neuropil",
        ),
        use_container_width=True,
    )

    st.subheader("Observed edge records")

    st.dataframe(
        used_edges.head(200),
        use_container_width=True,
        hide_index=True,
    )


# --------------------------------------------------
# BIOLOGICAL INTERPRETATION
# --------------------------------------------------

with tab4:
    st.subheader("Biological interpretation")

    st.markdown("""
    ### What this model investigates

    - Network activity under different DA-labelled model contributions.
    - Sensitivity of simulated neurons to parameter changes.
    - Firing-rate, active-neuron fraction and synchrony differences.
    - Whether the model output is robust to the chosen assumptions.

    ### What the model does not establish

    - Transmitter labels do not establish receptor expression.
    - The model does not distinguish Dop1R1, Dop1R2 or Dop2R signalling.
    - A DA multiplier is not dopamine concentration or receptor occupancy.
    - LIF firing rates are not observed behaviour or clinical outcomes.
    - A parameter sweep is not a pharmacological experiment.

    ### Interpretation

    A change in simulated firing rate is a model response, not proof of
    a biological mechanism. Receptor-specific claims require independent
    Drosophila expression and functional evidence.
    """)

    st.info(
        "DopaFly is a preliminary in-silico hypothesis-prioritisation "
        "framework motivated by the 3Rs. It does not replace all animal "
        "experiments or establish that animal use has been avoided."
    )


# --------------------------------------------------
# EXPORT
# --------------------------------------------------

with tab5:
    st.subheader("Experiment provenance")

    st.json({
        "dataset": summary,
        "dataset_file": dataset_label,
        "model_neurons": int(len(nodes)),
        "fast_matrix_connections": int(A_fast.nnz),
        "DA_matrix_connections": int(A_da.nnz),
        "matrix_convention": (
            "Rows are postsynaptic; columns are presynaptic"
        ),
        "model": "Connectome-constrained LIF",
        "config": st.session_state.get("config", {}),
    })

    if "result" in st.session_state:
        result = st.session_state["result"]

        buffer = io.BytesIO()

        with zipfile.ZipFile(
            buffer,
            "w",
            zipfile.ZIP_DEFLATED,
        ) as archive:

            archive.writestr(
                "neuron_results.csv",
                result["summary"].to_csv(index=False),
            )

            archive.writestr(
                "metrics.csv",
                st.session_state["metrics"].to_csv(index=False),
            )

            archive.writestr(
                "config.json",
                json.dumps(
                    st.session_state.get("config", {}),
                    indent=2,
                ),
            )

            if "dose" in st.session_state:
                archive.writestr(
                    "parameter_sweep.csv",
                    st.session_state["dose"][
                        "dose_response"
                    ].to_csv(index=False),
                )

            archive.writestr(
                "README.txt",
                (
                    "DopaFly simulated LIF outputs.\n"
                    "These are model outputs, not measured biological data.\n"
                    "The model is not a validated Parkinson's disease model.\n"
                ),
            )

        st.download_button(
            "Download complete experiment bundle",
            buffer.getvalue(),
            "DopaFly_results.zip",
            "application/zip",
            type="primary",
        )


st.divider()

st.caption(
    "DopaFly | Connectome input + explicitly parameterised "
    "LIF assumptions | Research prototype"
)
