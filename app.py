import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(
    page_title="DopaFly | Connectome Explorer",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .block-container {padding-top: 1.4rem; padding-bottom: 2rem;}
    .hero {padding: 1.2rem 1.4rem; border: 1px solid rgba(128,128,128,.25);
           border-radius: 16px; margin-bottom: 1rem;}
    .muted {opacity: .72; font-size: .9rem;}
    div[data-testid="stMetric"] {border: 1px solid rgba(128,128,128,.2);
           padding: .75rem; border-radius: 12px;}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
  <h1 style="margin:0">DopaFly</h1>
  <p style="font-size:1.08rem;margin:.35rem 0 0">
    An interactive, connectome-constrained Drosophila neural-dynamics workbench
  </p>
  <p class="muted" style="margin:.45rem 0 0">
    FlyWire-compatible edge data · sparse network analysis · exploratory LIF dynamics ·
    transparent perturbation comparisons
  </p>
</div>
""", unsafe_allow_html=True)

st.warning(
    "Research prototype, not a clinical or validated Parkinson’s disease model. "
    "Dopamine-labelled edges and perturbation controls are computational abstractions; "
    "they do not establish a drug effect, receptor mechanism, or animal behaviour."
)

# ---------- Data loading and schema normalization ----------
def normalize_edges(raw: pd.DataFrame) -> pd.DataFrame:
    """Convert supported FlyWire/export column names to a common edge schema."""
    aliases = {
        "source": ["source", "from", "pre_root_id", "pre", "presynaptic"],
        "target": ["target", "to", "post_root_id", "post", "postsynaptic"],
        "weight": ["weight", "synapses", "syn_count", "count", "n_syn"],
        "neuropil": ["neuropil", "region"],
        "transmitter": ["neuro transmitter", "neuro_transmitter", "transmitter",
                        "nt_type", "cell_type"],
    }
    lower_to_original = {str(c).strip().lower(): c for c in raw.columns}

    def find_col(candidates):
        for candidate in candidates:
            if candidate in lower_to_original:
                return lower_to_original[candidate]
        return None

    src = find_col(aliases["source"])
    dst = find_col(aliases["target"])
    wgt = find_col(aliases["weight"])
    npl = find_col(aliases["neuropil"])
    nt = find_col(aliases["transmitter"])

    if src is None or dst is None:
        raise ValueError(
            "Could not identify source/target columns. Expected From/To, "
            "pre_root_id/post_root_id, or source/target."
        )

    edges = pd.DataFrame({
        "source": raw[src].astype(str).str.strip(),
        "target": raw[dst].astype(str).str.strip(),
        "weight": pd.to_numeric(raw[wgt], errors="coerce") if wgt else 1.0,
        "neuropil": raw[npl].fillna("Unannotated").astype(str) if npl else "Unannotated",
        "transmitter": raw[nt].fillna("Unknown").astype(str).str.upper() if nt else "Unknown",
    })
    edges["weight"] = pd.to_numeric(edges["weight"], errors="coerce").fillna(1.0)
    edges = edges[
        (edges["source"] != "") & (edges["target"] != "") &
        (edges["weight"] > 0)
    ].copy()
    edges = edges.groupby(
        ["source", "target", "neuropil", "transmitter"], as_index=False
    )["weight"].sum()
    return edges


@st.cache_data(show_spinner=False)
def load_default_data():
    path = Path(__file__).parent / "data" / "connections.csv"
    if not path.exists():
        return None
    return pd.read_csv(path)


with st.sidebar:
    st.header("Data source")
    uploaded = st.file_uploader("Upload a FlyWire edge CSV", type=["csv"])
    st.caption("The included file is the 710-row edge export supplied for this project.")
    st.divider()
    st.header("Workspace")
    st.caption("DopaFly · FlyWire FAFB-compatible workflow")
    st.caption("Model outputs are exploratory and reproducible.")

try:
    raw = pd.read_csv(uploaded) if uploaded is not None else load_default_data()
    if raw is None:
        st.error("No edge file found. Upload a CSV to begin.")
        st.stop()
    edges = normalize_edges(raw)
except Exception as exc:
    st.error(f"Data could not be loaded: {exc}")
    st.stop()

nodes = sorted(set(edges["source"]) | set(edges["target"]))
node_to_idx = {node: i for i, node in enumerate(nodes)}
n = len(nodes)
src_idx = edges["source"].map(node_to_idx).to_numpy()
dst_idx = edges["target"].map(node_to_idx).to_numpy()
weights_raw = edges["weight"].to_numpy(dtype=float)

# Sparse matrix convention: A[i, j] = edge from presynaptic i to postsynaptic j.
A = sp.coo_matrix((weights_raw, (src_idx, dst_idx)), shape=(n, n)).tocsr()
A.sum_duplicates()

# A compact node-level annotation table inferred only from supplied edge annotations.
node_annotations = []
for node in nodes:
    outgoing = edges.loc[edges["source"] == node]
    incoming = edges.loc[edges["target"] == node]
    nts = pd.concat([outgoing["transmitter"], incoming["transmitter"]]).dropna()
    regions = pd.concat([outgoing["neuropil"], incoming["neuropil"]]).dropna()
    node_annotations.append({
        "node_id": node,
        "in_degree": int(incoming["source"].nunique()),
        "out_degree": int(outgoing["target"].nunique()),
        "incoming_synapses": float(incoming["weight"].sum()),
        "outgoing_synapses": float(outgoing["weight"].sum()),
        "observed_transmitters": ", ".join(sorted(set(nts))),
        "observed_neuropils": ", ".join(sorted(set(regions))),
    })
node_df = pd.DataFrame(node_annotations)

# ---------- LIF simulation ----------
def run_lif(
    adjacency,
    duration_ms=300,
    dt_ms=1.0,
    external_current=18.0,
    noise_std=0.15,
    synaptic_gain=0.015,
    dopamine_edge_scale=1.0,
    plasticity=False,
    learning_rate=0.0005,
    seed=7,
):
    """Exploratory current-based LIF network; not a calibrated biological model."""
    rng = np.random.default_rng(seed)
    n_cells = adjacency.shape[0]
    steps = max(1, int(duration_ms / dt_ms))

    # Abstractly modulate edges carrying a DA transmitter annotation.
    # This is a sensitivity control, not a receptor/drug mechanism.
    edge_frame = edges
    da_mask = edge_frame["transmitter"].to_numpy() == "DA"
    mod_weights = weights_raw.copy()
    mod_weights[da_mask] *= float(dopamine_edge_scale)

    # Normalize structural weights to avoid raw synapse-count scale dominating.
    positive = mod_weights[mod_weights > 0]
    scale = np.median(positive) if len(positive) else 1.0
    mod_weights = np.clip(mod_weights / max(scale, 1e-9), 0, 5)
    W = sp.coo_matrix(
        (mod_weights, (src_idx, dst_idx)), shape=(n_cells, n_cells)
    ).tocsr()
    W.sum_duplicates()

    tau_m = 20.0
    tau_syn = 5.0
    e_leak = -65.0
    v_threshold = -50.0
    v_reset = -65.0
    resistance = 1.0
    refractory_steps = max(1, int(2.0 / dt_ms))
    alpha_m = dt_ms / tau_m
    alpha_syn = np.exp(-dt_ms / tau_syn)

    voltage_now = np.full(n_cells, e_leak, dtype=float)
    refractory = np.zeros(n_cells, dtype=int)
    syn_trace = np.zeros(n_cells, dtype=float)
    spikes = np.zeros((steps, n_cells), dtype=np.uint8)
    voltage_hist = np.zeros((steps, n_cells), dtype=np.float32)

    for t in range(steps):
        syn_trace *= alpha_syn
        syn_current = np.asarray(W.T @ syn_trace).ravel() * synaptic_gain
        noise = rng.normal(0, noise_std, n_cells) if noise_std else 0.0
        active = refractory <= 0
        dv = (
            -(voltage_now - e_leak)
            + resistance * (external_current + syn_current + noise)
        ) * alpha_m
        voltage_now[active] += dv[active]
        refractory[refractory > 0] -= 1

        fired = (voltage_now >= v_threshold) & active
        spikes[t, fired] = 1
        voltage_now[fired] = v_reset
        refractory[fired] = refractory_steps
        syn_trace[fired] += 1.0
        voltage_hist[t] = voltage_now

    rates = spikes.sum(axis=0) / (steps * dt_ms / 1000.0)
    return {
        "spikes": spikes,
        "voltage": voltage_hist,
        "rates": rates,
        "mean_rate": float(np.mean(rates)),
        "active_fraction": float(np.mean(rates > 0)),
        "weights": W,
    }


def scenario_summary(result, label):
    return {
        "Scenario": label,
        "Mean firing rate (Hz)": result["mean_rate"],
        "Active neuron fraction": result["active_fraction"],
        "Spiking neurons": int(np.sum(result["rates"] > 0)),
        "Total spikes": int(result["spikes"].sum()),
    }


# ---------- Navigation ----------
tabs = st.tabs([
    "Start here",
    "Dopamine biology",
    "Brain connections",
    "Neural activity",
    "What-if experiment",
    "Physiology & evidence",
    "Methods & data",
])

# ---------- 1. Overview ----------
with tabs[0]:
    st.subheader("Explore the biological question")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Neurons represented", f"{n:,}")
    c2.metric("Edge records", f"{len(edges):,}")
    c3.metric("Neuropils", f"{edges['neuropil'].nunique():,}")
    c4.metric("Transmitter labels", f"{edges['transmitter'].nunique():,}")

    col_a, col_b = st.columns(2)
    with col_a:
        nt_counts = edges.groupby("transmitter", as_index=False)["weight"].sum()
        fig = px.bar(
            nt_counts, x="transmitter", y="weight",
            title="Synapse-weight sum by transmitter label",
            labels={"transmitter": "Observed label", "weight": "Synapse-weight sum"},
        )
        st.plotly_chart(fig, use_container_width=True)
    with col_b:
        reg_counts = edges.groupby("neuropil", as_index=False)["weight"].sum().sort_values(
            "weight", ascending=False
        )
        fig = px.bar(
            reg_counts, x="neuropil", y="weight",
            title="Synapse-weight sum by neuropil",
            labels={"neuropil": "Neuropil", "weight": "Synapse-weight sum"},
        )
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("**What biological question does DopaFly explore?**")
    st.info(
        "When dopamine signalling is altered, which connected parts of a fly-brain "
        "network may be more sensitive, and what published physiological findings "
        "could help researchers decide what to investigate next?"
    )
    st.markdown(
        "Start with the dopamine biology guide, explore the recorded brain connections, "
        "then run a clearly labelled computational what-if comparison. The simulation "
        "is a hypothesis-generating model, not a measurement of fly behaviour."
    )

# ---------- 2. Dopamine biology explorer ----------
with tabs[1]:
    st.subheader("Dopamine biology explorer")
    st.write(
        "Dopamine is a neuromodulator: it changes how neural circuits respond. "
        "Its effect depends on the receptor, cell type, brain region and physiological context."
    )
    receptor_info = {
        "Dop1R1 · D1-like": {
            "role": "A D1-like G-protein-coupled receptor. It is commonly associated with Gs/cAMP signalling.",
            "takeaway": "Dopamine can alter intracellular signalling and synaptic function; it is not simply an ON switch.",
            "caution": "The current edge CSV does not tell us which postsynaptic cells express Dop1R1."
        },
        "Dop1R2 · D1-like": {
            "role": "A D1-like receptor with signalling that can involve Gq and intracellular calcium pathways.",
            "takeaway": "Different D1-like receptors can produce different cellular effects, even when responding to the same neuromodulator.",
            "caution": "The current model does not contain cell-specific Dop1R2 expression or calcium measurements."
        },
        "Dop2R · D2-like": {
            "role": "A D2-like receptor generally associated with Gi/o signalling and regulation of cAMP.",
            "takeaway": "Dop2R can participate in feedback regulation as well as responses in target neurons.",
            "caution": "The current model cannot identify Dop2R-positive cells or calculate receptor occupancy."
        },
        "DopEcR · non-canonical": {
            "role": "A non-canonical receptor that can respond to dopamine and ecdysteroid-related signalling.",
            "takeaway": "Dopamine biology in flies is not limited to the familiar D1-like and D2-like receptor classes.",
            "caution": "This receptor is not represented in the supplied connectivity model."
        },
    }
    receptor = st.selectbox("Explore a Drosophila dopamine receptor", list(receptor_info))
    info = receptor_info[receptor]
    c1, c2 = st.columns([1.2, 1])
    with c1:
        st.markdown(f"### {receptor}")
        st.write(info["role"])
        st.success(info["takeaway"])
    with c2:
        st.markdown("**What this means for DopaFly**")
        st.warning(info["caution"])
    st.divider()
    st.markdown("### Follow the biological pathway")
    pathway_step = st.radio(
        "Choose a stage to explore",
        ["Dopamine-producing neuron", "Dopamine release", "Receptor response", "Circuit-level effect", "Physiological observation"],
        horizontal=True,
        key="dopamine_pathway_step",
    )
    pathway_text = {
        "Dopamine-producing neuron": "A dopaminergic neuron synthesises and releases dopamine. PPL105 is the candidate neuron selected in this project; its transmitter label is a prediction/annotation, not a direct measurement of release.",
        "Dopamine release": "Released dopamine can influence multiple nearby target cells. The supplied connectome records structural synaptic relationships; it does not measure dopamine concentration or release dynamics.",
        "Receptor response": "Target cells respond according to the receptor subtypes and intracellular machinery they express. Receptor identity is not present in the current CSV, so DopaFly must not assign a receptor response to an unannotated node.",
        "Circuit-level effect": "Changes in cellular signalling can alter synaptic efficacy and circuit dynamics. DopaFly explores a simplified network sensitivity scenario, not a receptor-resolved biochemical model.",
        "Physiological observation": "Published fly studies report dopamine-related effects on locomotion, sleep/arousal and learning. These are external experimental observations, not outputs measured by this simulation."
    }
    st.info(pathway_text[pathway_step])
    with st.expander("Why are there multiple dopamine receptors?"):
        st.write("The same dopamine signal can have different effects in different cells because receptor subtype, receptor location and intracellular signalling differ. Drosophila has Dop1R1, Dop1R2, Dop2R and DopEcR. Avoid treating dopamine as a universal excitatory signal.")
        st.markdown("Sources: [Drosophila dopamine receptor overview](https://pubmed.ncbi.nlm.nih.gov/31219669/) · [Receptor localisation study (2025)](https://pmc.ncbi.nlm.nih.gov/articles/PMC11781798/) · [Differential dopaminergic modulation (2025)](https://pmc.ncbi.nlm.nih.gov/articles/PMC12612080/)")
    st.caption("Biology guide: established literature concepts are separated from what this particular dataset and model can currently test.")

# ---------- 3. Connectome ----------
with tabs[2]:
    st.subheader("Directed connectome explorer")
    f1, f2 = st.columns(2)
    with f1:
        selected_region = st.selectbox(
            "Neuropil", ["All"] + sorted(edges["neuropil"].unique().tolist())
        )
    with f2:
        selected_nt = st.selectbox(
            "Transmitter label", ["All"] + sorted(edges["transmitter"].unique().tolist())
        )

    filtered = edges.copy()
    if selected_region != "All":
        filtered = filtered[filtered["neuropil"] == selected_region]
    if selected_nt != "All":
        filtered = filtered[filtered["transmitter"] == selected_nt]

    st.caption(f"{len(filtered):,} edge records match the current filters.")
    st.dataframe(
        filtered.sort_values("weight", ascending=False).head(500),
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("**Highest-degree nodes in the supplied edge list**")
    degree_view = node_df.sort_values(
        ["in_degree", "out_degree"], ascending=False
    ).head(25)
    st.dataframe(degree_view, use_container_width=True, hide_index=True)

    st.download_button(
        "Download filtered edge list",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="dopafly_filtered_edges.csv",
        mime="text/csv",
    )

# ---------- 3. Neural activity ----------
with tabs[3]:
    st.subheader("Neural activity explorer")
    st.caption("Run a baseline network using the currently loaded edge list.")
    a, b, c = st.columns(3)
    with a:
        duration = st.slider("Duration (ms)", 100, 1500, 300, 100)
        current = st.slider("External current", 0.0, 40.0, 18.0, 0.5)
    with b:
        noise = st.slider("Noise standard deviation", 0.0, 2.0, 0.15, 0.05)
        syn_gain = st.slider("Synaptic gain", 0.0, 0.10, 0.015, 0.001, format="%.3f")
    with c:
        seed = st.number_input("Random seed", min_value=0, max_value=999999, value=7)
        show_n = st.slider("Neurons in raster", 10, min(200, n), min(80, n), 10)

    if st.button("Run baseline LIF", type="primary", key="run_baseline"):
        with st.spinner("Simulating sparse network..."):
            result = run_lif(
                A, duration_ms=duration, external_current=current,
                noise_std=noise, synaptic_gain=syn_gain, seed=int(seed)
            )
            st.session_state["baseline_result"] = result
            st.session_state["baseline_settings"] = {
                "duration": duration, "current": current,
                "noise": noise, "syn_gain": syn_gain, "seed": int(seed)
            }

    result = st.session_state.get("baseline_result")
    if result is not None:
        m1, m2, m3 = st.columns(3)
        m1.metric("Mean firing rate", f"{result['mean_rate']:.2f} Hz")
        m2.metric("Active neurons", f"{result['active_fraction']*100:.1f}%")
        m3.metric("Total spikes", f"{int(result['spikes'].sum()):,}")

        raster = result["spikes"][:, :show_n]
        yy, xx = np.where(raster > 0)
        raster_fig = go.Figure(
            data=go.Scattergl(
                x=xx, y=yy, mode="markers",
                marker=dict(size=3), name="Spikes"
            )
        )
        raster_fig.update_layout(
            title="Spike raster (subset of neurons)",
            xaxis_title="Neuron index", yaxis_title="Time step",
            height=420,
        )
        st.plotly_chart(raster_fig, use_container_width=True)

        rate_df = pd.DataFrame({
            "neuron_index": np.arange(n),
            "firing_rate_hz": result["rates"],
        })
        st.plotly_chart(
            px.histogram(rate_df, x="firing_rate_hz", nbins=35,
                         title="Distribution of neuron firing rates"),
            use_container_width=True,
        )

        st.download_button(
            "Download baseline firing rates",
            data=rate_df.to_csv(index=False).encode("utf-8"),
            file_name="dopafly_baseline_firing_rates.csv",
            mime="text/csv",
        )
    else:
        st.info("Set the parameters and click **Run baseline LIF** to generate activity plots.")

# ---------- 4. Perturbation lab ----------
with tabs[4]:
    st.subheader("Biology-first what-if experiment")
    st.markdown(
        "Choose a biological question, then compare a baseline network with a "
        "reduced or increased influence of DA-labelled connections. This is a "
        "simplified sensitivity experiment—not a receptor-specific or drug model."
    )
    biological_question = st.selectbox(
        "What are you investigating?",
        ["General circuit sensitivity", "Motor-related circuit hypothesis", "Learning-related circuit hypothesis", "Sleep/arousal-related circuit hypothesis"],
    )
    question_notes = {
        "General circuit sensitivity": "Ask which parts of the supplied network are most sensitive to the chosen DA-edge scaling.",
        "Motor-related circuit hypothesis": "Use the network result to nominate candidate circuit changes. Do not convert firing rates into walking speed without a validated mapping.",
        "Learning-related circuit hypothesis": "Dopamine is involved in fly learning circuits, but this edge list does not establish a memory score or receptor-specific learning effect.",
        "Sleep/arousal-related circuit hypothesis": "Dopamine contributes to arousal regulation in flies, but this simulation does not measure sleep or wake behaviour."
    }
    st.info(question_notes[biological_question])
    p1, p2, p3 = st.columns(3)
    with p1:
        da_scale = st.slider("Relative influence of DA-labelled connections", 0.0, 2.0, 0.5, 0.05)
    with p2:
        perturb_current = st.slider("Perturbation external current", 0.0, 40.0, 18.0, 0.5)
    with p3:
        perturb_duration = st.slider("Perturbation duration (ms)", 100, 1500, 300, 100)

    st.caption(f"Question selected: {biological_question}")
    if st.button("Run biological what-if comparison", type="primary", key="run_perturb"):
        with st.spinner("Comparing matched computational scenarios..."):
            base = run_lif(
                A, duration_ms=perturb_duration,
                external_current=perturb_current, seed=7
            )
            pert = run_lif(
                A, duration_ms=perturb_duration,
                external_current=perturb_current,
                dopamine_edge_scale=da_scale, seed=7
            )
            st.session_state["comparison"] = (base, pert, da_scale, biological_question)

    comparison = st.session_state.get("comparison")
    if comparison is not None:
        base, pert, multiplier, question = comparison
        comp = pd.DataFrame([
            scenario_summary(base, "Baseline"),
            scenario_summary(pert, f"DA-labelled edges × {multiplier:.2f}"),
        ])
        st.dataframe(comp, use_container_width=True, hide_index=True)
        fig = go.Figure()
        fig.add_trace(go.Histogram(x=base["rates"], name="Baseline", opacity=.65))
        fig.add_trace(go.Histogram(x=pert["rates"], name="Perturbed", opacity=.65))
        fig.update_layout(
            barmode="overlay", title="Firing-rate distribution comparison",
            xaxis_title="Firing rate (Hz)", yaxis_title="Neuron count",
        )
        st.plotly_chart(fig, use_container_width=True)
        st.metric(
            "Change in mean firing rate",
            f"{pert['mean_rate'] - base['mean_rate']:+.3f} Hz",
        )
        st.markdown("**Biological interpretation guide**")
        st.write(question_notes.get(question, question_notes["General circuit sensitivity"]))
        st.warning(
            "This result describes simulated network activity only. It does not show "
            "that the fly walks less, sleeps more, or learns differently. Treat it as "
            "a candidate circuit-level hypothesis for comparison with experiments."
        )
        delta_rates = pert["rates"] - base["rates"]
        node_response = pd.DataFrame({
            "Neuron ID": nodes,
            "Baseline activity (Hz)": base["rates"],
            "Perturbed activity (Hz)": pert["rates"],
            "Activity change (Hz)": delta_rates,
        })
        node_response["Absolute change (Hz)"] = np.abs(delta_rates)
        node_response = node_response.merge(
            node_df[["node_id", "observed_transmitters", "observed_neuropils"]],
            left_on="Neuron ID", right_on="node_id", how="left"
        ).drop(columns=["node_id"])
        st.markdown("**Which connected neurons changed most in this simulation?**")
        st.caption("Ranked by absolute simulated activity change. These are candidate network nodes, not confirmed cell types or disease-vulnerable neurons.")
        st.dataframe(
            node_response.sort_values("Absolute change (Hz)", ascending=False).head(15),
            use_container_width=True, hide_index=True
        )
        st.download_button(
            "Download neuron-level response table",
            data=node_response.to_csv(index=False).encode("utf-8"),
            file_name="dopafly_neuron_response.csv",
            mime="text/csv",
        )
        st.download_button(
            "Download scenario comparison",
            data=comp.to_csv(index=False).encode("utf-8"),
            file_name="dopafly_perturbation_comparison.csv",
            mime="text/csv",
        )
    else:
        st.info("Choose a multiplier and run the paired comparison.")

# ---------- 5. Wet-lab impact ----------
with tabs[5]:
    st.subheader("Physiology & published evidence")
    st.markdown(
        "Explore physiological outcomes reported in Drosophila experiments. These "
        "findings are presented as independent literature evidence, not measurements "
        "generated by DopaFly."
    )
    endpoint = st.selectbox("Choose a physiological domain", ["Locomotion", "Sleep and arousal", "Learning and memory"])
    evidence = {
        "Locomotion": ("Dopamine-deficient flies show locomotor impairments in published studies, including reduced activity and walking performance.", "Use this evidence to motivate motor-circuit hypotheses; do not translate the current LIF rate into walking speed.", "https://pmc.ncbi.nlm.nih.gov/articles/PMC3021077/"),
        "Sleep and arousal": ("Dopamine signalling is involved in arousal and sleep regulation in Drosophila, with effects depending on neuronal populations and receptors.", "The current simulation does not model sleep state, circadian phase or arousal transitions.", "https://pubmed.ncbi.nlm.nih.gov/31219669/"),
        "Learning and memory": ("Dopaminergic neurons and receptor-specific signalling participate in Drosophila associative learning and memory processes.", "The current simulation does not contain a validated learning task or memory-performance mapping.", "https://pmc.ncbi.nlm.nih.gov/articles/PMC7873103/")
    }
    ev = evidence[endpoint]
    st.markdown(f"### {endpoint}")
    st.write(ev[0])
    st.info(ev[1])
    st.markdown(f"**Read the evidence:** {ev[2]}")
    st.caption("Interpretation rule: published phenotype ≠ simulated outcome. A quantitative prediction would require matched datasets and validation.")
    st.divider()
    st.markdown("### 3Rs hypothesis-prioritisation ledger")
    st.write("Record which computationally suggested hypotheses might be worth expert review. This is not a record of animals saved.")
    x1, x2, x3 = st.columns(3)
    with x1:
        planned = st.number_input("Planned conditions", 0, 10000, 10)
    with x2:
        reviewed = st.number_input("Conditions deprioritized after expert review", 0, 10000, 0)
    with x3:
        animals = st.number_input("Animals per condition (planning estimate)", 0, 10000, 20)

    valid_reviewed = min(int(reviewed), int(planned))
    estimated = valid_reviewed * int(animals)
    st.metric("Potential animals not allocated (estimate)", f"{estimated:,}")
    st.caption(
        "This is planning arithmetic only. It becomes a defensible reduction claim "
        "only when supported by dated records and confirmation from the responsible lab."
    )
    ledger = pd.DataFrame([{
        "planned_conditions": int(planned),
        "expert_reviewed_deprioritized_conditions": valid_reviewed,
        "animals_per_condition_estimate": int(animals),
        "estimated_animals_not_allocated": estimated,
        "evidence_status": "Planning estimate — not independently verified",
    }])
    st.download_button(
        "Download planning ledger",
        data=ledger.to_csv(index=False).encode("utf-8"),
        file_name="dopafly_wet_lab_planning_ledger.csv",
        mime="text/csv",
    )

# ---------- 6. Data and methods ----------
with tabs[6]:
    st.subheader("Data provenance and model limitations")
    st.markdown("**Loaded file schema**")
    st.dataframe(
        pd.DataFrame({
            "Field": ["From", "To", "Neuropil", "Synapses", "Neuro Transmitter"],
            "Interpretation": [
                "Presynaptic/root identifier", "Postsynaptic/root identifier",
                "Neuropil label", "Recorded synapse count/edge weight",
                "Transmitter annotation supplied with the edge export",
            ],
        }),
        use_container_width=True,
        hide_index=True,
    )
    st.markdown("**Dopamine annotation snapshot**")
    da_rows = edges[edges["transmitter"] == "DA"]
    st.write(f"The loaded edge export contains {len(da_rows):,} records labelled DA, with a summed edge weight of {da_rows['weight'].sum():,.0f}. This is an annotation-level summary, not a dopamine concentration or release measurement.")
    st.markdown("**Model conventions**")
    st.markdown(
        "- Directed matrix convention: `A[i, j]` is an edge from presynaptic neuron *i* to postsynaptic neuron *j*.\n"
        "- Synapse counts are normalized for numerical stability before the LIF simulation.\n"
        "- The LIF model is a simplified current-based network approximation.\n"
        "- DA-labelled edges are used only for a transparent sensitivity analysis.\n"
        "- The present CSV does not contain a complete neuron annotation table or validated cell-type identities."
    )
    st.markdown("**Important interpretation limits**")
    st.markdown(
        "- A transmitter label on an edge is not equivalent to a measured receptor response.\n"
        "- Increasing or decreasing an edge weight is not a drug-specific mechanism.\n"
        "- LIF firing patterns are simulated outputs, not observed fly behaviour.\n"
        "- This dataset alone cannot establish Parkinson’s disease mechanisms or therapeutic efficacy.\n"
        "- Confirm FlyWire release, export procedure, licensing, annotation provenance, and edge semantics before publication."
    )

    manifest = {
        "project": "DopaFly",
        "data_file": "connections.csv",
        "rows_after_normalization": int(len(edges)),
        "unique_nodes": int(n),
        "neuropils": sorted(edges["neuropil"].unique().tolist()),
        "transmitter_labels": sorted(edges["transmitter"].unique().tolist()),
        "matrix_convention": "A[i,j] = presynaptic i -> postsynaptic j",
        "model": "Exploratory current-based LIF",
        "biological_validation": "Not established",
    }
    st.download_button(
        "Download reproducibility manifest",
        data=pd.Series(manifest).to_json(indent=2).encode("utf-8"),
        file_name="dopafly_manifest.json",
        mime="application/json",
    )

st.divider()
st.caption(
    "DopaFly · Computational research prototype · Validate dataset provenance, "
    "model assumptions, and all biological interpretations independently."
)
