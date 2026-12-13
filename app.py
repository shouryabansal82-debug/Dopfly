from __future__ import annotations
import json
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from backend.connectome import normalize_edges, build_connectome, node_summary, edge_matrices, edge_summary
from backend.lif_engine import LIFConfig, run_lif

st.set_page_config(page_title="DopaFly | Experimental Workbench", page_icon="🧠", layout="wide")
st.markdown("""
<style>
.block-container{padding-top:1.1rem;padding-bottom:2rem}
.hero{padding:1.2rem 1.4rem;border:1px solid rgba(128,128,128,.25);border-radius:16px;margin-bottom:1rem}
.small-muted{opacity:.72;font-size:.88rem}
div[data-testid="stMetric"]{border:1px solid rgba(128,128,128,.2);padding:.7rem;border-radius:12px}
</style>
""", unsafe_allow_html=True)
st.markdown("""
<div class="hero"><h1 style="margin:0">DopaFly</h1>
<p style="font-size:1.08rem;margin:.35rem 0 0">Preclinical research console · connectome-constrained neural dynamics</p>
<p class="small-muted" style="margin:.45rem 0 0">Study setup → select pathway → define a computational perturbation → quantify downstream network responses</p></div>
""", unsafe_allow_html=True)
st.warning("Exploratory in-silico research environment. DA-labelled edges are connectome annotations, not measured dopamine release. The DA multiplier is dimensionless—not concentration, receptor occupancy, drug dose or a clinical intervention. Simulated activity is not observed fly behaviour or a Parkinson's disease prediction.")

with st.sidebar:
    st.header("1 · Connectome input")
    uploaded=st.file_uploader("Upload connectome edge CSV",type=["csv"])
    st.caption("Expected source/target or From/To columns; optional Synapses, Neuropil and Neuro Transmitter.")
    st.divider()
    st.header("2 · Network size")
    max_nodes_setting=st.selectbox("Maximum nodes to include",[100,250,500,750,1000,1500,2000,"All"],index=4)

if uploaded is None:
    st.info("Upload your connectome CSV in the sidebar to initialise the experiment workbench.")
    st.markdown("**Experimental workflow**\n1. Identify DA-labelled presynaptic nodes and recorded downstream targets.\n2. Select nodes for a time-windowed input-current perturbation.\n3. Change the abstract influence of DA-labelled edges.\n4. Compare baseline and perturbed LIF dynamics with matched random seeds.\n5. Rank downstream nodes and run parameter sweeps.")
    st.stop()

try:
    raw=pd.read_csv(uploaded)
    edges_all=normalize_edges(raw)
    total_nodes=len(set(edges_all.source)|set(edges_all.target))
    max_nodes=None if max_nodes_setting=="All" else int(max_nodes_setting)
    nodes,A,src,dst,weights,edges=build_connectome(edges_all,max_nodes=max_nodes)
    fast_matrix,da_matrix,da_mask=edge_matrices(edges,src,dst,weights,len(nodes))
    annotations=node_summary(edges,nodes)
except Exception as exc:
    st.error(f"Could not initialise connectome: {exc}")
    st.stop()

node_to_idx={str(node):i for i,node in enumerate(nodes)}
tx=edges.transmitter.astype(str).str.upper()
da_edges=edges[tx.eq("DA")|tx.str.startswith("DA_")|tx.str.contains("DOPAMINE")].copy()
da_sources=sorted(da_edges.source.astype(str).unique().tolist())
da_targets=sorted(da_edges.target.astype(str).unique().tolist())
summary=edge_summary(edges)

m1,m2,m3,m4=st.columns(4)
m1.metric("Nodes in model",f"{len(nodes):,}")
m2.metric("Directed edge records",f"{len(edges):,}")
m3.metric("DA-labelled edges",f"{len(da_edges):,}")
m4.metric("DA source nodes",f"{len(da_sources):,}")

if len(nodes)<2:
    st.error("The selected network has fewer than two nodes. Increase the node cap or inspect the CSV.")
    st.stop()

# Researcher-facing circuit studio: all edits are overlays; the uploaded observations stay immutable.
if "circuit_edge_edits" not in st.session_state:
    st.session_state["circuit_edge_edits"] = {}
if "hypothetical_edges" not in st.session_state:
    st.session_state["hypothetical_edges"] = []

studio, experiment_tab, pathway_tab, sweep_tab, methods_tab = st.tabs([
    "Circuit studio", "Experiment bench", "Dopamine pathway & connectome",
    "Parameter sweep", "Methods & exports"
])

with studio:
    st.subheader("Global connectome visualizer")
    st.write("View up to 1,000 interconnected neurons at once, highlight a neuron, and lasso-select nodes for the experiment bench.")
    st.info("Graph selection changes the experimental node selection. Connection edits are applied to a separate working copy; the uploaded observations are not changed.")

    graph_col, control_col = st.columns([2.2, 1])
    with control_col:
        focus_node = st.selectbox("Search / choose any neuron ID", nodes, key="studio_focus_node",
            help="This searchable selector contains all neuron IDs included in the current model, not only the first few.")
        direction = st.radio("Connections to display", ["Both directions", "Outgoing", "Incoming"], horizontal=False, key="studio_direction")
        graph_tx = st.selectbox("Transmitter filter", ["All"] + sorted(edges.transmitter.astype(str).unique().tolist()), key="studio_graph_tx")
        graph_edge_limit = st.slider("Maximum connection records", 25, 500, 200, 25, key="studio_edge_limit")
        st.caption(f"Available neuron IDs: {len(nodes):,}. The graph shows the selected neuron's one-hop neighbourhood, subject to the edge limit.")


    # Global high-connectivity subnetwork, rather than a one-neuron neighbourhood.
    graph_node_limit = st.slider("Neurons to display", 100, 1000, 1000, 100, key="studio_node_limit")
    graph_edge_limit = st.slider("Maximum connections to draw", 500, 10000, 6000, 500, key="studio_edge_limit")
    graph_col, control_col = st.columns([2.2, 1])
    with control_col:
        focus_node = st.selectbox("Highlight / search neuron ID", nodes, key="studio_focus_node")
        graph_tx = st.selectbox("Transmitter filter", ["All"] + sorted(edges.transmitter.astype(str).unique().tolist()), key="studio_graph_tx")
        st.caption(f"Global view: up to {graph_node_limit:,} neurons.")
    incident = pd.concat([
        edges[["source","weight"]].rename(columns={"source":"node"}),
        edges[["target","weight"]].rename(columns={"target":"node"})
    ]).groupby("node").weight.sum().sort_values(ascending=False)
    graph_nodes = incident.head(int(graph_node_limit)).index.astype(str).tolist()
    node_set = set(graph_nodes)
    local = edges[edges.source.astype(str).isin(node_set) & edges.target.astype(str).isin(node_set)].copy()
    if graph_tx != "All":
        local = local[local.transmitter.astype(str) == graph_tx]
    local = local.sort_values("weight", ascending=False).head(int(graph_edge_limit))
    positions = {}
    for j, nid in enumerate(graph_nodes):
        angle = 2 * np.pi * j / max(1, len(graph_nodes))
        positions[nid] = (np.cos(angle), np.sin(angle))
    edge_x, edge_y, mid_x, mid_y, mid_custom, mid_hover = [], [], [], [], [], []
    for edge_id, er in local.iterrows():
        sid, tid = str(er.source), str(er.target)
        x0, y0 = positions[sid]
        x1, y1 = positions[tid]
        edge_x += [x0, x1, None]
        edge_y += [y0, y1, None]
        mid_x.append((x0+x1)/2)
        mid_y.append((y0+y1)/2)
        mid_custom.append(f"EDGE:{int(edge_id)}")
        mid_hover.append(f"{sid} → {tid}<br>{er.transmitter} · {er.neuropil} · weight {float(er.weight):.3g}")
    graph = go.Figure()
    graph.add_trace(go.Scattergl(x=edge_x, y=edge_y, mode="lines",
        line=dict(width=0.55, color="rgba(130,150,175,0.25)"), hoverinfo="skip", name="Connections"))
    graph.add_trace(go.Scattergl(x=mid_x, y=mid_y, mode="markers",
        marker=dict(size=5, color="#d99a43", opacity=0.01), customdata=mid_custom,
        text=mid_hover, hovertemplate="%{text}<extra></extra>", name="Select connection"))
    graph.add_trace(go.Scattergl(x=[positions[n][0] for n in graph_nodes],
        y=[positions[n][1] for n in graph_nodes], mode="markers",
        marker=dict(size=[9 if n == str(focus_node) else 5 for n in graph_nodes],
            color=["#e09b45" if n == str(focus_node) else "#438fc2" for n in graph_nodes],
            opacity=0.9, line=dict(width=0.3, color="white")),
        customdata=[f"NODE:{n}" for n in graph_nodes], text=graph_nodes,
        hovertemplate="Neuron %{text}<extra></extra>", name="Neurons"))
    graph.update_layout(title=f"Global connectome · {len(graph_nodes):,} neurons · {len(local):,} connections",
        xaxis=dict(visible=False), yaxis=dict(visible=False), height=680,
        margin=dict(l=5, r=5, t=45, b=5), showlegend=True,
        clickmode="event+select", dragmode="lasso")
    with graph_col:
        st.caption("Blue = neurons; orange = highlighted neuron. Lines = recorded connections. Lasso-select neurons.")
        selected_graph = st.plotly_chart(graph, use_container_width=True, key="studio_network_graph",
            on_select="rerun", selection_mode=("points",))
    selected_nodes_from_graph, selected_edge_ids = [], []
    try:
        for point in selected_graph.selection.points:
            custom = str(point.get("customdata", ""))
            if custom.startswith("NODE:"):
                selected_nodes_from_graph.append(custom.split(":", 1)[1])
            elif custom.startswith("EDGE:"):
                selected_edge_ids.append(int(custom.split(":", 1)[1]))
    except Exception:
        pass
    if selected_nodes_from_graph:
        st.session_state["visual_selected_nodes"] = list(dict.fromkeys(selected_nodes_from_graph))
        st.success(f"Selected {len(set(selected_nodes_from_graph))} neuron(s) from the graph. They will be available in the Experiment bench.")
    if selected_edge_ids:
        selected_id = int(selected_edge_ids[0])
        selected_row = edges.loc[selected_id]
        st.session_state["studio_edge_selection"] = f"{selected_id} · {selected_row.source} → {selected_row.target} · {selected_row.transmitter} · {selected_row.neuropil}"
        st.info(f"Selected connection record {selected_id}. Its details are shown below.")

    st.divider()
    st.subheader("Edit a connection")
    edge_options = [
        f"{int(i)} · {row.source} → {row.target} · {row.transmitter} · {row.neuropil}"
        for i, row in edges.iterrows()
    ]
    current_edge = st.session_state.get("studio_edge_selection", edge_options[0])
    chosen_label = st.selectbox("Search all observed connection records", edge_options,
        index=edge_options.index(current_edge) if current_edge in edge_options else 0, key="studio_edge_selection")
    chosen_i = int(chosen_label.split(" · ", 1)[0])
    selected_edge = edges.loc[chosen_i]
    a, b, c = st.columns(3)
    a.metric("From neuron", str(selected_edge.source))
    b.metric("To neuron", str(selected_edge.target))
    c.metric("Transmitter annotation", str(selected_edge.transmitter))
    st.caption(f"Neuropil: {selected_edge.neuropil} · Uploaded weight: {float(selected_edge.weight):.4g}")
    edit = st.session_state["circuit_edge_edits"].get(chosen_i, {"enabled": True, "weight": float(selected_edge.weight)})
    x, y = st.columns(2)
    with x:
        edited_enabled = st.checkbox("Include connection in experimental model", value=bool(edit["enabled"]), key=f"edge_enabled_{chosen_i}")
    with y:
        edited_weight = st.number_input("Experimental model weight", min_value=0.0, max_value=1000000.0,
            value=float(edit["weight"]), step=0.1, key=f"edge_weight_{chosen_i}")
    if st.button("Apply connection edit", key="apply_edge_edit"):
        st.session_state["circuit_edge_edits"][chosen_i] = {"enabled": edited_enabled, "weight": edited_weight}
        st.success("Experimental copy updated.")
        st.rerun()

    st.divider()
    st.subheader("Add a hypothetical connection")
    left, right = st.columns(2)
    with left:
        new_source = st.selectbox("Presynaptic neuron", nodes, key="hyp_source")
        new_target = st.selectbox("Postsynaptic neuron", nodes, key="hyp_target")
    with right:
        new_tx = st.selectbox("Model annotation", ["ACH", "DA", "GABA", "GLUT", "HYPOTHETICAL_UNKNOWN"], key="hyp_tx")
        new_weight = st.number_input("Hypothetical weight", min_value=0.0, max_value=1000000.0, value=1.0, step=0.1, key="hyp_weight")
    if st.button("Add hypothetical connection", key="add_hyp_edge"):
        if new_source == new_target:
            st.error("Choose two different neurons.")
        else:
            st.session_state["hypothetical_edges"].append({
                "source": str(new_source), "target": str(new_target), "weight": float(new_weight),
                "neuropil": "Hypothetical", "transmitter": str(new_tx), "provenance": "HYPOTHETICAL"
            })
            st.success("Hypothetical connection added to the experimental copy.")
            st.rerun()
    if st.session_state["hypothetical_edges"]:
        st.dataframe(pd.DataFrame(st.session_state["hypothetical_edges"]), use_container_width=True, hide_index=True)
        if st.button("Clear hypothetical connections", key="clear_hyp_edges"):
            st.session_state["hypothetical_edges"] = []
            st.rerun()
    if st.button("Reset all circuit edits", key="reset_circuit"):
        st.session_state["circuit_edge_edits"] = {}
        st.session_state["hypothetical_edges"] = []
        st.success("Experimental copy reset.")
        st.rerun()

# Build model matrices from an editable overlay while retaining provenance.
working_edges = edges.copy()
working_edges["provenance"] = "OBSERVED_UPLOAD"
for edge_i, edit in st.session_state["circuit_edge_edits"].items():
    if edge_i < len(working_edges):
        if not edit["enabled"]:
            working_edges = working_edges.drop(index=edge_i)
        else:
            working_edges.loc[edge_i, "weight"] = float(edit["weight"])
if st.session_state["hypothetical_edges"]:
    working_edges = pd.concat([working_edges, pd.DataFrame(st.session_state["hypothetical_edges"])], ignore_index=True)
working_edges = working_edges.reset_index(drop=True)
active_src = working_edges.source.map(node_to_idx).to_numpy(dtype=int)
active_dst = working_edges.target.map(node_to_idx).to_numpy(dtype=int)
active_weights = working_edges.weight.to_numpy(dtype=float)
active_fast_matrix, active_da_matrix, active_da_mask = edge_matrices(
    working_edges, active_src, active_dst, active_weights, len(nodes)
)
st.session_state["active_circuit_summary"] = {
    "observed_edges_in_model": int((working_edges.provenance == "OBSERVED_UPLOAD").sum()),
    "hypothetical_edges": int((working_edges.provenance == "HYPOTHETICAL").sum()),
    "disabled_or_removed_observed_edges": int(len(edges) - (working_edges.provenance == "OBSERVED_UPLOAD").sum())
}



with experiment_tab:
    st.subheader("Pathway perturbation study")
    st.write("Configure a reference condition, select a DA-labelled source pathway, apply a model-only perturbation, and inspect the downstream network response.")
    st.info("Interpretation boundary: 'block' means setting the selected DA-labelled matrix contribution to zero; 'increase' scales its model contribution. Neither operation simulates dopamine release, concentration, receptor occupancy, a drug, or a clinical intervention.")
    candidate_sources=da_sources if da_sources else nodes
    source_pick=st.selectbox("Choose a starting point in the pathway",candidate_sources,index=0,
        help="Choose a neuron that appears as the source of a DA-labelled edge in your uploaded dataset.")
    default_stim=[source_pick] if source_pick in node_to_idx else []
    if "visual_selected_nodes" in st.session_state:
        default_stim=[x for x in st.session_state["visual_selected_nodes"] if x in node_to_idx] or default_stim
        # Sync graph selections into the experiment control before the widget is instantiated.
        st.session_state["experiment_stimulated_nodes"] = default_stim
    stimulated_nodes=st.multiselect("Choose neurons to stimulate",nodes,default=default_stim,
        key="experiment_stimulated_nodes",
        help="These selected neurons receive an external model input during the time window below.")
    if source_pick in set(da_sources):
        source_rows=da_edges[da_edges.source.astype(str)==str(source_pick)]
        st.caption(f"Selected source has {source_rows.target.nunique()} distinct DA-labelled target nodes in this edge export.")


    st.markdown("#### Optional region-level suppression")
    region_options = ["No region suppression"] + sorted(working_edges.neuropil.astype(str).unique().tolist())
    blocked_region = st.selectbox("Neuropil to suppress in perturbed run", region_options,
        help="Excludes edge records annotated to this neuropil from the perturbed model copy only. This is a computational scenario, not a biological lesion.")
    st.caption("The reference run retains all regions; the comparison run omits connections annotated to the selected neuropil.")

    st.markdown("#### Study condition")
    preset_labels = {
        "Reference · selected pathway unchanged": 1.0,
        "Reduced · lower model contribution": 0.5,
        "Blocked · selected pathway contribution off": 0.0,
        "Increased · higher model contribution": 1.5,
    }
    preset = st.selectbox("Select computational condition", list(preset_labels),
        help="These are in-silico sensitivity scenarios. They are not drug, treatment or dopamine-release settings.")
    da_multiplier = float(preset_labels[preset])
    st.metric("Selected pathway model factor", f"{da_multiplier:.2f}×")
    st.caption("0.00 = blocked in the model · 0.50 = reduced · 1.00 = reference · 1.50 = increased model contribution.")
    selected_source_rows = da_edges[da_edges.source.astype(str) == str(source_pick)]
    st.caption(f"Pathway selected: {source_pick} → {selected_source_rows.target.nunique()} distinct recorded DA-labelled targets · {len(selected_source_rows)} edge records.")
    st.markdown("#### Simulation protocol")
    c1,c2,c3=st.columns(3)
    with c1:
        duration=st.slider("Duration (ms)",100,1500,400,50)
        external=st.slider("Background input current",0.0,40.0,18.0,0.5)
        stimulus=st.slider("Selected-node input amplitude",0.0,40.0,8.0,0.5)
    with c2:
        stim_start=st.slider("Input start (ms)",0,1200,50,10)
        stim_end=st.slider("Input end (ms)",50,1500,200,10)
        noise=st.slider("Noise standard deviation",0.0,2.0,0.15,0.05)
    with c3:
        syn_gain=st.slider("Fast synaptic gain",0.0,0.10,0.015,0.001,format="%.3f")
        da_gain=st.slider("DA-term model gain",0.0,3.0,1.0,0.1,
            help="A dimensionless model setting; not dopamine concentration or receptor activity.")
    seed=int(st.number_input("Matched random seed",0,999999,7))
    plasticity=st.checkbox("Enable exploratory STDP-inspired weight updates",False)
    learning_rate=st.number_input("Plasticity learning rate",0.0,0.01,0.0005,0.0001,format="%.4f",disabled=not plasticity)
    stim_indices=[node_to_idx[x] for x in stimulated_nodes if x in node_to_idx]
    stim_end_effective=min(duration,max(stim_start+1,stim_end))
    if not stimulated_nodes:
        st.info("No nodes selected: simulations will use background input only.")

    if st.button("Run baseline vs perturbed experiment",type="primary",use_container_width=True):
        cfg=LIFConfig(duration_ms=float(duration),external_current=float(external),noise_std=float(noise),
            synaptic_gain=float(syn_gain),dopamine_multiplier=1.0,dopamine_gain=float(da_gain),
            seed=seed,plasticity=plasticity,learning_rate=float(learning_rate))
        # Isolate the selected source neuron's DA-labelled outgoing row. Other DA-labelled
        # connections remain unchanged, so this is a pathway-specific matrix perturbation.
        if blocked_region == "No region suppression":
            pert_fast, pert_da = active_fast_matrix.copy(), active_da_matrix.copy()
        else:
            region_copy = working_edges[working_edges.neuropil.astype(str) != str(blocked_region)].copy()
            rsrc = region_copy.source.map(node_to_idx).to_numpy(dtype=int)
            rdst = region_copy.target.map(node_to_idx).to_numpy(dtype=int)
            rw = region_copy.weight.to_numpy(dtype=float)
            pert_fast, pert_da, _ = edge_matrices(region_copy, rsrc, rdst, rw, len(nodes))
        source_idx = node_to_idx.get(str(source_pick))
        if source_idx is not None:
            source_selector = __import__("scipy.sparse", fromlist=["diags"]).diags(
                [1.0 if i == source_idx else 0.0 for i in range(len(nodes))], format="csr")
            selected_path_da = source_selector @ pert_da
        else:
            selected_path_da = pert_da * 0.0
        other_da = pert_da - selected_path_da
        scenario_da_matrix = other_da + selected_path_da * float(da_multiplier)
        with st.spinner("Running matched reference and perturbed network simulations..."):
            unperturbed=run_lif(active_fast_matrix,active_da_matrix,cfg,stim_indices,0.0,stim_start,stim_end_effective)
            stimulated_base=run_lif(active_fast_matrix,active_da_matrix,cfg,stim_indices,stimulus,stim_start,stim_end_effective)
            perturbed=run_lif(pert_fast,scenario_da_matrix,cfg,stim_indices,stimulus,stim_start,stim_end_effective)
        st.session_state["experiment"]={"unperturbed":unperturbed,"baseline":stimulated_base,"perturbed":perturbed,
            "stimulated_nodes":stimulated_nodes,"source_pick":source_pick,"pathway_targets":selected_source_rows.target.astype(str).drop_duplicates().tolist(),"settings":{
            "duration_ms":duration,"background_current":external,"stimulus_amplitude":stimulus,
            "stimulus_start_ms":stim_start,"stimulus_end_ms":stim_end_effective,"noise_std":noise,
            "synaptic_gain":syn_gain,"da_multiplier":da_multiplier,"da_gain":da_gain,
            "seed":seed,"plasticity":plasticity,"learning_rate":learning_rate,"blocked_neuropil":blocked_region}}

    exp=st.session_state.get("experiment")
    if exp:
        unperturbed=exp["unperturbed"]; baseline=exp["baseline"]; perturbed=exp["perturbed"]
        st.divider()
        st.subheader("Downstream response assessment")
        st.caption(f"Reference condition versus {exp['settings']['da_multiplier']:.2f}× contribution from selected source {exp['source_pick']}; all other DA-labelled source rows remain at reference contribution.")
        st.subheader("Network-level summary")
        k1,k2,k3,k4=st.columns(4)
        k1.metric("Mean rate · stimulated baseline",f"{baseline['mean_rate']:.2f} Hz")
        k2.metric("Mean rate · DA perturbed",f"{perturbed['mean_rate']:.2f} Hz",f"{perturbed['mean_rate']-baseline['mean_rate']:+.2f} Hz")
        k3.metric("Active nodes · perturbed",f"{perturbed['active_fraction']*100:.1f}%")
        k4.metric("Total spikes · perturbed",f"{perturbed['total_spikes']:,}")
        compare=pd.DataFrame([
          {"Scenario":"No node pulse · DA × 1.0","Mean rate (Hz)":unperturbed["mean_rate"],"Active fraction":unperturbed["active_fraction"],"Total spikes":unperturbed["total_spikes"]},
          {"Scenario":"Node pulse · DA × 1.0","Mean rate (Hz)":baseline["mean_rate"],"Active fraction":baseline["active_fraction"],"Total spikes":baseline["total_spikes"]},
          {"Scenario":f"Selected pathway × {exp['settings']['da_multiplier']:.2f}","Mean rate (Hz)":perturbed["mean_rate"],"Active fraction":perturbed["active_fraction"],"Total spikes":perturbed["total_spikes"]}])
        st.dataframe(compare,use_container_width=True,hide_index=True)
        fig=go.Figure()
        fig.add_trace(go.Histogram(x=baseline["rates"],name="Stimulated baseline",opacity=.6))
        fig.add_trace(go.Histogram(x=perturbed["rates"],name="DA perturbed",opacity=.6))
        fig.update_layout(barmode="overlay",title="Node firing-rate distributions",xaxis_title="Simulated firing rate (Hz)",yaxis_title="Node count")
        st.plotly_chart(fig,use_container_width=True)

        delta=perturbed["rates"]-baseline["rates"]
        response=pd.DataFrame({"node_id":nodes,"baseline_rate_hz":baseline["rates"],
            "perturbed_rate_hz":perturbed["rates"],"delta_rate_hz":delta,"absolute_delta_hz":np.abs(delta)})
        response=response.merge(annotations[["node_id","in_degree","out_degree","observed_transmitters","observed_neuropils"]],on="node_id",how="left")
        response=response.sort_values("absolute_delta_hz",ascending=False)
        st.markdown("#### Downstream node response ranking")
        st.caption("Ranked by absolute change between matched stimulated simulations; this is a model sensitivity ranking, not a validated biological vulnerability ranking.")
        st.dataframe(response.head(30),use_container_width=True,hide_index=True)
        st.plotly_chart(px.bar(response.head(20).sort_values("delta_rate_hz"),x="delta_rate_hz",y="node_id",
            orientation="h",color="delta_rate_hz",color_continuous_midpoint=0,title="Largest simulated node-response changes"),use_container_width=True)

        plot_ids=[]
        for node in exp["stimulated_nodes"][:2]:
            if node in node_to_idx: plot_ids.append(node)
        for node in response.node_id.head(3):
            if node not in plot_ids: plot_ids.append(node)
        if plot_ids:
            vf=go.Figure()
            times=np.arange(perturbed["voltage"].shape[0])
            for node in plot_ids[:5]:
                vf.add_trace(go.Scatter(x=times,y=perturbed["voltage"][:,node_to_idx[node]],mode="lines",name=str(node)))
            vf.update_layout(title="Membrane-voltage traces · perturbed scenario",xaxis_title="Time (ms)",yaxis_title="Model voltage (mV)")
            st.plotly_chart(vf,use_container_width=True)

        path_edges=da_edges[da_edges.source.astype(str)==str(exp["source_pick"])][["source","target","neuropil","weight","transmitter"]]
        st.markdown("#### Selected DA-associated source → downstream targets")
        if len(path_edges):
            path_response=path_edges.merge(response[["node_id","baseline_rate_hz","perturbed_rate_hz","delta_rate_hz"]],left_on="target",right_on="node_id",how="left").drop(columns=["node_id"])
            st.markdown("##### Direct-target response")
            st.caption("These are the recorded direct targets of the selected source. Their simulated rate changes are model outputs, not measured biological responses.")
            direct_targets = path_response.drop_duplicates("target").sort_values("delta_rate_hz", key=lambda x: x.abs(), ascending=False).head(25)
            st.plotly_chart(px.bar(direct_targets.sort_values("delta_rate_hz"),
                x="delta_rate_hz", y="target", orientation="h",
                title="Simulated firing-rate change in direct pathway targets",
                labels={"delta_rate_hz":"Change in simulated firing rate (Hz)","target":"Target neuron ID"}),
                use_container_width=True)
            st.dataframe(path_response.sort_values("weight",ascending=False).head(50),use_container_width=True,hide_index=True)
        else:
            st.info("No outgoing DA-labelled edges were found for the selected source.")
        st.download_button("Download node responses",response.to_csv(index=False).encode(),file_name="dopafly_node_responses.csv",mime="text/csv")
        st.download_button("Download scenario metrics",compare.to_csv(index=False).encode(),file_name="dopafly_scenario_metrics.csv",mime="text/csv")
        manifest={"project":"DopaFly","nodes_modelled":len(nodes),"edges_modelled":len(working_edges),"da_edges_modelled":int(active_da_mask.sum()),
            "stimulated_nodes":exp["stimulated_nodes"],"settings":exp["settings"],
            "perturbation_scope":"selected source neuron's DA-labelled outgoing matrix row only; other DA-labelled rows unchanged","interpretation":"exploratory simulated neural dynamics; not a validated behavioural or disease prediction; model scaling is not dopamine release or pharmacology"}
        st.download_button("Download experiment manifest",json.dumps(manifest,indent=2).encode(),file_name="dopafly_experiment_manifest.json",mime="application/json")

with pathway_tab:
    st.subheader("Visual pathway explorer")
    st.write("Follow recorded DA-labelled connections from a selected source. Select points on the graph to collect neuron IDs for the experiment controls.")
    st.info("The map shows recorded connectivity, not a complete biological pathway or proof of dopamine release/receptor activation.")
    if da_edges.empty:
        st.warning("No DA-labelled edges detected. Check transmitter labels and dataset provenance.")
    else:
        a,b,c=st.columns(3)
        a.metric("DA edge records",f"{len(da_edges):,}")
        b.metric("Presynaptic sources",f"{len(da_sources):,}")
        c.metric("Postsynaptic targets",f"{len(da_targets):,}")
        pathway_source=st.selectbox("Inspect DA-associated source",da_sources,key="pathway_source")
        source_edges=da_edges[da_edges.source.astype(str)==str(pathway_source)].sort_values("weight",ascending=False)
        # Compact two-layer map: selected source -> recorded DA-labelled targets.
        shown_targets=source_edges.target.astype(str).drop_duplicates().head(35).tolist()
        graph_nodes=[str(pathway_source)]+shown_targets
        gx={str(pathway_source):0.0}; gy={str(pathway_source):0.0}
        for j,nid in enumerate(shown_targets):
            angle=(2*np.pi*j/max(1,len(shown_targets))) - np.pi/2
            gx[nid]=1.0+0.15*np.cos(angle); gy[nid]=np.sin(angle)
        edge_x=[]; edge_y=[]
        for _,er in source_edges[source_edges.target.astype(str).isin(shown_targets)].iterrows():
            target_id=str(er.target)
            edge_x += [gx[str(pathway_source)],gx[target_id],None]
            edge_y += [gy[str(pathway_source)],gy[target_id],None]
        graph=go.Figure()
        graph.add_trace(go.Scatter(x=edge_x,y=edge_y,mode="lines",line=dict(width=1.5,color="#8b9bb4"),
            hoverinfo="skip",name="DA-labelled connections"))
        graph.add_trace(go.Scatter(x=[gx[n] for n in graph_nodes],y=[gy[n] for n in graph_nodes],
            mode="markers+text",text=graph_nodes,textposition="top center",
            marker=dict(size=[24]+[14]*len(shown_targets),color=["#e09b45"]+["#4d91c6"]*len(shown_targets),
                line=dict(width=1,color="white")),
            customdata=graph_nodes,hovertemplate="Neuron ID: %{customdata}<extra></extra>",name="Neurons"))
        graph.update_layout(title=f"Recorded DA-labelled outputs from neuron {pathway_source}",
            xaxis=dict(visible=False),yaxis=dict(visible=False),height=470,
            margin=dict(l=10,r=10,t=55,b=10),showlegend=False,clickmode="event+select",
            dragmode="lasso")
        selected_graph=st.plotly_chart(graph,use_container_width=True,key="pathway_graph",
            on_select="rerun",selection_mode=("points",))
        try:
            chosen=[str(p.get("customdata")) for p in selected_graph.selection.points if p.get("customdata") is not None]
            if chosen:
                st.session_state["visual_selected_nodes"]=chosen
                st.success(f"Selected {len(chosen)} neuron(s). These are prefilled in the experiment's neuron selector.")
        except Exception:
            pass
        st.caption("Tip: use box or lasso selection to select nodes. Orange = chosen source; blue = recorded DA-labelled targets.")
        st.dataframe(source_edges.head(100),use_container_width=True,hide_index=True)
        targets=da_edges.groupby("target",as_index=False).agg(edge_records=("source","size"),weight_sum=("weight","sum")).sort_values("weight_sum",ascending=False).head(25)
        st.plotly_chart(px.bar(targets,x="weight_sum",y="target",orientation="h",title="Most represented DA-labelled target nodes"),use_container_width=True)
    st.divider()
    st.subheader("Connectome edge browser")
    f1,f2=st.columns(2)
    with f1: region=st.selectbox("Neuropil",["All"]+sorted(edges.neuropil.unique().tolist()))
    with f2: transmitter=st.selectbox("Transmitter",["All"]+sorted(edges.transmitter.unique().tolist()))
    view=edges.copy()
    if region!="All": view=view[view.neuropil==region]
    if transmitter!="All": view=view[view.transmitter==transmitter]
    st.caption(f"{len(view):,} records after filtering.")
    st.dataframe(view.sort_values("weight",ascending=False).head(500),use_container_width=True,hide_index=True)
    st.download_button("Download filtered connectome",view.to_csv(index=False).encode(),file_name="dopafly_filtered_connectome.csv",mime="text/csv")

with sweep_tab:
    st.subheader("DA-parameter response surface")
    st.write("Run a matched-seed parameter sweep to inspect how network-level activity changes across DA-labelled-edge multiplier settings.")
    default_values=[0.0,0.25,0.5,0.75,1.0,1.25,1.5,2.0]
    sweep_values=st.multiselect("DA multiplier values",options=[round(x,2) for x in np.arange(0,2.01,0.05)],default=default_values)
    a,b,c=st.columns(3)
    with a: sweep_duration=st.select_slider("Duration (ms)",options=[100,200,300,400,500,750,1000],value=300)
    with b: sweep_current=st.slider("Background current",0.0,40.0,18.0,0.5)
    with c: sweep_noise=st.slider("Noise",0.0,1.0,0.15,0.05)
    sweep_seed=int(st.number_input("Sweep seed",0,999999,17,key="sweep_seed"))
    sweep_nodes=st.multiselect("Nodes receiving input during sweep",nodes,default=[])
    sweep_amp=st.slider("Sweep input amplitude",0.0,40.0,8.0,0.5)
    sweep_start=st.slider("Sweep input start (ms)",0,500,50,10)
    sweep_end=st.slider("Sweep input end (ms)",50,1000,200,10)
    if st.button("Run DA parameter sweep",type="primary",use_container_width=True):
        if not sweep_values:
            st.error("Select at least one DA multiplier.")
        else:
            idxs=[node_to_idx[x] for x in sweep_nodes if x in node_to_idx]
            cfg=LIFConfig(duration_ms=float(sweep_duration),external_current=float(sweep_current),noise_std=float(sweep_noise),seed=sweep_seed)
            rows=[]
            with st.spinner(f"Running {len(sweep_values)} parameter settings..."):
                for mult in sorted(sweep_values):
                    result=run_lif(active_fast_matrix,active_da_matrix,LIFConfig(**{**cfg.__dict__,"dopamine_multiplier":float(mult)}),
                        idxs,sweep_amp,sweep_start,min(sweep_duration,max(sweep_start+1,sweep_end)))
                    rows.append({"DA multiplier":mult,"Mean firing rate (Hz)":result["mean_rate"],"Active fraction":result["active_fraction"],"Total spikes":result["total_spikes"]})
            st.session_state["sweep_results"]=pd.DataFrame(rows)
    sweep_df=st.session_state.get("sweep_results")
    if sweep_df is not None:
        st.dataframe(sweep_df,use_container_width=True,hide_index=True)
        sf=go.Figure()
        sf.add_trace(go.Scatter(x=sweep_df["DA multiplier"],y=sweep_df["Mean firing rate (Hz)"],mode="lines+markers",name="Mean rate"))
        sf.update_layout(title="Network mean-rate sensitivity curve",xaxis_title="DA-labelled edge multiplier",yaxis_title="Mean simulated rate (Hz)")
        st.plotly_chart(sf,use_container_width=True)
        st.download_button("Download parameter sweep",sweep_df.to_csv(index=False).encode(),file_name="dopafly_parameter_sweep.csv",mime="text/csv")

with methods_tab:
    st.subheader("How to use DopaFly")
    st.markdown("""
1. **Upload** the original connectome edge-list CSV in the sidebar.
2. **Explore** the orange source neuron and blue DA-labelled target neurons in the pathway map.
3. **Select** neurons and open the Experiment bench.
4. **Choose** a guided scenario, then adjust the simple controls if needed.
5. **Run** the matched comparison and inspect network activity, individual node changes and voltage traces.
6. **Export** result tables and experiment settings for review.
""")
    st.subheader("Model assumptions and provenance")
    st.markdown("""
**Represented in this workbench**
- Directed sparse connectome: W[i,j] denotes presynaptic i → postsynaptic j.
- GABA-labelled fast edges receive a negative sign; other fast edges are positive in this simplified implementation.
- DA-labelled edges are represented separately as a modulatory current term.
- Selected nodes can receive a time-windowed external input current.
- Baseline and DA-perturbed runs use matched model settings and random seeds.

**Not represented**
- Cell-specific Dop1R1, Dop1R2, Dop2R or DopEcR expression and intracellular signalling.
- Dopamine concentration, release kinetics, reuptake, pharmacokinetics or drug effects.
- A validated mapping from firing rates to locomotion, sleep, learning or Parkinson's disease severity.
- Whole-brain coverage unless established by the supplied dataset.

The DA multiplier is a dimensionless model sensitivity parameter. Use results to formulate computational hypotheses for expert review, not as validated biological or clinical predictions.
""")
    st.json({"raw_input_rows":int(len(raw)),"normalized_edges":int(len(edges_all)),"modelled_edges":int(len(edges)),
        "nodes_total_in_upload":int(total_nodes),"nodes_modelled":int(len(nodes)),
        "neuropils":sorted(edges.neuropil.unique().tolist()),"transmitter_labels":sorted(edges.transmitter.unique().tolist()),
        "DA_edges_modelled":int(len(da_edges)),"model":"exploratory current-based LIF"})

st.caption("DopaFly · Dry-lab hypothesis-prioritisation prototype supporting the 3Rs (Replacement, Reduction, Refinement). It may help reduce or target follow-up animal studies, but is not validated to replace all preclinical studies, establish efficacy, or support clinical decisions. Validate data provenance, model assumptions and predictions experimentally.")
