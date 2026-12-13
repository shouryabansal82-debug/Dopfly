from __future__ import annotations
import numpy as np
import pandas as pd
import scipy.sparse as sp

ALIASES = {
    "source": ["source", "from", "pre_root_id", "pre", "presynaptic"],
    "target": ["target", "to", "post_root_id", "post", "postsynaptic"],
    "weight": ["weight", "synapses", "syn_count", "count", "n_syn"],
    "neuropil": ["neuropil", "region"],
    "transmitter": ["neuro transmitter", "neuro_transmitter", "transmitter", "nt_type", "cell_type"],
}

def normalize_edges(raw: pd.DataFrame) -> pd.DataFrame:
    if raw is None or raw.empty:
        raise ValueError("The uploaded edge CSV is empty.")
    lower = {str(c).strip().lower(): c for c in raw.columns}
    def find(names):
        return next((lower[x] for x in names if x in lower), None)
    src, dst = find(ALIASES["source"]), find(ALIASES["target"])
    wgt, npl, nt = find(ALIASES["weight"]), find(ALIASES["neuropil"]), find(ALIASES["transmitter"])
    if src is None or dst is None:
        raise ValueError("Expected source/target, From/To, or pre_root_id/post_root_id columns.")
    out = pd.DataFrame({
        "source": raw[src].astype(str).str.strip(),
        "target": raw[dst].astype(str).str.strip(),
        "weight": pd.to_numeric(raw[wgt], errors="coerce") if wgt else 1.0,
        "neuropil": raw[npl].fillna("Unannotated").astype(str) if npl else "Unannotated",
        "transmitter": raw[nt].fillna("UNKNOWN").astype(str).str.upper() if nt else "UNKNOWN",
    })
    out["weight"] = pd.to_numeric(out["weight"], errors="coerce").fillna(1.0)
    out = out[out.source.ne("") & out.target.ne("") & np.isfinite(out.weight) & out.weight.gt(0)].copy()
    if out.empty:
        raise ValueError("No valid positive-weight edges remain after normalization.")
    return out.groupby(["source","target","neuropil","transmitter"], as_index=False)["weight"].sum()

def build_connectome(edges: pd.DataFrame, max_nodes: int | None = None):
    nodes = sorted(set(edges.source) | set(edges.target))
    if max_nodes and len(nodes) > max_nodes:
        incident = pd.concat([
            edges[["source","weight"]].rename(columns={"source":"node"}),
            edges[["target","weight"]].rename(columns={"target":"node"})
        ]).groupby("node").weight.sum()
        keep = set(incident.nlargest(max_nodes).index.astype(str))
        edges = edges[edges.source.isin(keep) & edges.target.isin(keep)].copy()
        nodes = sorted(set(edges.source) | set(edges.target))
    lookup = {node:i for i,node in enumerate(nodes)}
    src = edges.source.map(lookup).to_numpy(dtype=int)
    dst = edges.target.map(lookup).to_numpy(dtype=int)
    weights = edges.weight.to_numpy(dtype=float)
    adjacency = sp.coo_matrix((weights,(src,dst)),shape=(len(nodes),len(nodes))).tocsr()
    adjacency.sum_duplicates()
    return nodes, adjacency, src, dst, weights, edges.reset_index(drop=True)

def node_summary(edges, nodes):
    rows=[]
    for node in nodes:
        outgoing=edges[edges.source==node]; incoming=edges[edges.target==node]
        labels=pd.concat([outgoing.transmitter,incoming.transmitter]).dropna()
        regions=pd.concat([outgoing.neuropil,incoming.neuropil]).dropna()
        rows.append({"node_id":node,"in_degree":int(incoming.source.nunique()),
          "out_degree":int(outgoing.target.nunique()),"incoming_synapses":float(incoming.weight.sum()),
          "outgoing_synapses":float(outgoing.weight.sum()),
          "observed_transmitters":", ".join(sorted(set(labels))),
          "observed_neuropils":", ".join(sorted(set(regions)))})
    return pd.DataFrame(rows)

def edge_matrices(edges, src, dst, weights, n, inhibitory_labels=("GABA",)):
    tx=edges.transmitter.fillna("UNKNOWN").astype(str).str.upper().to_numpy()
    da_mask=np.array([x=="DA" or x.startswith("DA_") or "DOPAMINE" in x for x in tx])
    inhibitory=np.array([any(label in x for label in inhibitory_labels) for x in tx])
    fast_mask=~da_mask
    fast_w=weights.copy(); fast_w[inhibitory]*=-1.0
    da_w=weights.copy()
    fast=sp.coo_matrix((fast_w[fast_mask],(src[fast_mask],dst[fast_mask])),shape=(n,n)).tocsr()
    da=sp.coo_matrix((da_w[da_mask],(src[da_mask],dst[da_mask])),shape=(n,n)).tocsr()
    for matrix in (fast,da):
        row_sum=np.asarray(np.abs(matrix).sum(axis=1)).ravel()
        scale=float(np.max(row_sum)) if row_sum.size else 1.0
        if scale>0: matrix.data/=scale
    return fast,da,da_mask

def edge_summary(edges):
    return {"edge_records":int(len(edges)),"nodes":int(len(set(edges.source)|set(edges.target))),
      "neuropils":int(edges.neuropil.nunique()),"transmitter_labels":int(edges.transmitter.nunique()),
      "da_edge_records":int(edges.transmitter.astype(str).str.upper().eq("DA").sum())}
