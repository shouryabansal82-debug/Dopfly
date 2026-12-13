
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp


ALIASES = {
    "source": [
        "source", "from", "pre_root_id", "pre", "presynaptic"
    ],
    "target": [
        "target", "to", "post_root_id", "post", "postsynaptic"
    ],
    "weight": [
        "weight", "synapses", "syn_count", "count", "n_syn"
    ],
    "neuropil": ["neuropil", "region"],
    "transmitter": [
        "neuro transmitter", "neuro_transmitter",
        "transmitter", "nt_type", "cell_type"
    ],
}


def _is_da(label: Any) -> bool:
    value = str(label).strip().upper()
    return (
        value == "DA"
        or value.startswith("DA_")
        or "DOPAMINE" in value
    )


def normalize_edges(raw: pd.DataFrame) -> pd.DataFrame:
    if raw is None or raw.empty:
        raise ValueError("The edge CSV is empty.")

    columns = {
        str(column).strip().lower(): column
        for column in raw.columns
    }

    def find(names):
        return next(
            (columns[name] for name in names if name in columns),
            None
        )

    source_col = find(ALIASES["source"])
    target_col = find(ALIASES["target"])
    weight_col = find(ALIASES["weight"])
    neuropil_col = find(ALIASES["neuropil"])
    transmitter_col = find(ALIASES["transmitter"])

    if source_col is None or target_col is None:
        raise ValueError(
            "Missing source/target columns. Supported names include "
            "source/target, from/to and pre_root_id/post_root_id."
        )

    source = raw[source_col].astype("string").str.strip()
    target = raw[target_col].astype("string").str.strip()

    if weight_col is not None:
        weights = pd.to_numeric(
            raw[weight_col], errors="coerce"
        )
    else:
        weights = pd.Series(1.0, index=raw.index)

    neuropil = (
        raw[neuropil_col].fillna("Unannotated").astype(str).str.strip()
        if neuropil_col is not None
        else pd.Series("Unannotated", index=raw.index)
    )

    transmitter = (
        raw[transmitter_col].fillna("UNKNOWN").astype(str).str.strip().str.upper()
        if transmitter_col is not None
        else pd.Series("UNKNOWN", index=raw.index)
    )

    out = pd.DataFrame({
        "source": source,
        "target": target,
        "weight": weights,
        "neuropil": neuropil,
        "transmitter": transmitter,
    })

    valid_ids = (
        out["source"].notna()
        & out["target"].notna()
        & out["source"].ne("")
        & out["target"].ne("")
        & out["source"].str.lower().ne("nan")
        & out["target"].str.lower().ne("nan")
    )

    valid_weights = (
        pd.to_numeric(out["weight"], errors="coerce").notna()
        & np.isfinite(pd.to_numeric(out["weight"], errors="coerce"))
        & pd.to_numeric(out["weight"], errors="coerce").gt(0)
    )

    out = out.loc[valid_ids & valid_weights].copy()

    if out.empty:
        raise ValueError(
            "No valid edges remain. Check identifiers and positive weights."
        )

    out["source"] = out["source"].astype(str)
    out["target"] = out["target"].astype(str)
    out["weight"] = out["weight"].astype(float)

    out["neuropil"] = out["neuropil"].replace("", "Unannotated")
    out["transmitter"] = out["transmitter"].replace("", "UNKNOWN")

    out = (
        out.groupby(
            ["source", "target", "neuropil", "transmitter"],
            as_index=False
        )["weight"]
        .sum()
    )

    return out.reset_index(drop=True)


def load_edges(source) -> pd.DataFrame:
    """Load and normalize an uploaded file, path, or DataFrame."""

    if isinstance(source, pd.DataFrame):
        raw = source.copy()
    elif hasattr(source, "read"):
        raw = pd.read_csv(source)
    else:
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"Dataset not found: {path}")
        raw = pd.read_csv(path)

    return normalize_edges(raw)


def build_connectome(
    edges: pd.DataFrame,
    max_nodes: int | None = None
):
    edges = normalize_edges(edges)

    all_nodes = sorted(
        set(edges["source"]) | set(edges["target"])
    )

    if max_nodes is not None:
        if max_nodes < 2:
            raise ValueError("max_nodes must be at least 2.")

        if len(all_nodes) > max_nodes:
            incident = pd.concat([
                edges[["source", "weight"]].rename(
                    columns={"source": "node"}
                ),
                edges[["target", "weight"]].rename(
                    columns={"target": "node"}
                ),
            ])

            importance = (
                incident.groupby("node")["weight"]
                .sum()
                .sort_values(ascending=False)
            )

            keep = set(importance.head(max_nodes).index)

            edges = edges[
                edges["source"].isin(keep)
                & edges["target"].isin(keep)
            ].copy()

    nodes = sorted(
        set(edges["source"]) | set(edges["target"])
    )

    lookup = {node: index for index, node in enumerate(nodes)}

    src = edges["source"].map(lookup).to_numpy(dtype=int)
    dst = edges["target"].map(lookup).to_numpy(dtype=int)
    weights = edges["weight"].to_numpy(dtype=float)

    # Post-by-pre convention:
    # matrix[post, pre] represents pre -> post.
    adjacency = sp.coo_matrix(
        (weights, (dst, src)),
        shape=(len(nodes), len(nodes))
    ).tocsr()

    adjacency.sum_duplicates()

    return (
        nodes,
        adjacency,
        src,
        dst,
        weights,
        edges.reset_index(drop=True),
    )


def edge_matrices(
    edges: pd.DataFrame,
    src: np.ndarray,
    dst: np.ndarray,
    weights: np.ndarray,
    n: int,
    inhibitory_labels=("GABA",),
):
    transmitter = (
        edges["transmitter"]
        .fillna("UNKNOWN")
        .astype(str)
        .str.upper()
        .to_numpy()
    )

    da_mask = np.array([_is_da(x) for x in transmitter])

    inhibitory_mask = np.array([
        any(label.upper() in value for label in inhibitory_labels)
        for value in transmitter
    ])

    fast_mask = ~da_mask

    fast_weights = weights[fast_mask].copy()
    fast_weights[inhibitory_mask[fast_mask]] *= -1.0

    da_weights = weights[da_mask].copy()

    # Rows = postsynaptic, columns = presynaptic.
    fast = sp.coo_matrix(
        (
            fast_weights,
            (dst[fast_mask], src[fast_mask])
        ),
        shape=(n, n)
    ).tocsr()

    da = sp.coo_matrix(
        (
            da_weights,
            (dst[da_mask], src[da_mask])
        ),
        shape=(n, n)
    ).tocsr()

    fast.sum_duplicates()
    da.sum_duplicates()

    # Scale each postsynaptic neuron's incoming row by the
    # largest absolute incoming row sum in that matrix.
    for matrix in (fast, da):
        row_sum = np.asarray(
            np.abs(matrix).sum(axis=1)
        ).ravel()

        scale = float(row_sum.max()) if row_sum.size else 0.0

        if scale > 0:
            matrix.data /= scale

    return fast, da, da_mask


def build_matrices(
    edges: pd.DataFrame,
    max_neurons: int | None = None
):
    (
        nodes,
        _adjacency,
        src,
        dst,
        weights,
        used_edges,
    ) = build_connectome(edges, max_nodes=max_neurons)

    fast, da, _da_mask = edge_matrices(
        used_edges,
        src,
        dst,
        weights,
        len(nodes),
    )

    return nodes, fast, da, used_edges


def node_summary(
    edges: pd.DataFrame,
    nodes: list[str]
) -> pd.DataFrame:
    rows = []

    for node in nodes:
        outgoing = edges[edges["source"] == node]
        incoming = edges[edges["target"] == node]

        labels = pd.concat([
            outgoing["transmitter"],
            incoming["transmitter"],
        ]).dropna()

        regions = pd.concat([
            outgoing["neuropil"],
            incoming["neuropil"],
        ]).dropna()

        rows.append({
            "node_id": node,
            "in_degree": int(incoming["source"].nunique()),
            "out_degree": int(outgoing["target"].nunique()),
            "incoming_synapses": float(incoming["weight"].sum()),
            "outgoing_synapses": float(outgoing["weight"].sum()),
            "observed_transmitters": ", ".join(
                sorted(set(labels.astype(str)))
            ),
            "observed_neuropils": ", ".join(
                sorted(set(regions.astype(str)))
            ),
        })

    return pd.DataFrame(rows)


def edge_summary(edges: pd.DataFrame) -> dict:
    da_count = edges["transmitter"].astype(str).map(_is_da).sum()

    return {
        "edge_records": int(len(edges)),
        "nodes": int(
            len(set(edges["source"]) | set(edges["target"]))
        ),
        "unique_neurons": int(
            len(set(edges["source"]) | set(edges["target"]))
        ),
        "neuropils": int(edges["neuropil"].nunique()),
        "transmitter_labels": int(edges["transmitter"].nunique()),
        "da_edge_records": int(da_count),
    }
