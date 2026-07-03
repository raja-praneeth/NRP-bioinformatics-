"""
umap_engine.py — UMAP computation for 93,975 NRPS sequences
Handles batch processing and generates Plotly interactive scatter plot.
"""

import logging
import pickle
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import umap

logger = logging.getLogger("umap_engine")

REPORTS_DIR = Path(__file__).parent.parent / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# Domain-type class color palette
DOMAIN_COLORS = {
    "biosynthetic":        "#00d4aa",
    "nrps":                "#9b59b6",
    "pks":                 "#4d96ff",
    "cytochrome p450":     "#6bcb77",
    "glycosyltransferase": "#f39c12",
    "transporter":         "#e74c3c",
    "regulator":           "#f1c40f",
    "unknown":             "#888888",
    "novel":               "#ff8c00",
}

def compute_umap(
    X: np.ndarray,
    n_neighbors: int = 15,
    min_dist: float = 0.1,
    metric: str = "cosine",
    batch_size: int = 10000,
    progress_callback=None,
) -> np.ndarray:
    """Standardizes, runs PCA to 50 dims, then UMAPs to 2D for speed and memory stability."""
    X_scaled = StandardScaler().fit_transform(X)
    pca_dims = min(50, X.shape[1], X.shape[0] - 1)
    
    if X.shape[0] > 5000:
        X_reduced = PCA(n_components=pca_dims, random_state=42).fit_transform(X_scaled)
    else:
        X_reduced = X_scaled

    reducer = umap.UMAP(
        n_neighbors=n_neighbors, 
        min_dist=min_dist, 
        metric=metric, 
        n_components=2, 
        random_state=42, 
        low_memory=True
    )
    return reducer.fit_transform(X_reduced)

def build_umap_plot(embedding: np.ndarray, df: pd.DataFrame, novel_indices: list = None) -> dict:
    """Builds the Plotly figure map dictionary matched to layout specifications."""
    n = len(embedding)
    domain_types = df["domain_type"].values if "domain_type" in df.columns else ["unknown"] * n
    # Force entries to lowercase strings to prevent key lookup failures
    domain_types = np.array([str(a).lower() for a in domain_types])

    seq_ids = df["seq_id"].values if "seq_id" in df.columns else [f"seq_{i}" for i in range(n)]
    organisms = df["organism"].values if "organism" in df.columns else ["Unknown"] * n

    is_novel = np.zeros(n, dtype=bool)
    if novel_indices is not None and len(novel_indices) > 0:
        is_novel[novel_indices] = True

    fig = go.Figure()

    unique_domains = [k for k in DOMAIN_COLORS.keys() if k != "novel"]
    for dt in unique_domains:
        mask = (domain_types == dt) & ~is_novel
        if not mask.any(): continue
        fig.add_trace(go.Scattergl(
            x=embedding[mask, 0], y=embedding[mask, 1], mode="markers", name=dt.title(),
            marker=dict(color=DOMAIN_COLORS.get(dt, "#888888"), size=4, opacity=0.75),
            text=[f"ID: {seq_ids[i]}<br>Organism: {organisms[i]}<br>Domain Type: {dt.title()}" for i in range(n) if mask[i]],
            hovertemplate="%{text}<extra></extra>"
        ))

    if is_novel.any():
        fig.add_trace(go.Scattergl(
            x=embedding[is_novel, 0], y=embedding[is_novel, 1], mode="markers", name="⚑ Novel Candidate",
            marker=dict(color=DOMAIN_COLORS["novel"], size=6, opacity=0.9, line=dict(color="#ffffff", width=0.5)),
            text=[f"ID: {seq_ids[i]}<br>Organism: {organisms[i]}<br><strong>⚠ POTENTIAL NOVEL CLUSTER</strong>" for i in range(n) if is_novel[i]],
            hovertemplate="%{text}<extra></extra>"
        ))

    fig.update_layout(
        paper_bgcolor="#161b22", plot_bgcolor="#161b22",
        font=dict(color="#e6edf3"),
        xaxis=dict(
            showgrid=True, gridcolor="#21262d",
            title=dict(text="UMAP Coordinate 1", font=dict(color="#8b949e")),
            tickfont=dict(color="#8b949e")
        ),
        yaxis=dict(
            showgrid=True, gridcolor="#21262d",
            title=dict(text="UMAP Coordinate 2", font=dict(color="#8b949e")),
            tickfont=dict(color="#8b949e")
        ),
        legend=dict(font=dict(color="#e6edf3"), bgcolor="#0d1117", bordercolor="#30363d", borderwidth=1),
        margin=dict(l=50, r=30, t=30, b=50)
    )
    return fig.to_dict()

def save_umap_png(fig_dict: dict, output_path: str):
    try:
        import plotly.io as pio
        fig = go.Figure(data=fig_dict.get("data"), layout=fig_dict.get("layout"))
        pio.write_image(fig, output_path, format="png", width=1600, height=900)
    except Exception as e:
        logger.warning(f"Could not save static UMAP PNG cluster graph asset: {e}")
        with open(output_path, "wb") as f:
            f.write(b"")