"""
Network Pharmacology Advanced Visualizations Engine
===================================================
Publication-grade visualizers and analytics according to international network
pharmacology and systems biology reporting standards:

1. Target Intersection Plots:
   - Venn Diagrams: 2-set, 3-set, and multi-set Venn diagrams showing overlapping
     target genes between bioactive compounds/herbs and target disease profiles.
   - UpSet Plots: Scalable intersection visualization for >4 or 5 datasets,
     displaying intersection sizes, set sizes, and the dot matrix of set membership.

2. Interaction & Topology Network Graphs:
   - Drug-Compound-Target-Disease (D-C-T-D) Networks: Bipartite or multipartite
     hierarchical layouts mapping Herbs/Drugs -> Active Components -> Therapeutic Targets -> Diseases.
   - Protein-Protein Interaction (PPI) Networks: Physical & functional protein interactome,
     highlighting high-degree hub proteins through topological metrics (Degree, Betweenness, MCC).
   - Circular and Force-Directed Layouts: Distinct ways of arranging nodes (clustering force-directed vs
     concentric circular by attribute/type).

3. Pathway Enrichment Plots:
   - Bubble Plots (Enrichment Dot Plots): Enriched KEGG/GO pathways along Y-axis vs Gene Ratio /
     Enrichment Factor on X-axis, bubble size = target count, color gradient = statistical significance (p-value / FDR).
   - Bar Charts: Ranking top-enriched biological pathways by statistical significance (-log10 p-value) or count.
   - Chord Diagrams: Circular diagrams showing complex many-to-many relationships connecting specific
     active compounds or target genes directly to multiple metabolic or signaling pathways.
"""

import os
import sys
import math
import warnings
from typing import Dict, List, Set, Tuple, Any, Optional, Union
from collections import defaultdict, Counter

import numpy as np
import pandas as pd
import scipy.stats as stats
import networkx as nx

# Matplotlib
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.path import Path
import matplotlib.patches as patches
from matplotlib.colors import LinearSegmentedColormap, Normalize

# Suppress minor external deprecation warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# Matplotlib Venn & UpSet
try:
    import matplotlib_venn as mv
    VENN_AVAILABLE = True
except ImportError:
    VENN_AVAILABLE = False

try:
    import upsetplot
    UPSET_AVAILABLE = True
except ImportError:
    UPSET_AVAILABLE = False

# Plotly
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Local modules
from biological_data_abstractor import BiologicalDataAbstractor
from context_enrichment import DisGeNETClient
from string_db_api import StringDBPredictor
from network_layouts import NetworkVisualLayouts
from cross_validation_engine import (
    CrossValidationPlotEngine,
    TargetConsensusCrossValidator,
    ModelKFoldCrossValidator
)

# Global Publication Resolution Default (Ultra-HD 600 DPI)
DEFAULT_PUBLICATION_DPI = 600


# =============================================================================
# 1. TARGET INTERSECTION ENGINE (VENN DIAGRAMS & UPSET PLOTS)
# =============================================================================

class TargetIntersectionEngine:
    """Computes and visualizes target overlaps between drugs/compounds and disease profiles."""

    # Curated disease-target profiles for benchmark and common indications
    BENCHMARK_DISEASE_PROFILES = {
        "Rheumatoid Arthritis": {
            "TNF", "IL6", "IL1B", "PTGS2", "PTGS1", "JAK1", "JAK2", "JAK3", "STAT3",
            "MMP1", "MMP3", "MMP9", "NFKB1", "RELA", "TLR4", "VEGFA", "CXCL8"
        },
        "Osteoarthritis": {
            "PTGS2", "IL1B", "TNF", "MMP13", "MMP3", "MMP1", "ADAMTS5", "ADAMTS4",
            "NOS2", "COL2A1", "ACAN", "MAPK1", "MAPK3", "IKBKB"
        },
        "Colorectal Neoplasms": {
            "EGFR", "KRAS", "BRAF", "PIK3CA", "AKT1", "TP53", "APC", "CTNNB1",
            "PTGS2", "VEGFA", "SRC", "MET", "SMAD4", "CASP3", "BCL2"
        },
        "Type 2 Diabetes Mellitus": {
            "INSR", "IRS1", "PIK3CA", "AKT1", "AKT2", "PPARG", "PPARA", "KCNJ11",
            "ABCC8", "SLC2A4", "DPP4", "GLP1R", "PRKAA1", "MTOR", "GSK3B", "TNF", "IL6"
        },
        "Alzheimer's Disease": {
            "APP", "PSEN1", "PSEN2", "APOE", "MAPT", "BACE1", "ACHE", "BCHE",
            "GSK3B", "CDK5", "NOS2", "TNF", "IL1B", "CASP3", "BDNF"
        },
        "Atherosclerosis & CVD": {
            "LDLR", "APOB", "HMGCR", "PCSK9", "NOS3", "ACE", "AGTR1", "PTGS1",
            "PTGS2", "VCAM1", "ICAM1", "SELE", "TNF", "IL6", "IL1B", "MMP9"
        },
        "Non-Small Cell Lung Carcinoma": {
            "EGFR", "ALK", "KRAS", "BRAF", "MET", "ROS1", "RET", "ERBB2",
            "PIK3CA", "TP53", "CDKN2A", "MYC", "BCL2", "VEGFA"
        },
        "Breast Carcinoma": {
            "ESR1", "PGR", "ERBB2", "BRCA1", "BRCA2", "PIK3CA", "AKT1", "TP53",
            "CCND1", "CDK4", "CDK6", "EGFR", "MTOR", "VEGFA", "PTGS2"
        }
    }

    @classmethod
    def extract_sets_from_records(
        cls,
        target_records: List[Dict[str, Any]],
        group_by: str = "Ligand",
        include_disease: bool = True,
        selected_disease: Optional[str] = None
    ) -> Dict[str, Set[str]]:
        """
        Groups target genes by compound / ligand and optionally adds the associated disease target profile.
        """
        sets_dict: Dict[str, Set[str]] = defaultdict(set)

        for rec in target_records:
            key = str(rec.get(group_by) or rec.get("Ligand", "Compound")).strip()
            gene = str(rec.get("Gene_Symbol") or rec.get("Target", "")).strip().upper()
            if key and gene and gene != "NAN":
                sets_dict[key].add(gene)

        # Include Disease Profile
        if include_disease:
            disease_genes = set()
            disease_name = selected_disease

            if not disease_name:
                # Infer most prevalent disease in records
                dis_counts = Counter(
                    str(r.get("Associated_Disease", "")).strip()
                    for r in target_records if r.get("Associated_Disease")
                )
                if dis_counts:
                    disease_name = dis_counts.most_common(1)[0][0]

            if disease_name:
                # 1. Check curated benchmark profiles
                for b_name, b_genes in cls.BENCHMARK_DISEASE_PROFILES.items():
                    if b_name.lower() in disease_name.lower() or disease_name.lower() in b_name.lower():
                        disease_genes.update(b_genes)
                        break

                # 2. Extract targets in records that link to this disease
                for r in target_records:
                    d_r = str(r.get("Associated_Disease", "")).strip().lower()
                    if disease_name.lower() in d_r or d_r in disease_name.lower():
                        g = str(r.get("Gene_Symbol", "")).strip().upper()
                        if g:
                            disease_genes.add(g)

                # 3. DisGeNET association fallback
                for g_sym, gda_list in DisGeNETClient.CURATED_GDA.items():
                    for gda in gda_list:
                        if disease_name.lower() in gda["Disease_Name"].lower():
                            disease_genes.add(g_sym)

                if disease_genes:
                    sets_dict[f"Disease: {disease_name}"] = disease_genes

        return dict(sets_dict)

    @classmethod
    def compute_intersections(cls, sets_dict: Dict[str, Set[str]]) -> Dict[str, Any]:
        """Calculates pairwise and multi-set intersection sizes and shared gene lists."""
        set_names = list(sets_dict.keys())
        all_genes = set().union(*sets_dict.values()) if sets_dict else set()
        common_intersection = set.intersection(*sets_dict.values()) if sets_dict else set()

        pairwise = {}
        for i in range(len(set_names)):
            for j in range(i + 1, len(set_names)):
                s1, s2 = set_names[i], set_names[j]
                inter = sets_dict[s1].intersection(sets_dict[s2])
                pairwise[f"{s1} ∩ {s2}"] = {
                    "count": len(inter),
                    "genes": sorted(list(inter))
                }

        return {
            "total_unique_genes": len(all_genes),
            "common_all_count": len(common_intersection),
            "common_all_genes": sorted(list(common_intersection)),
            "set_sizes": {k: len(v) for k, v in sets_dict.items()},
            "pairwise_intersections": pairwise
        }

    # -------------------------------------------------------------------------
    # 1.1 Venn Diagrams (Matplotlib & Plotly)
    # -------------------------------------------------------------------------
    @classmethod
    def plot_venn_matplotlib(
        cls,
        sets_dict: Dict[str, Set[str]],
        title: str = "Target Intersection Venn Diagram",
        figsize: Tuple[int, int] = (8, 6),
        dpi: int = DEFAULT_PUBLICATION_DPI
    ) -> plt.Figure:
        """
        Renders a publication-grade Venn Diagram (2-set or 3-set) with elegant
        semi-transparent fills, bold outline circles, and subset gene counts.
        """
        if not VENN_AVAILABLE:
            fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
            ax.text(0.5, 0.5, "matplotlib-venn is not installed", ha="center", va="center")
            return fig

        fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
        fig.patch.set_facecolor("#ffffff")
        ax.set_facecolor("#ffffff")

        set_names = list(sets_dict.keys())
        palette = ["#3498db", "#e74c3c", "#2ecc71", "#f39c12", "#9b59b6"]

        if len(set_names) < 2:
            ax.text(
                0.5, 0.5,
                f"At least 2 compound sets required for Venn diagram (N={len(set_names)} available).\nUse UpSet Plot or Single-Molecule Profiler for individual analysis.",
                ha="center", va="center", fontsize=11, color="#7f8c8d", multialignment="center"
            )
            ax.axis("off")
            ax.set_title(title, fontsize=13, fontweight="bold", pad=15, color="#2c3e50")
            plt.tight_layout()
            return fig

        elif len(set_names) == 2:
            s1, s2 = sets_dict[set_names[0]], sets_dict[set_names[1]]
            v = mv.venn2(
                [s1, s2],
                set_labels=(set_names[0], set_names[1]),
                set_colors=(palette[0], palette[1]),
                alpha=0.55,
                ax=ax
            )
            # Outline
            mv.venn2_circles([s1, s2], linestyle="solid", linewidth=1.8, color="#2c3e50", ax=ax)

            # Style labels
            if v:
                for text in v.set_labels:
                    if text:
                        text.set_fontsize(11)
                        text.set_fontweight("bold")
                for text in v.subset_labels:
                    if text:
                        text.set_fontsize(12)
                        text.set_fontweight("bold")
                        text.set_color("#2c3e50")

        elif len(set_names) == 3:
            s1, s2, s3 = sets_dict[set_names[0]], sets_dict[set_names[1]], sets_dict[set_names[2]]
            v = mv.venn3(
                [s1, s2, s3],
                set_labels=(set_names[0], set_names[1], set_names[2]),
                set_colors=(palette[0], palette[1], palette[2]),
                alpha=0.55,
                ax=ax
            )
            mv.venn3_circles([s1, s2, s3], linestyle="solid", linewidth=1.8, color="#2c3e50", ax=ax)

            if v:
                for text in v.set_labels:
                    if text:
                        text.set_fontsize(10)
                        text.set_fontweight("bold")
                for text in v.subset_labels:
                    if text:
                        text.set_fontsize(11)
                        text.set_fontweight("bold")
                        text.set_color("#2c3e50")

        else:
            # When >3 sets, select top 3 largest or most relevant sets and inform user
            top_3 = sorted(set_names, key=lambda k: len(sets_dict[k]), reverse=True)[:3]
            if len(top_3) >= 3:
                s1, s2, s3 = sets_dict[top_3[0]], sets_dict[top_3[1]], sets_dict[top_3[2]]
                v = mv.venn3(
                    [s1, s2, s3],
                    set_labels=(top_3[0], top_3[1], top_3[2]),
                    set_colors=(palette[0], palette[1], palette[2]),
                    alpha=0.55,
                    ax=ax
                )
                mv.venn3_circles([s1, s2, s3], linestyle="solid", linewidth=1.8, color="#2c3e50", ax=ax)
            ax.set_title(
                f"{title}\n(Showing Top 3 of {len(set_names)} sets; use UpSet Plot for all sets)",
                fontsize=12, fontweight="bold", pad=12, color="#2c3e50"
            )
            plt.tight_layout()
            return fig

        ax.set_title(title, fontsize=13, fontweight="bold", pad=15, color="#2c3e50")
        plt.tight_layout()
        return fig

    @classmethod
    def plot_venn_plotly(
        cls,
        sets_dict: Dict[str, Set[str]],
        title: str = "Interactive Target Overlaps (Venn View)"
    ) -> go.Figure:
        """
        Interactive Plotly visualization showing subset counts and overlapping gene hover details.
        """
        set_names = list(sets_dict.keys())
        fig = go.Figure()

        if len(set_names) < 2:
            fig.update_layout(title="At least 2 sets required for intersection analysis.")
            return fig

        # Compute pairwise and intersection statistics
        stats_data = cls.compute_intersections(sets_dict)

        labels = []
        counts = []
        hover_texts = []
        colors = []

        # Individual set unique targets
        palette = ["#3498db", "#e74c3c", "#2ecc71", "#f39c12", "#9b59b6", "#1abc9c", "#e67e22"]
        for i, name in enumerate(set_names):
            s = sets_dict[name]
            other_union = set().union(*[sets_dict[o] for o in set_names if o != name])
            unique_genes = s - other_union
            labels.append(f"Unique to {name}")
            counts.append(len(unique_genes))
            gene_preview = ", ".join(sorted(list(unique_genes))[:15])
            if len(unique_genes) > 15:
                gene_preview += f" ... (+{len(unique_genes)-15} more)"
            hover_texts.append(f"<b>Unique to {name}</b><br>Count: {len(unique_genes)}<br>Genes: {gene_preview or 'None'}")
            colors.append(palette[i % len(palette)])

        # Pairwise overlaps
        for pair_name, pair_val in stats_data["pairwise_intersections"].items():
            if pair_val["count"] > 0:
                labels.append(pair_name)
                counts.append(pair_val["count"])
                gene_preview = ", ".join(pair_val["genes"][:15])
                if len(pair_val["genes"]) > 15:
                    gene_preview += f" ... (+{len(pair_val['genes'])-15} more)"
                hover_texts.append(f"<b>Overlap: {pair_name}</b><br>Count: {pair_val['count']}<br>Genes: {gene_preview}")
                colors.append("#8e44ad")

        # Global common intersection
        if len(set_names) > 2 and stats_data["common_all_count"] > 0:
            labels.append("Common to ALL Sets")
            counts.append(stats_data["common_all_count"])
            gene_preview = ", ".join(stats_data["common_all_genes"][:15])
            if len(stats_data["common_all_genes"]) > 15:
                gene_preview += f" ... (+{len(stats_data['common_all_genes'])-15} more)"
            hover_texts.append(f"<b>Core Overlapping Targets (ALL)</b><br>Count: {stats_data['common_all_count']}<br>Genes: {gene_preview}")
            colors.append("#d35400")

        fig.add_trace(go.Bar(
            x=labels,
            y=counts,
            text=counts,
            textposition="outside",
            marker=dict(color=colors, line=dict(color="#2c3e50", width=1.5)),
            hoverinfo="text",
            hovertext=hover_texts
        ))

        fig.update_layout(
            title=dict(text=title, font=dict(size=16, color="#ecf0f1")),
            xaxis=dict(title="Target Subsets & Intersections", tickangle=-30),
            yaxis=dict(title="Target Gene Count"),
            paper_bgcolor="#1a1c23",
            plot_bgcolor="#1a1c23",
            font_color="#ecf0f1",
            margin=dict(l=50, r=30, t=60, b=100)
        )
        return fig

    # -------------------------------------------------------------------------
    # 1.2 UpSet Plots (Matplotlib & Plotly)
    # -------------------------------------------------------------------------
    @classmethod
    def plot_upset_matplotlib(
        cls,
        sets_dict: Dict[str, Set[str]],
        title: str = "Target Intersection UpSet Plot",
        figsize: Tuple[int, int] = (10, 6),
        min_subset_size: int = 1,
        max_subsets: int = 25,
        dpi: int = DEFAULT_PUBLICATION_DPI
    ) -> plt.Figure:
        """
        Generates a publication-grade UpSet plot comparing intersections across
        multiple (>4 or 5) datasets, scaling cleanly without circular clutter.
        """
        if not UPSET_AVAILABLE:
            fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
            ax.text(0.5, 0.5, "upsetplot library is not installed", ha="center", va="center")
            return fig

        # Collect all unique genes
        all_genes = sorted(list(set().union(*sets_dict.values()))) if sets_dict else []
        if not all_genes:
            fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
            ax.text(0.5, 0.5, "No target genes available to plot", ha="center", va="center")
            return fig

        set_names = list(sets_dict.keys())

        # Construct Boolean membership table
        membership = []
        for g in all_genes:
            row = [g in sets_dict[s] for s in set_names]
            membership.append(row)

        df = pd.DataFrame(membership, columns=set_names)
        series = df.groupby(set_names).size()

        # Filter out 0-element all-False combinations
        false_tuple = tuple(False for _ in set_names)
        if false_tuple in series.index:
            series = series.drop(index=false_tuple)

        if min_subset_size > 1:
            series = series[series >= min_subset_size]

        fig = plt.figure(figsize=figsize, dpi=dpi)
        fig.patch.set_facecolor("#ffffff")

        upset = upsetplot.UpSet(
            series,
            subset_size="count",
            show_counts="{:d}",
            sort_by="cardinality",
            sort_categories_by="cardinality",
            facecolor="#2980b9",
            element_size=32
        )
        upset.plot(fig=fig)
        fig.suptitle(title, fontsize=13, fontweight="bold", y=0.98, color="#2c3e50")
        return fig

    @classmethod
    def plot_upset_plotly(
        cls,
        sets_dict: Dict[str, Set[str]],
        title: str = "Interactive Target Intersection UpSet Plot",
        max_subsets: int = 20
    ) -> go.Figure:
        """
        Interactive Plotly UpSet diagram showing intersection sizes and dot matrix.
        """
        all_genes = sorted(list(set().union(*sets_dict.values()))) if sets_dict else []
        set_names = list(sets_dict.keys())

        if not all_genes or not set_names:
            fig = go.Figure()
            fig.update_layout(title="No data available for UpSet plot")
            return fig

        # Calculate subsets
        subsets_dict: Dict[Tuple[bool, ...], List[str]] = defaultdict(list)
        for g in all_genes:
            sig = tuple(g in sets_dict[s] for s in set_names)
            if any(sig):
                subsets_dict[sig].append(g)

        # Sort subsets by size descending
        sorted_subsets = sorted(subsets_dict.items(), key=lambda x: len(x[1]), reverse=True)[:max_subsets]

        sub_labels = []
        sub_sizes = []
        sub_hovers = []
        matrix_dots_x = []
        matrix_dots_y = []
        matrix_dots_color = []

        for col_idx, (sig, genes) in enumerate(sorted_subsets):
            active_sets = [set_names[i] for i, val in enumerate(sig) if val]
            lbl = " & ".join(active_sets)
            sub_labels.append(lbl)
            sub_sizes.append(len(genes))

            preview = ", ".join(genes[:10])
            if len(genes) > 10:
                preview += f" ... (+{len(genes)-10} more)"
            sub_hovers.append(f"<b>Sets:</b> {lbl}<br><b>Targets:</b> {len(genes)}<br><b>Genes:</b> {preview}")

            for row_idx, val in enumerate(sig):
                matrix_dots_x.append(col_idx)
                matrix_dots_y.append(row_idx)
                matrix_dots_color.append("#e74c3c" if val else "#34495e")

        # 2-row subplot: Top = Intersection Size, Bottom = Matrix
        fig = make_subplots(
            rows=2, cols=1,
            shared_xaxes=True,
            vertical_spacing=0.08,
            row_heights=[0.68, 0.32],
            subplot_titles=["Intersection Size (Common Targets)", "Set Membership Matrix"]
        )

        # 1. Bar chart of intersection sizes
        fig.add_trace(
            go.Bar(
                x=list(range(len(sorted_subsets))),
                y=sub_sizes,
                text=sub_sizes,
                textposition="outside",
                hoverinfo="text",
                hovertext=sub_hovers,
                marker=dict(color="#3498db", line=dict(color="#2980b9", width=1.5))
            ),
            row=1, col=1
        )

        # 2. Presence/Absence Matrix
        fig.add_trace(
            go.Scatter(
                x=matrix_dots_x,
                y=matrix_dots_y,
                mode="markers",
                marker=dict(
                    size=14,
                    color=matrix_dots_color,
                    symbol="circle"
                ),
                hoverinfo="skip"
            ),
            row=2, col=1
        )

        fig.update_yaxes(
            title_text="Target Count",
            row=1, col=1
        )
        fig.update_yaxes(
            tickmode="array",
            tickvals=list(range(len(set_names))),
            ticktext=set_names,
            row=2, col=1,
            showgrid=True,
            gridcolor="#2c3e50"
        )
        fig.update_xaxes(
            showticklabels=False,
            row=1, col=1
        )
        fig.update_xaxes(
            tickmode="array",
            tickvals=list(range(len(sorted_subsets))),
            ticktext=[f"#{i+1}" for i in range(len(sorted_subsets))],
            title_text="Intersection Combinations",
            row=2, col=1
        )

        fig.update_layout(
            title=dict(text=title, font=dict(size=16, color="#ecf0f1")),
            showlegend=False,
            paper_bgcolor="#1a1c23",
            plot_bgcolor="#1a1c23",
            font_color="#ecf0f1",
            margin=dict(l=140, r=40, t=70, b=60)
        )
        return fig


# =============================================================================
# 2. INTERACTION & TOPOLOGY NETWORK ENGINE (D-C-T-D & PPI)
# =============================================================================

class InteractionTopologyEngine:
    """Constructs and renders Drug-Compound-Target-Disease and PPI networks."""

    # -------------------------------------------------------------------------
    # 2.1 Drug-Compound-Target-Disease (D-C-T-D) Network
    # -------------------------------------------------------------------------
    @classmethod
    def build_dctd_network(
        cls,
        target_records: List[Dict[str, Any]],
        herb_col: str = "Herb",
        compound_col: str = "Ligand",
        target_col: str = "Gene_Symbol",
        disease_col: str = "Associated_Disease",
        default_herb: str = "Herbal / Drug Source"
    ) -> nx.DiGraph:
        """
        Builds a 4-tier multipartite network:
        Herb/Drug -> Active Compound -> Target Protein -> Disease Indication
        """
        G = nx.DiGraph()

        for r in target_records:
            herb = str(r.get(herb_col) or r.get("Drug") or default_herb).strip()
            comp = str(r.get(compound_col) or r.get("Compound") or "Active Molecule").strip()
            tgt = str(r.get(target_col) or r.get("Target") or "").strip().upper()
            dis = str(r.get(disease_col) or r.get("Disease") or "Indication").strip()

            if not tgt:
                continue

            # Layer 0: Herb / Drug
            if not G.has_node(herb):
                G.add_node(herb, type="Herb", label=herb, layer=0, color="#27ae60", shape="hexagon")

            # Layer 1: Compound
            if not G.has_node(comp):
                G.add_node(comp, type="Compound", label=comp, layer=1, color="#f39c12", shape="diamond", mw=r.get("mw", "N/A"), logp=r.get("logp", "N/A"))

            # Layer 2: Target
            if not G.has_node(tgt):
                eff = r.get("Directionality", "")
                eff_col = "#2ecc71" if "+" in eff else ("#e74c3c" if "-" in eff else "#3498db")
                G.add_node(tgt, type="Target", label=tgt, layer=2, color=eff_col, shape="circle",
                           protein_name=r.get("Protein_Name", tgt), efficacy=eff, uniprot=r.get("UniProt_ID", "N/A"))

            # Layer 3: Disease
            if not G.has_node(dis):
                G.add_node(dis, type="Disease", label=dis, layer=3, color="#e74c3c", shape="octagon")

            # Edges
            prob = float(r.get("Probability_Score", 0.75))
            G.add_edge(herb, comp, edge_type="Herb-Compound", weight=1.0, color="#2ecc71")
            G.add_edge(comp, tgt, edge_type="Compound-Target", weight=prob, color="#f39c12", directionality=r.get("Directionality_Sign", ""))
            G.add_edge(tgt, dis, edge_type="Target-Disease", weight=float(r.get("GDA_Score", 0.8)), color="#e74c3c")

        return G

    @classmethod
    def layout_dctd_multipartite(cls, G: nx.Graph) -> Dict[str, Tuple[float, float]]:
        """Computes clean 4-tier horizontal stratified coordinates."""
        layers: Dict[int, List[str]] = defaultdict(list)
        for n, d in G.nodes(data=True):
            lay = int(d.get("layer", 1))
            layers[lay].append(n)

        pos = {}
        x_coords = {0: 0.0, 1: 1.0, 2: 2.0, 3: 3.0}

        for lay, nodes in layers.items():
            x = x_coords.get(lay, float(lay))
            n_count = len(nodes)
            if n_count == 1:
                pos[nodes[0]] = (x, 0.0)
            else:
                y_span = max(3.0, n_count * 0.45)
                y_vals = np.linspace(y_span / 2.0, -y_span / 2.0, n_count)
                for node, y in zip(nodes, y_vals):
                    pos[node] = (x, float(y))

        return pos

    @classmethod
    def layout_dctd_circular(cls, G: nx.Graph) -> Dict[str, Tuple[float, float]]:
        """Concentric circular rings for D-C-T-D layers."""
        radii = {0: 1.0, 1: 0.72, 2: 0.45, 3: 0.20}
        layers: Dict[int, List[str]] = defaultdict(list)
        for n, d in G.nodes(data=True):
            layers[int(d.get("layer", 1))].append(n)

        pos = {}
        for lay, nodes in layers.items():
            r = radii.get(lay, 0.5)
            cnt = len(nodes)
            for i, node in enumerate(nodes):
                angle = (2.0 * math.pi * i) / float(max(1, cnt))
                pos[node] = (r * math.cos(angle), r * math.sin(angle))
        return pos

    @classmethod
    def plot_dctd_matplotlib(
        cls,
        G: nx.DiGraph,
        layout: str = "multipartite",
        title: str = "Drug–Compound–Target–Disease (D-C-T-D) Network",
        figsize: Tuple[int, int] = (12, 8),
        dpi: int = DEFAULT_PUBLICATION_DPI
    ) -> plt.Figure:
        """Publication-grade Matplotlib rendering of the D-C-T-D network."""
        fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
        fig.patch.set_facecolor("#ffffff")
        ax.set_facecolor("#ffffff")

        if layout == "circular":
            pos = cls.layout_dctd_circular(G)
        elif layout == "force":
            pos = nx.spring_layout(G, k=0.8, iterations=80, seed=42)
        else:
            pos = cls.layout_dctd_multipartite(G)

        # Draw edges with smooth alpha
        for u, v, d in G.edges(data=True):
            x0, y0 = pos[u]
            x1, y1 = pos[v]
            e_col = d.get("color", "#7f8c8d")
            ax.plot([x0, x1], [y0, y1], color=e_col, alpha=0.45, linewidth=1.2, zorder=1)

        # Draw nodes by type
        type_markers = {"Herb": "h", "Compound": "D", "Target": "o", "Disease": "s"}
        type_colors = {"Herb": "#27ae60", "Compound": "#f39c12", "Target": "#2980b9", "Disease": "#c0392b"}

        for n, d in G.nodes(data=True):
            x, y = pos[n]
            n_type = d.get("type", "Target")
            marker = type_markers.get(n_type, "o")
            color = d.get("color", type_colors.get(n_type, "#34495e"))
            size = 280 if n_type == "Target" else 380

            ax.scatter(x, y, s=size, c=color, marker=marker, edgecolors="#2c3e50", linewidths=1.2, zorder=2)
            ax.text(x, y + 0.08, str(n), fontsize=8.5, fontweight="bold", ha="center", va="bottom", color="#2c3e50", zorder=3)

        # Legend
        patches_list = [
            mpatches.Patch(color=type_colors["Herb"], label="Herb / Drug"),
            mpatches.Patch(color=type_colors["Compound"], label="Active Compound"),
            mpatches.Patch(color=type_colors["Target"], label="Protein Target"),
            mpatches.Patch(color=type_colors["Disease"], label="Disease Indication")
        ]
        ax.legend(handles=patches_list, loc="lower left", frameon=True, fontsize=9)

        ax.set_title(title, fontsize=14, fontweight="bold", pad=15, color="#2c3e50")
        ax.axis("off")
        plt.tight_layout()
        return fig

    @classmethod
    def plot_dctd_plotly(
        cls,
        G: nx.DiGraph,
        layout: str = "multipartite",
        title: str = "Interactive Drug–Compound–Target–Disease (D-C-T-D) Network"
    ) -> go.Figure:
        """Interactive Plotly 4-tier network with hover cards and layout controls."""
        if layout == "circular":
            pos = cls.layout_dctd_circular(G)
        elif layout == "force":
            pos = nx.spring_layout(G, k=0.8, iterations=80, seed=42)
        else:
            pos = cls.layout_dctd_multipartite(G)

        # Edges
        edge_x, edge_y, edge_hover = [], [], []
        for u, v, d in G.edges(data=True):
            if u in pos and v in pos:
                x0, y0 = pos[u]
                x1, y1 = pos[v]
                edge_x.extend([x0, x1, None])
                edge_y.extend([y0, y1, None])

        edge_trace = go.Scatter(
            x=edge_x, y=edge_y,
            line=dict(width=1.2, color="#57606f"),
            hoverinfo="none",
            mode="lines"
        )

        # Nodes by layer
        layer_names = {0: "Herb / Drug", 1: "Active Compound", 2: "Protein Target", 3: "Disease Indication"}
        symbols = {0: "hexagon", 1: "diamond", 2: "circle", 3: "square"}
        colors = {0: "#2ecc71", 1: "#f39c12", 2: "#3498db", 3: "#e74c3c"}

        node_traces = []
        for lay in [0, 1, 2, 3]:
            nx_vals = [pos[n][0] for n, d in G.nodes(data=True) if d.get("layer") == lay and n in pos]
            ny_vals = [pos[n][1] for n, d in G.nodes(data=True) if d.get("layer") == lay and n in pos]
            labels = [str(n) for n, d in G.nodes(data=True) if d.get("layer") == lay and n in pos]
            hovers = []
            for n, d in G.nodes(data=True):
                if d.get("layer") == lay and n in pos:
                    deg = G.degree(n)
                    if lay == 0:
                        hovers.append(f"<b>Herb: {n}</b><br>Compounds Linked: {deg}")
                    elif lay == 1:
                        hovers.append(f"<b>Compound: {n}</b><br>Degree: {deg}<br>MW: {d.get('mw','N/A')}")
                    elif lay == 2:
                        hovers.append(f"<b>Target: {n}</b><br>Degree: {deg}<br>Protein: {d.get('protein_name', n)}<br>Efficacy: {d.get('efficacy', 'N/A')}")
                    else:
                        hovers.append(f"<b>Disease: {n}</b><br>Associated Targets: {deg}")

            if nx_vals:
                node_traces.append(go.Scatter(
                    x=nx_vals, y=ny_vals,
                    mode="markers+text",
                    name=layer_names[lay],
                    marker=dict(symbol=symbols[lay], color=colors[lay], size=24 if lay == 2 else 28, line=dict(width=1.5, color="#ffffff")),
                    text=labels,
                    textposition="top center",
                    hovertext=hovers,
                    hoverinfo="text"
                ))

        fig = go.Figure(
            data=[edge_trace] + node_traces,
            layout=go.Layout(
                title=dict(text=title, font=dict(size=17, color="#ecf0f1")),
                showlegend=True,
                paper_bgcolor="#1a1c23",
                plot_bgcolor="#1a1c23",
                font_color="#ecf0f1",
                hovermode="closest",
                xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                margin=dict(l=40, r=40, t=60, b=40)
            )
        )
        return fig

    # -------------------------------------------------------------------------
    # 2.2 Protein-Protein Interaction (PPI) Networks & Hub Screening
    # -------------------------------------------------------------------------
    @classmethod
    def build_ppi_network(
        cls,
        target_genes: List[str],
        string_score: int = 400,
        species: int = 9606,
        max_nodes: int = 100
    ) -> nx.Graph:
        """Queries STRING DB or constructs interactome network for therapeutic targets."""
        G = nx.Graph()
        clean_genes = sorted(list(set(g.strip().upper() for g in target_genes if g and str(g).strip())))[:max_nodes]

        for g in clean_genes:
            G.add_node(g, type="Target")

        if len(clean_genes) >= 2:
            try:
                interactions = StringDBPredictor.get_ppi_network(
                    target_genes=clean_genes,
                    species=species,
                    required_score=string_score
                )
                for ppi in interactions:
                    u, v, sc = ppi["Source"], ppi["Target"], ppi["Score"]
                    G.add_edge(u, v, weight=sc, string_score=sc)
            except Exception:
                pass

        # Compute topological centralities
        degrees = dict(G.degree())
        betweenness = nx.betweenness_centrality(G) if G.number_of_nodes() > 1 else {n: 0.0 for n in G.nodes()}

        for n in G.nodes():
            G.nodes[n]["degree"] = degrees.get(n, 0)
            G.nodes[n]["betweenness"] = betweenness.get(n, 0.0)

        return G

    @classmethod
    def plot_ppi_matplotlib(
        cls,
        G: nx.Graph,
        layout: str = "force",
        centrality_metric: str = "Degree",
        title: str = "Protein-Protein Interaction (PPI) Network & Hub Targets",
        figsize: Tuple[int, int] = (10, 8),
        dpi: int = DEFAULT_PUBLICATION_DPI
    ) -> plt.Figure:
        """
        Publication-grade Matplotlib figure where node size scales with degree,
        and node color follows a heatmap gradient (blue -> gold -> intense red) for hubs.
        """
        fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
        fig.patch.set_facecolor("#ffffff")
        ax.set_facecolor("#ffffff")

        if layout == "circular":
            pos = nx.circular_layout(G)
        else:
            pos = nx.spring_layout(G, k=1.0 / math.sqrt(max(1, G.number_of_nodes())), iterations=100, seed=42)

        degrees = dict(G.degree())
        deg_vals = list(degrees.values()) if degrees else [1]
        min_deg, max_deg = min(deg_vals), max(deg_vals)

        # Draw edges with thickness proportional to STRING confidence
        for u, v, d in G.edges(data=True):
            if u in pos and v in pos:
                sc = float(d.get("string_score", d.get("weight", 0.5)))
                w = 0.8 + 2.5 * (sc - 0.4) / 0.6 if sc >= 0.4 else 0.8
                ax.plot([pos[u][0], pos[v][0]], [pos[u][1], pos[v][1]], color="#bdc3c7", linewidth=w, alpha=0.6, zorder=1)

        # Color mapping: Cool Blue to Red
        cmap = matplotlib.colormaps["YlOrRd"] if hasattr(matplotlib, "colormaps") else plt.cm.get_cmap("YlOrRd")
        norm = Normalize(vmin=min_deg, vmax=max(max_deg, min_deg + 1))

        # Draw nodes
        for n in G.nodes():
            if n not in pos:
                continue
            deg = degrees.get(n, 1)
            size = 180 + 380 * ((deg - min_deg) / max(1, max_deg - min_deg))
            color = cmap(norm(deg))
            ax.scatter(pos[n][0], pos[n][1], s=size, color=color, edgecolors="#2c3e50", linewidths=1.5, zorder=2)
            ax.text(pos[n][0], pos[n][1] + 0.05, str(n), fontsize=8.5, fontweight="bold", ha="center", va="bottom", zorder=3)

        sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
        cbar = plt.colorbar(sm, ax=ax, fraction=0.03, pad=0.04)
        cbar.set_label("Topological Degree (Hub Protein Significance)", fontsize=9, fontweight="bold")

        ax.set_title(title, fontsize=13, fontweight="bold", pad=15, color="#2c3e50")
        ax.axis("off")
        plt.tight_layout()
        return fig

    @classmethod
    def plot_ppi_plotly(
        cls,
        G: nx.Graph,
        layout: str = "force",
        centrality_metric: str = "Degree",
        title: str = "Interactive Protein-Protein Interaction (PPI) Network"
    ) -> go.Figure:
        """Interactive Plotly PPI graph with continuous hub heatmap and confidence edges."""
        if layout == "circular":
            pos = nx.circular_layout(G)
        else:
            pos = nx.spring_layout(G, k=1.0 / math.sqrt(max(1, G.number_of_nodes())), iterations=100, seed=42)

        degrees = dict(G.degree())
        deg_vals = list(degrees.values()) if degrees else [1]
        min_deg, max_deg = min(deg_vals), max(deg_vals)

        # Edges
        edge_x, edge_y = [], []
        for u, v, d in G.edges(data=True):
            if u in pos and v in pos:
                edge_x.extend([pos[u][0], pos[v][0], None])
                edge_y.extend([pos[u][1], pos[v][1], None])

        edge_trace = go.Scatter(
            x=edge_x, y=edge_y,
            line=dict(width=1.4, color="#7f8c8d"),
            hoverinfo="none",
            mode="lines"
        )

        node_x, node_y, node_text, node_hover, node_color, node_size = [], [], [], [], [], []
        for n, d in G.nodes(data=True):
            if n in pos:
                deg = degrees.get(n, 1)
                bc = d.get("betweenness", 0.0)
                node_x.append(pos[n][0])
                node_y.append(pos[n][1])
                node_text.append(str(n))
                node_color.append(deg)
                node_size.append(18 + 26 * ((deg - min_deg) / max(1, max_deg - min_deg)))
                node_hover.append(f"<b>Target: {n}</b><br>Degree: {deg}<br>Betweenness: {bc:.4f}")

        node_trace = go.Scatter(
            x=node_x, y=node_y,
            mode="markers+text",
            text=node_text,
            textposition="top center",
            hovertext=node_hover,
            hoverinfo="text",
            marker=dict(
                showscale=True,
                colorscale="YlOrRd",
                color=node_color,
                size=node_size,
                colorbar=dict(
                    thickness=15,
                    title="Degree Centrality",
                    xanchor="left",
                    titleside="right"
                ),
                line=dict(width=1.5, color="#ffffff")
            )
        )

        fig = go.Figure(
            data=[edge_trace, node_trace],
            layout=go.Layout(
                title=dict(text=title, font=dict(size=17, color="#ecf0f1")),
                showlegend=False,
                paper_bgcolor="#1a1c23",
                plot_bgcolor="#1a1c23",
                font_color="#ecf0f1",
                hovermode="closest",
                xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                margin=dict(l=40, r=40, t=60, b=40)
            )
        )
        return fig


# =============================================================================
# 3. PATHWAY ENRICHMENT ENGINE (BUBBLE PLOTS, BAR CHARTS & CHORD DIAGRAMS)
# =============================================================================

class PathwayEnrichmentEngine:
    """Computes pathway enrichment statistics and renders Bubble, Bar, and Chord plots."""

    # Curated standard KEGG and Gene Ontology Pathway Database
    PATHWAY_DATABASE = {
        # Signal Transduction & Cancer
        "hsa04010": {"name": "MAPK signaling pathway", "category": "Signal Transduction", "genes": {
            "MAPK1", "MAPK3", "MAPK8", "MAPK9", "MAPK14", "MAP2K1", "MAP2K2", "BRAF", "RAF1", "ARAF",
            "KRAS", "HRAS", "NRAS", "EGFR", "ERBB2", "ERBB4", "KDR", "MET", "FGFR1", "FGFR2", "PDGFRA", "PDGFRB",
            "FOS", "JUN", "MYC", "TP53", "AKT1", "NFKB1", "RELA"
        }},
        "hsa04151": {"name": "PI3K-Akt signaling pathway", "category": "Signal Transduction", "genes": {
            "PIK3CA", "PIK3CB", "PIK3CD", "PIK3CG", "PIK3R1", "PIK3R2", "AKT1", "AKT2", "AKT3", "MTOR",
            "PTEN", "PDPK1", "RPS6KB1", "GSK3B", "FOXO1", "FOXO3", "MDM2", "TP53", "BCL2", "BCL2L1",
            "EGFR", "ERBB2", "KDR", "INSR", "IGF1R", "VEGFA"
        }},
        "hsa04630": {"name": "JAK-STAT signaling pathway", "category": "Signal Transduction", "genes": {
            "JAK1", "JAK2", "JAK3", "TYK2", "STAT1", "STAT2", "STAT3", "STAT5A", "STAT5B", "STAT6",
            "IL6", "IL6R", "IL1B", "IFNG", "EPO", "EPOR", "SOCS1", "SOCS3", "BCL2L1", "PTPN11"
        }},
        "hsa04064": {"name": "NF-kappa B signaling pathway", "category": "Signal Transduction", "genes": {
            "NFKB1", "NFKB2", "RELA", "RELB", "REL", "IKBKB", "CHUK", "IKBKG", "NFKBIA", "TNF", "TNFRSF1A",
            "IL1B", "IL1R1", "TLR4", "MYD88", "TRAF2", "TRAF6", "RIPK1", "MAP3K7"
        }},
        "hsa04110": {"name": "Cell cycle", "category": "Cell Growth & Death", "genes": {
            "CDK1", "CDK2", "CDK4", "CDK6", "CCND1", "CCNE1", "CCNA2", "CCNB1", "CDKN1A", "CDKN2A",
            "RB1", "E2F1", "E2F2", "TP53", "MDM2", "ATM", "ATR", "CHEK1", "CHEK2", "PLK1", "BUB1"
        }},
        "hsa04210": {"name": "Apoptosis", "category": "Cell Growth & Death", "genes": {
            "CASP3", "CASP7", "CASP8", "CASP9", "CASP10", "BCL2", "BCL2L1", "BAX", "BAK1", "BID",
            "MCL1", "BIRC5", "CYCS", "APAF1", "FAS", "FASLG", "TNF", "TNFRSF1A", "TP53", "PARP1"
        }},
        "hsa04668": {"name": "TNF signaling pathway", "category": "Immune & Inflammation", "genes": {
            "TNF", "TNFRSF1A", "TNFRSF1B", "TRADD", "TRAF2", "RIPK1", "CASP8", "CASP3", "MAPK8", "MAPK9",
            "MAPK14", "IKBKB", "CHUK", "NFKB1", "RELA", "PTGS2", "IL6", "CXCL8", "SELE", "VCAM1", "MMP9"
        }},
        "hsa00590": {"name": "Arachidonic acid metabolism", "category": "Metabolism", "genes": {
            "PTGS1", "PTGS2", "ALOX5", "ALOX12", "ALOX15", "PLA2G4A", "PLA2G2A", "TBXAS1", "PTGIS",
            "PTGES", "PTGES2", "LTA4H", "LTC4S", "CYP2J2", "CYP4A11"
        }},
        "hsa05200": {"name": "Pathways in cancer", "category": "Human Diseases", "genes": {
            "EGFR", "ERBB2", "MET", "FGFR1", "PDGFRA", "KDR", "BRAF", "KRAS", "NRAS", "PIK3CA", "AKT1",
            "MTOR", "PTEN", "TP53", "MDM2", "RB1", "CCND1", "CDK4", "BCL2", "VEGFA", "HIF1A", "STAT3", "PTGS2"
        }},
        "hsa05323": {"name": "Rheumatoid arthritis", "category": "Human Diseases", "genes": {
            "TNF", "IL1B", "IL6", "PTGS2", "MMP1", "MMP3", "MMP9", "MMP13", "TLR4", "NFKB1", "RELA",
            "JAK1", "JAK2", "STAT3", "VEGFA", "CXCL8", "CCL2"
        }},
        "hsa04930": {"name": "Type II diabetes mellitus", "category": "Endocrine & Metabolic", "genes": {
            "INSR", "IRS1", "IRS2", "PIK3CA", "AKT1", "AKT2", "PRKAA1", "PPARG", "PPARA", "SLC2A4",
            "TNF", "IL6", "MTOR", "GSK3B", "MAPK8"
        }},
        "hsa05010": {"name": "Alzheimer disease", "category": "Neurodegenerative", "genes": {
            "APP", "PSEN1", "PSEN2", "APOE", "MAPT", "BACE1", "ACHE", "BCHE", "GSK3B", "CDK5",
            "CASP3", "NOS2", "TNF", "IL1B", "CALM1"
        }},
        "hsa04080": {"name": "Neuroactive ligand-receptor interaction", "category": "Signaling & Neural", "genes": {
            "DRD1", "DRD2", "DRD3", "HTR1A", "HTR2A", "HTR2C", "ADRA1A", "ADRA2A", "ADRB1", "ADRB2",
            "OPRM1", "OPRD1", "CHRM1", "CHRM2", "CHRM3", "CNR1", "CNR2", "GABRA1", "GRIN1"
        }},
        "hsa04020": {"name": "Calcium signaling pathway", "category": "Signal Transduction", "genes": {
            "CALM1", "CALM2", "CALM3", "CAMK2A", "PRKCA", "PRKCB", "NOS1", "NOS3", "RYR1", "ITPR1", "ATP2A2"
        }},
        "hsa04910": {"name": "Insulin signaling pathway", "category": "Endocrine & Metabolic", "genes": {
            "INSR", "IRS1", "PIK3CA", "AKT1", "AKT2", "MTOR", "GSK3B", "FOXO1", "PRKAA1", "SLC2A4", "PTPN1"
        }},
        "GO:0008283": {"name": "GO: Regulation of cell proliferation", "category": "Gene Ontology (BP)", "genes": {
            "EGFR", "ERBB2", "MET", "FGFR1", "PDGFRA", "BRAF", "KRAS", "PIK3CA", "AKT1", "CCND1", "TP53", "MYC"
        }},
        "GO:0006954": {"name": "GO: Inflammatory response", "category": "Gene Ontology (BP)", "genes": {
            "TNF", "IL1B", "IL6", "PTGS1", "PTGS2", "NOS2", "ALOX5", "NFKB1", "RELA", "TLR4", "CXCL8"
        }},
        "GO:0006915": {"name": "GO: Apoptotic process", "category": "Gene Ontology (BP)", "genes": {
            "CASP3", "CASP7", "CASP8", "CASP9", "BCL2", "BAX", "BAK1", "TP53", "FAS", "TNF", "MCL1"
        }},
        "GO:0001525": {"name": "GO: Angiogenesis", "category": "Gene Ontology (BP)", "genes": {
            "VEGFA", "KDR", "FLT1", "TEK", "ANGPT1", "HIF1A", "NOS3", "MMP2", "MMP9", "FGFR1"
        }},
        "GO:0006468": {"name": "GO: Protein phosphorylation", "category": "Gene Ontology (BP)", "genes": {
            "EGFR", "ERBB2", "SRC", "ABL1", "BRAF", "MAPK1", "MAPK3", "AKT1", "MTOR", "JAK1", "CDK1"
        }}
    }

    @classmethod
    def perform_enrichment(
        cls,
        target_genes: List[str],
        min_overlap: int = 1,
        fdr_cutoff: float = 0.05
    ) -> pd.DataFrame:
        """
        Calculates Hypergeometric / Fisher's exact enrichment p-value and Benjamini-Hochberg FDR
        for input target genes across the curated KEGG and Gene Ontology database.
        """
        clean_targets = set(g.strip().upper() for g in target_genes if g and str(g).strip())
        n_targets = len(clean_targets)
        if n_targets == 0:
            return pd.DataFrame()

        # Background proteome estimate
        N_universe = 20000

        records = []
        for p_id, p_info in cls.PATHWAY_DATABASE.items():
            p_genes = set(p_info["genes"])
            M_pathway = len(p_genes)
            overlap_genes = clean_targets.intersection(p_genes)
            k_overlap = len(overlap_genes)

            if k_overlap >= min_overlap:
                # Hypergeometric test: p-value of observing >= k overlap genes by chance
                # scipy.stats.hypergeom(M=N_universe, n=M_pathway, N=n_targets).sf(k-1)
                p_val = float(stats.hypergeom.sf(k_overlap - 1, N_universe, M_pathway, n_targets))
                gene_ratio = float(k_overlap / n_targets)
                bg_ratio = float(M_pathway / N_universe)
                enrichment_factor = float(gene_ratio / bg_ratio) if bg_ratio > 0 else 1.0

                records.append({
                    "Pathway_ID": p_id,
                    "Pathway_Name": p_info["name"],
                    "Category": p_info["category"],
                    "Gene_Count": k_overlap,
                    "Gene_Ratio": gene_ratio,
                    "Bg_Count": M_pathway,
                    "Enrichment_Factor": round(enrichment_factor, 2),
                    "p_value": p_val,
                    "Target_Genes": sorted(list(overlap_genes)),
                    "Genes_Str": ", ".join(sorted(list(overlap_genes)))
                })

        if not records:
            return pd.DataFrame()

        df = pd.DataFrame(records)

        # Benjamini-Hochberg False Discovery Rate (FDR)
        df = df.sort_values(by="p_value", ascending=True).reset_index(drop=True)
        m = len(df)
        df["FDR"] = [min(1.0, (df.loc[i, "p_value"] * m) / (i + 1)) for i in range(m)]

        # Monotonicity adjustment for BH FDR
        for i in range(m - 2, -1, -1):
            df.loc[i, "FDR"] = min(df.loc[i, "FDR"], df.loc[i + 1, "FDR"])

        df["-log10(p_value)"] = -np.log10(np.clip(df["p_value"], 1e-30, 1.0))
        df["-log10(FDR)"] = -np.log10(np.clip(df["FDR"], 1e-30, 1.0))

        return df

    # -------------------------------------------------------------------------
    # 3.1 Bubble Plots (Matplotlib & Plotly)
    # -------------------------------------------------------------------------
    @classmethod
    def plot_bubble_matplotlib(
        cls,
        enrichment_df: pd.DataFrame,
        top_n: int = 15,
        x_metric: str = "Gene_Ratio",
        color_metric: str = "p_value",
        title: str = "KEGG / GO Pathway Enrichment Analysis (Bubble Plot)",
        figsize: Tuple[int, int] = (9, 7),
        dpi: int = DEFAULT_PUBLICATION_DPI
    ) -> plt.Figure:
        """
        Publication-grade Bubble Plot:
        Y-axis: Pathway Name
        X-axis: Gene Ratio or Enrichment Factor
        Node Size: Target Count
        Color Gradient: p-value / FDR
        """
        fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
        fig.patch.set_facecolor("#ffffff")
        ax.set_facecolor("#ffffff")

        if enrichment_df.empty:
            ax.text(0.5, 0.5, "No enriched pathways found", ha="center", va="center")
            return fig

        df_top = enrichment_df.head(top_n).iloc[::-1].reset_index(drop=True)

        y_positions = range(len(df_top))
        pathway_labels = df_top["Pathway_Name"].tolist()
        x_vals = df_top[x_metric].tolist()
        counts = df_top["Gene_Count"].tolist()
        colors = df_top[color_metric].tolist()

        # Dot sizes scaled proportional to count
        sizes = [60 + (c * 35) for c in counts]

        # Inverted color map (lower p-value = intense red/orange)
        cmap = matplotlib.colormaps["YlOrRd_r"] if hasattr(matplotlib, "colormaps") else plt.cm.get_cmap("YlOrRd_r")
        norm = Normalize(vmin=min(colors), vmax=max(colors))

        scatter = ax.scatter(
            x_vals, y_positions,
            s=sizes,
            c=colors,
            cmap=cmap,
            norm=norm,
            edgecolors="#2c3e50",
            linewidths=1.2,
            zorder=3
        )

        ax.set_yticks(y_positions)
        ax.set_yticklabels(pathway_labels, fontsize=9.5, fontweight="bold", color="#2c3e50")
        ax.set_xlabel("Gene Ratio" if x_metric == "Gene_Ratio" else "Fold Enrichment Factor", fontsize=10.5, fontweight="bold", color="#2c3e50")
        ax.grid(axis="x", linestyle="--", alpha=0.5, zorder=1)

        # Colorbar
        cbar = plt.colorbar(scatter, ax=ax, fraction=0.035, pad=0.03)
        cbar.set_label(f"Significance ({color_metric})", fontsize=9.5, fontweight="bold")

        # Size legend
        sample_counts = sorted(list(set(counts)))
        if len(sample_counts) > 3:
            sample_counts = [min(sample_counts), sample_counts[len(sample_counts)//2], max(sample_counts)]
        legend_handles = [
            plt.scatter([], [], s=60 + (c * 35), c="#bdc3c7", edgecolors="#2c3e50", label=f"{c} genes")
            for c in sample_counts
        ]
        ax.legend(handles=legend_handles, title="Gene Count", loc="lower right", frameon=True, fontsize=8.5)

        ax.set_title(title, fontsize=12.5, fontweight="bold", pad=15, color="#2c3e50")
        plt.tight_layout()
        return fig

    @classmethod
    def plot_bubble_plotly(
        cls,
        enrichment_df: pd.DataFrame,
        top_n: int = 15,
        x_metric: str = "Gene_Ratio",
        color_metric: str = "p_value",
        title: str = "Interactive Pathway Enrichment Bubble Plot"
    ) -> go.Figure:
        """Interactive Plotly Bubble Plot with rich tooltips displaying member target genes."""
        if enrichment_df.empty:
            fig = go.Figure()
            fig.update_layout(title="No enriched pathways available to plot")
            return fig

        df_top = enrichment_df.head(top_n).iloc[::-1].reset_index(drop=True)

        hovers = []
        for _, r in df_top.iterrows():
            hovers.append(
                f"<b>Pathway:</b> {r['Pathway_Name']}<br>"
                f"<b>Category:</b> {r['Category']}<br>"
                f"<b>Gene Ratio:</b> {r['Gene_Ratio']:.3f} ({r['Gene_Count']}/{r['Bg_Count']})<br>"
                f"<b>Enrichment Factor:</b> {r['Enrichment_Factor']}x<br>"
                f"<b>p-value:</b> {r['p_value']:.2e}<br>"
                f"<b>FDR:</b> {r['FDR']:.2e}<br>"
                f"<b>Genes:</b> {r['Genes_Str']}"
            )

        fig = go.Figure(go.Scatter(
            x=df_top[x_metric],
            y=df_top["Pathway_Name"],
            mode="markers",
            hovertext=hovers,
            hoverinfo="text",
            marker=dict(
                size=df_top["Gene_Count"],
                sizemode="diameter",
                sizeref=max(df_top["Gene_Count"]) / 36,
                sizemin=10,
                color=df_top[color_metric],
                colorscale="YlOrRd_r",
                showscale=True,
                colorbar=dict(title=color_metric),
                line=dict(width=1.5, color="#ffffff")
            )
        ))

        fig.update_layout(
            title=dict(text=title, font=dict(size=16, color="#ecf0f1")),
            xaxis=dict(title="Gene Ratio" if x_metric == "Gene_Ratio" else "Enrichment Factor", gridcolor="#2c3e50"),
            yaxis=dict(title="Enriched Biological Pathways", gridcolor="#2c3e50"),
            paper_bgcolor="#1a1c23",
            plot_bgcolor="#1a1c23",
            font_color="#ecf0f1",
            margin=dict(l=260, r=40, t=60, b=50)
        )
        return fig

    # -------------------------------------------------------------------------
    # 3.2 Bar Charts (Matplotlib & Plotly)
    # -------------------------------------------------------------------------
    @classmethod
    def plot_bar_matplotlib(
        cls,
        enrichment_df: pd.DataFrame,
        top_n: int = 15,
        sort_by: str = "-log10(p_value)",
        title: str = "Top Enriched Biological Pathways",
        figsize: Tuple[int, int] = (9, 6),
        dpi: int = DEFAULT_PUBLICATION_DPI
    ) -> plt.Figure:
        """Horizontal bar chart ranking top pathways by statistical significance or count."""
        fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
        fig.patch.set_facecolor("#ffffff")
        ax.set_facecolor("#ffffff")

        if enrichment_df.empty:
            ax.text(0.5, 0.5, "No enriched pathways found", ha="center", va="center")
            return fig

        metric_col = "-log10(p_value)" if "-log10" in sort_by else "Gene_Count"
        df_top = enrichment_df.sort_values(by=metric_col, ascending=False).head(top_n).iloc[::-1]

        y_positions = range(len(df_top))
        vals = df_top[metric_col].tolist()
        labels = df_top["Pathway_Name"].tolist()
        p_vals = df_top["p_value"].tolist()

        cmap = matplotlib.colormaps["Blues"] if hasattr(matplotlib, "colormaps") else plt.cm.get_cmap("Blues")
        norm = Normalize(vmin=min(vals), vmax=max(vals))
        bar_colors = [cmap(norm(v)) for v in vals]

        bars = ax.barh(y_positions, vals, color=bar_colors, edgecolor="#2c3e50", height=0.65, zorder=2)

        # Value annotations on bars
        for bar, count, p in zip(bars, df_top["Gene_Count"], p_vals):
            w = bar.get_width()
            ax.text(w + 0.1, bar.get_y() + bar.get_height() / 2.0, f"{count} targets (p={p:.1e})",
                    va="center", ha="left", fontsize=8, color="#2c3e50", fontweight="bold")

        ax.set_yticks(y_positions)
        ax.set_yticklabels(labels, fontsize=9.5, fontweight="bold", color="#2c3e50")
        ax.set_xlabel("-log10(p-value)" if metric_col == "-log10(p_value)" else "Target Gene Count", fontsize=10, fontweight="bold", color="#2c3e50")
        ax.grid(axis="x", linestyle="--", alpha=0.5, zorder=1)
        ax.set_title(title, fontsize=12.5, fontweight="bold", pad=15, color="#2c3e50")
        plt.tight_layout()
        return fig

    @classmethod
    def plot_bar_plotly(
        cls,
        enrichment_df: pd.DataFrame,
        top_n: int = 15,
        sort_by: str = "-log10(p_value)",
        title: str = "Top Enriched Biological Pathways (Bar Chart)"
    ) -> go.Figure:
        """Interactive Plotly Horizontal Bar Chart ranking top pathways."""
        if enrichment_df.empty:
            fig = go.Figure()
            fig.update_layout(title="No enriched pathways available to plot")
            return fig

        metric_col = "-log10(p_value)" if "-log10" in sort_by else "Gene_Count"
        df_top = enrichment_df.sort_values(by=metric_col, ascending=False).head(top_n).iloc[::-1]

        fig = go.Figure(go.Bar(
            x=df_top[metric_col],
            y=df_top["Pathway_Name"],
            orientation="h",
            marker=dict(
                color=df_top[metric_col],
                colorscale="Viridis",
                showscale=True,
                colorbar=dict(title=metric_col)
            ),
            text=[f"{c} targets" for c in df_top["Gene_Count"]],
            textposition="inside",
            hovertext=[f"<b>{row['Pathway_Name']}</b><br>p-value: {row['p_value']:.2e}<br>Genes: {row['Genes_Str']}" for _, row in df_top.iterrows()],
            hoverinfo="text"
        ))

        fig.update_layout(
            title=dict(text=title, font=dict(size=16, color="#ecf0f1")),
            xaxis=dict(title=metric_col, gridcolor="#2c3e50"),
            yaxis=dict(title="Enriched Biological Pathways", gridcolor="#2c3e50"),
            paper_bgcolor="#1a1c23",
            plot_bgcolor="#1a1c23",
            font_color="#ecf0f1",
            margin=dict(l=260, r=40, t=60, b=50)
        )
        return fig

    # -------------------------------------------------------------------------
    # 3.3 Chord Diagrams (Matplotlib & Plotly)
    # -------------------------------------------------------------------------
    @classmethod
    def plot_chord_matplotlib(
        cls,
        enrichment_df: pd.DataFrame,
        target_records: List[Dict[str, Any]],
        top_pathways: int = 6,
        top_genes: int = 14,
        title: str = "Compound / Target – Pathway Chord Diagram",
        figsize: Tuple[int, int] = (10, 10),
        dpi: int = DEFAULT_PUBLICATION_DPI
    ) -> plt.Figure:
        """
        Generates a circular Chord Diagram connecting active molecules or target genes
        to multiple metabolic/signaling pathways via smooth Bézier curves.
        """
        fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
        fig.patch.set_facecolor("#ffffff")
        ax.set_facecolor("#ffffff")

        if enrichment_df.empty:
            ax.text(0.5, 0.5, "No pathway data for Chord Diagram", ha="center", va="center")
            return fig

        # Extract top pathways
        top_pways = enrichment_df.head(top_pathways).to_dict(orient="records")

        # Extract gene-to-pathway mapping
        gene_to_pways = defaultdict(list)
        pway_genes = {}
        for p in top_pways:
            p_name = p["Pathway_Name"]
            g_list = p["Target_Genes"]
            pway_genes[p_name] = g_list
            for g in g_list:
                gene_to_pways[g].append(p_name)

        # Select top genes by degree of pathway involvement
        sorted_genes = sorted(gene_to_pways.keys(), key=lambda g: len(gene_to_pways[g]), reverse=True)[:top_genes]

        pway_names = [p["Pathway_Name"] for p in top_pways]
        n_pways = len(pway_names)
        n_genes = len(sorted_genes)
        total_entities = n_pways + n_genes

        if total_entities == 0:
            ax.text(0.5, 0.5, "No overlapping connections for Chord Diagram", ha="center", va="center")
            return fig

        # Place Pathways on Upper Arc (0 to pi), Genes on Lower Arc (pi to 2pi)
        pos = {}
        p_angles = np.linspace(math.pi * 0.1, math.pi * 0.9, n_pways)
        for name, angle in zip(pway_names, p_angles):
            pos[name] = (math.cos(angle), math.sin(angle), angle)

        g_angles = np.linspace(math.pi * 1.1, math.pi * 1.9, n_genes)
        for g, angle in zip(sorted_genes, g_angles):
            pos[g] = (math.cos(angle), math.sin(angle), angle)

        # Colors for pathways
        pway_palette = ["#e74c3c", "#3498db", "#2ecc71", "#f39c12", "#9b59b6", "#1abc9c", "#e67e22"]
        pway_colors = {name: pway_palette[i % len(pway_palette)] for i, name in enumerate(pway_names)}

        # Draw chords as quadratic Bézier curves through origin
        for p_name in pway_names:
            px, py, _ = pos[p_name]
            p_col = pway_colors[p_name]
            for g in pway_genes.get(p_name, []):
                if g in pos:
                    gx, gy, _ = pos[g]
                    verts = [(px, py), (0.0, 0.0), (gx, gy)]
                    codes = [Path.MOVETO, Path.CURVE3, Path.CURVE3]
                    path = Path(verts, codes)
                    patch = patches.PathPatch(path, facecolor="none", edgecolor=p_col, lw=1.8, alpha=0.45)
                    ax.add_patch(patch)

        # Draw Pathway nodes & labels (Upper arc)
        for p_name in pway_names:
            x, y, angle = pos[p_name]
            col = pway_colors[p_name]
            ax.scatter(x, y, s=280, color=col, edgecolors="#2c3e50", lw=1.5, zorder=3)
            # Label
            rot = math.degrees(angle) - 90
            ha = "left" if math.cos(angle) >= 0 else "right"
            ax.text(x * 1.14, y * 1.14, p_name, fontsize=8.5, fontweight="bold", color="#2c3e50",
                    ha=ha, va="center", rotation=rot, rotation_mode="anchor")

        # Draw Target Gene nodes & labels (Lower arc)
        for g in sorted_genes:
            x, y, angle = pos[g]
            ax.scatter(x, y, s=200, color="#34495e", edgecolors="#2c3e50", lw=1.2, zorder=3)
            rot = math.degrees(angle) + 90
            ha = "right" if math.cos(angle) >= 0 else "left"
            ax.text(x * 1.12, y * 1.12, g, fontsize=8.5, fontweight="bold", color="#2c3e50",
                    ha=ha, va="center", rotation=rot, rotation_mode="anchor")

        ax.set_xlim(-1.6, 1.6)
        ax.set_ylim(-1.6, 1.6)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(title, fontsize=13, fontweight="bold", pad=20, color="#2c3e50")
        plt.tight_layout()
        return fig

    @classmethod
    def plot_chord_plotly(
        cls,
        enrichment_df: pd.DataFrame,
        target_records: List[Dict[str, Any]],
        top_pathways: int = 6,
        top_genes: int = 14,
        title: str = "Interactive Target – Pathway Chord Diagram"
    ) -> go.Figure:
        """Interactive circular Plotly Chord diagram with spline connections."""
        if enrichment_df.empty:
            fig = go.Figure()
            fig.update_layout(title="No pathway data for Chord Diagram")
            return fig

        top_pways = enrichment_df.head(top_pathways).to_dict(orient="records")
        gene_to_pways = defaultdict(list)
        pway_genes = {}
        for p in top_pways:
            p_name = p["Pathway_Name"]
            g_list = p["Target_Genes"]
            pway_genes[p_name] = g_list
            for g in g_list:
                gene_to_pways[g].append(p_name)

        sorted_genes = sorted(gene_to_pways.keys(), key=lambda g: len(gene_to_pways[g]), reverse=True)[:top_genes]
        pway_names = [p["Pathway_Name"] for p in top_pways]
        n_pways = len(pway_names)
        n_genes = len(sorted_genes)

        pos = {}
        p_angles = np.linspace(math.pi * 0.1, math.pi * 0.9, n_pways)
        for name, angle in zip(pway_names, p_angles):
            pos[name] = (math.cos(angle), math.sin(angle))

        g_angles = np.linspace(math.pi * 1.1, math.pi * 1.9, n_genes)
        for g, angle in zip(sorted_genes, g_angles):
            pos[g] = (math.cos(angle), math.sin(angle))

        traces = []
        pway_palette = ["#e74c3c", "#3498db", "#2ecc71", "#f39c12", "#9b59b6", "#1abc9c"]

        # Chords as 3-point lines through center
        for i, p_name in enumerate(pway_names):
            px, py = pos[p_name]
            p_col = pway_palette[i % len(pway_palette)]
            for g in pway_genes.get(p_name, []):
                if g in pos:
                    gx, gy = pos[g]
                    traces.append(go.Scatter(
                        x=[px, 0.0, gx],
                        y=[py, 0.0, gy],
                        mode="lines",
                        line=dict(shape="spline", width=1.5, color=p_col),
                        hoverinfo="text",
                        hovertext=f"<b>Link:</b> {g} ➔ {p_name}",
                        showlegend=False
                    ))

        # Pathway Nodes
        px_vals = [pos[p][0] for p in pway_names]
        py_vals = [pos[p][1] for p in pway_names]
        traces.append(go.Scatter(
            x=px_vals, y=py_vals,
            mode="markers+text",
            name="Pathways",
            text=pway_names,
            textposition="top center",
            marker=dict(size=24, color="#e74c3c", symbol="diamond", line=dict(width=1.5, color="#ffffff")),
            hoverinfo="text",
            hovertext=[f"<b>Pathway:</b> {p}" for p in pway_names]
        ))

        # Gene Nodes
        gx_vals = [pos[g][0] for g in sorted_genes]
        gy_vals = [pos[g][1] for g in sorted_genes]
        traces.append(go.Scatter(
            x=gx_vals, y=gy_vals,
            mode="markers+text",
            name="Target Genes",
            text=sorted_genes,
            textposition="bottom center",
            marker=dict(size=18, color="#3498db", symbol="circle", line=dict(width=1.5, color="#ffffff")),
            hoverinfo="text",
            hovertext=[f"<b>Target Gene:</b> {g}<br>Pathways: {len(gene_to_pways[g])}" for g in sorted_genes]
        ))

        fig = go.Figure(
            data=traces,
            layout=go.Layout(
                title=dict(text=title, font=dict(size=16, color="#ecf0f1")),
                showlegend=True,
                paper_bgcolor="#1a1c23",
                plot_bgcolor="#1a1c23",
                font_color="#ecf0f1",
                hovermode="closest",
                xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                margin=dict(l=40, r=40, t=60, b=40)
            )
        )
        return fig
