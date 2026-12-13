"""
Interactive Web Visualizer Engine (Pyvis / Vis.js & Plotly)
===========================================================
Generates publication-quality, modern, physics-driven interactive network
visualizations and hierarchical pathway diagrams for network pharmacology.

Capabilities:
- Force-Directed / Prefuse Force-Directed Layout
- yFiles Organic Layout (Emulation for smooth aesthetic biological plots)
- Circular / Hierarchical Concentric Layout (Herbs Outer, Targets Middle, Diseases Center)
- Node Shape by Type (Hexagons for Drugs/Herbs, Circles for Targets, Diamonds for Diseases/Pathways)
- Node Size & Continuous Color by Degree (Cool Blue -> Yellow -> Bright Red)
- Edge Weight & Thickness mapped to STRING confidence scores / interaction scores
- Pyvis / Vis.js physics-driven interactive canvas
- Plotly 2D/3D Network, CytoHubba Hub Targets charts, and NetworkAnalyzer distributions
- Plotly Sunburst & Treemap diagrams of Gene Ontology and biological pathways
"""

import os
import json
from typing import Dict, List, Set, Tuple, Any, Optional
import pandas as pd
import networkx as nx
import plotly.graph_objects as go
from pyvis.network import Network

from network_layouts import NetworkVisualLayouts
from target_prediction_engine import to_os_safe_path


class InteractiveWebVisualizer:
    """Produces interactive HTML network visualizers via Pyvis and Plotly."""

    @classmethod
    def generate_pyvis_network_html(
        cls,
        G: nx.Graph,
        output_filepath: str,
        meta_nodes: Optional[List[Dict[str, Any]]] = None,
        height: str = "750px",
        width: str = "100%",
        layout_name: str = "prefuse",
        color_by_degree: bool = True,
        physics_enabled: bool = True
    ) -> str:
        """
        Generates a standalone, responsive, interactive HTML network using Pyvis / Vis.js.
        Supports Prefuse force-directed, yFiles organic, and concentric circular layouts,
        node shapes by type, continuous degree color/size mapping, and score-based edge thickness.
        """
        net = Network(height=height, width=width, bgcolor="#1a1c23", font_color="white", directed=False)

        # Meta-node lookup
        meta_lookup = {m["meta_node_id"]: m for m in (meta_nodes or [])}

        # Calculate degrees across graph
        degrees = dict(G.degree())
        deg_values = list(degrees.values()) if degrees else [1]
        min_deg = min(deg_values) if deg_values else 1
        max_deg = max(deg_values) if deg_values else 1

        # Compute positions according to selected layout
        pos = {}
        lay_clean = layout_name.lower()
        if "organic" in lay_clean or "yfiles" in lay_clean:
            pos = NetworkVisualLayouts.yfiles_organic_layout(G)
        elif "concentric" in lay_clean or "circular" in lay_clean:
            pos = NetworkVisualLayouts.circular_concentric_layout(G)
        elif "hierarch" in lay_clean or "tier" in lay_clean:
            pos = NetworkVisualLayouts.hierarchical_tier_layout(G)
        elif "prefuse" in lay_clean or "force" in lay_clean:
            pos = NetworkVisualLayouts.prefuse_force_directed_layout(G)

        # Add Nodes
        for n, d in G.nodes(data=True):
            n_type = str(d.get("type", "Target"))
            is_meta = d.get("Is_MetaNode", False) or n_type == "MetaNode" or "disease" in n_type.lower() or "pathway" in n_type.lower()
            deg = degrees.get(n, 1)

            # Node Coordinates (if fixed by layout)
            coord_kwargs = {}
            if pos and str(n) in pos:
                coord_kwargs["x"] = int(pos[str(n)][0] * 550)
                coord_kwargs["y"] = int(pos[str(n)][1] * 550)

            # Shape by Type:
            # Hexagons for Drug / Herb components, Circles for Targets, Diamonds for Pathways / Diseases
            shape = NetworkVisualLayouts.get_node_shape(n_type, framework="pyvis")

            # Size by Degree
            node_size = NetworkVisualLayouts.get_node_size(deg, min_deg, max_deg, min_size=20, max_size=55)

            # Color by Degree (continuous gradient: blue -> orange -> bright red)
            degree_col = NetworkVisualLayouts.get_degree_color(deg, min_deg, max_deg)

            if is_meta:
                # Disease / Pathway / Meta-Node styling
                m_info = meta_lookup.get(n, {})
                members_preview = ", ".join(m_info.get("members", [])[:10])
                if len(m_info.get("members", [])) > 10:
                    members_preview += f" ... (+{len(m_info.get('members', [])) - 10} more)"

                tooltip = f"""
                <div style="font-family: Segoe UI, sans-serif; padding: 10px; font-size: 13px; max-width: 320px; color: #2c3e50; background: #ffffff; border-radius: 8px;">
                    <h4 style="margin:0 0 6px 0; color: #8e44ad;">💎 Disease / Pathway: {d.get('Label', n)}</h4>
                    <p style="margin:3px 0;"><strong>Node Degree:</strong> {deg} interactions</p>
                    <p style="margin:3px 0;"><strong>Gene Ontology (BP):</strong> {m_info.get('go_bp', d.get('Pathway_Name', 'N/A'))}</p>
                    <p style="margin:3px 0;"><strong>Member Proteins:</strong><br><span style="font-size:11px; color:#555;">{members_preview or d.get('Associated_Disease', 'N/A')}</span></p>
                </div>
                """
                net.add_node(
                    n,
                    label=d.get("Label", str(n)),
                    title=tooltip,
                    color="#9b59b6" if not color_by_degree else degree_col,
                    shape="diamond",
                    size=max(32, node_size + 8),
                    font={"size": 14, "face": "Segoe UI", "color": "#ffffff", "bold": True},
                    borderWidth=3,
                    borderWidthSelected=5,
                    **coord_kwargs
                )

            elif "ligand" in n_type.lower() or "herb" in n_type.lower() or "compound" in n_type.lower():
                # Herb / Drug Component (Hexagon)
                tooltip = f"""
                <div style="font-family: Segoe UI, sans-serif; padding: 10px; font-size: 13px; color: #2c3e50; background: #ffffff; border-radius: 8px;">
                    <h4 style="margin:0 0 6px 0; color: #e67e22;">⬡ Drug / Herb Component: {n}</h4>
                    <p style="margin:3px 0;"><strong>Degree:</strong> {deg} interacting targets</p>
                    <p style="margin:3px 0;"><strong>MW:</strong> {d.get('mw', 'N/A')}</p>
                    <p style="margin:3px 0;"><strong>LogP:</strong> {d.get('logp', 'N/A')}</p>
                    <p style="margin:3px 0;"><strong>PubChem CID:</strong> {d.get('PubChem_CID', 'N/A')}</p>
                </div>
                """
                net.add_node(
                    n,
                    label=f"⬡ {n}",
                    title=tooltip,
                    color="#e67e22" if not color_by_degree else degree_col,
                    shape="hexagon",
                    size=max(34, node_size + 10),
                    font={"size": 14, "face": "Segoe UI", "color": "#ffffff", "bold": True},
                    borderWidth=3,
                    **coord_kwargs
                )

            else:
                # Target Protein (Circle)
                eff = d.get("Directionality", "")
                eff_color = "#27ae60" if "+" in eff else ("#c0392b" if "-" in eff else "#16a085")
                uniprot = d.get("UniProt_ID", "N/A")
                t_class = d.get("Target_Class", "Unclassified")
                tooltip = f"""
                <div style="font-family: Segoe UI, sans-serif; padding: 10px; font-size: 13px; color: #2c3e50; background: #ffffff; border-radius: 8px;">
                    <h4 style="margin:0 0 6px 0; color: #2980b9;">🎯 Target Protein: {n}</h4>
                    <p style="margin:3px 0;"><strong>Protein Name:</strong> {d.get('Protein_Name', n)}</p>
                    <p style="margin:3px 0;"><strong>Target Degree:</strong> <span style="font-weight:bold; color:#e74c3c;">{deg}</span></p>
                    <p style="margin:3px 0;"><strong>Class:</strong> {t_class}</p>
                    <p style="margin:3px 0;"><strong>Efficacy:</strong> <span style="font-weight:bold; color:{eff_color};">{eff}</span></p>
                    <p style="margin:3px 0;"><strong>UniProt ID:</strong> {uniprot}</p>
                </div>
                """
                node_col = degree_col if color_by_degree else d.get("Cluster_Color", "#16a085")
                net.add_node(
                    n,
                    label=str(n),
                    title=tooltip,
                    color=node_col,
                    shape="dot",
                    size=node_size,
                    font={"size": 12, "face": "Segoe UI", "color": "#ecf0f1"},
                    **coord_kwargs
                )

        # Add Edges with thickness mapped to interaction scores / STRING confidence
        for u, v, d in G.edges(data=True):
            e_type = d.get("type", "")
            direction = str(d.get("directionality", ""))
            weight_val = float(d.get("string_score", d.get("weight", 0.6)))

            # Edge thickness scaled continuously by interaction score / confidence
            edge_width = NetworkVisualLayouts.get_edge_thickness(weight_val, min_width=1.5, max_width=6.5)

            if "Activation" in direction or direction == "+":
                edge_color = "#27ae60"  # Emerald Green
            elif "Inhibition" in direction or direction == "-":
                edge_color = "#c0392b"  # Crimson Red
            elif e_type == "PPI":
                # STRING PPI edge
                edge_color = "#95a5a6"
            elif e_type == "Ligand-MetaNode":
                edge_color = d.get("color", "#3498db")
            else:
                edge_color = d.get("color", "#7f8c8d")

            edge_title = f"Type: {e_type} | Confidence / Score: {weight_val:.3f}"
            net.add_edge(u, v, color=edge_color, width=edge_width, title=edge_title)

        # Configure vis.js physics & options
        physics_config = {
            "enabled": physics_enabled,
            "forceAtlas2Based": {
                "gravitationalConstant": -55,
                "centralGravity": 0.015,
                "springLength": 115,
                "springConstant": 0.08,
                "damping": 0.4
            },
            "solver": "forceAtlas2Based",
            "stabilization": {"iterations": 150}
        }

        # If circular or hierarchical layout, soften physics so manual coordinates hold cleanly
        if "concentric" in lay_clean or "hierarch" in lay_clean:
            physics_config["forceAtlas2Based"]["springConstant"] = 0.02
            physics_config["stabilization"]["iterations"] = 30

        options = {
            "physics": physics_config,
            "interaction": {
                "hover": True,
                "navigationButtons": True,
                "keyboard": True,
                "tooltipDelay": 120
            }
        }
        net.set_options(json.dumps(options))

        # Save HTML
        safe_out = to_os_safe_path(output_filepath)
        net.save_graph(safe_out)
        return output_filepath

    @classmethod
    def create_plotly_network_figure(
        cls,
        G: nx.Graph,
        title: str = "Interactive Network Pharmacology Graph",
        layout_name: str = "prefuse",
        color_by_degree: bool = True
    ) -> go.Figure:
        """
        Creates a high-performance Plotly interactive 2D graph with layout,
        hover-cards, continuous degree color mapping, and score-based edge thickness.
        """
        degrees = dict(G.degree())
        deg_values = list(degrees.values()) if degrees else [1]
        min_deg = min(deg_values) if deg_values else 1
        max_deg = max(deg_values) if deg_values else 1

        lay_clean = layout_name.lower()
        if "organic" in lay_clean or "yfiles" in lay_clean:
            pos = NetworkVisualLayouts.yfiles_organic_layout(G)
        elif "concentric" in lay_clean or "circular" in lay_clean:
            pos = NetworkVisualLayouts.circular_concentric_layout(G)
        elif "hierarch" in lay_clean or "tier" in lay_clean:
            pos = NetworkVisualLayouts.hierarchical_tier_layout(G)
        else:
            pos = NetworkVisualLayouts.prefuse_force_directed_layout(G)

        # Build Edges with width mapped to interaction score
        edge_traces = []
        for u, v, d in G.edges(data=True):
            if str(u) in pos and str(v) in pos:
                x0, y0 = pos[str(u)]
                x1, y1 = pos[str(v)]
                weight_val = float(d.get("string_score", d.get("weight", 0.6)))
                width = NetworkVisualLayouts.get_edge_thickness(weight_val, min_width=1.0, max_width=5.0)

                direction = str(d.get("directionality", ""))
                if "+" in direction:
                    e_col = "#27ae60"
                elif "-" in direction:
                    e_col = "#c0392b"
                elif d.get("type") == "PPI":
                    e_col = "#7f8c8d"
                else:
                    e_col = "#57606f"

                edge_traces.append(go.Scatter(
                    x=[x0, x1, None],
                    y=[y0, y1, None],
                    line=dict(width=width, color=e_col),
                    hoverinfo="text",
                    text=f"Edge: {u} - {v} (Score: {weight_val:.2f})",
                    mode="lines"
                ))

        # Node categories for distinct symbol mapping:
        # Hexagons for Drug / Herb components, Circles for Targets, Diamonds for Pathways / Diseases
        categories = {
            "Ligand": {"nodes": [], "x": [], "y": [], "symbol": "hexagon", "text": [], "color": [], "size": []},
            "Target": {"nodes": [], "x": [], "y": [], "symbol": "circle", "text": [], "color": [], "size": []},
            "Disease": {"nodes": [], "x": [], "y": [], "symbol": "diamond", "text": [], "color": [], "size": []}
        }

        for n, d in G.nodes(data=True):
            if str(n) not in pos:
                continue
            x, y = pos[str(n)]
            deg = degrees.get(n, 1)
            deg_col = NetworkVisualLayouts.get_degree_color(deg, min_deg, max_deg)
            node_size = NetworkVisualLayouts.get_node_size(deg, min_deg, max_deg, min_size=18, max_size=42)

            n_type = str(d.get("type", "Target")).lower()
            if "ligand" in n_type or "herb" in n_type or "compound" in n_type:
                cat = "Ligand"
                hover = f"<b>⬡ Herb / Drug: {n}</b><br>Degree: {deg}<br>MW: {d.get('mw', 'N/A')}<br>LogP: {d.get('logp', 'N/A')}"
            elif "disease" in n_type or "pathway" in n_type or d.get("Is_MetaNode"):
                cat = "Disease"
                hover = f"<b>💎 Disease / Pathway: {d.get('Label', n)}</b><br>Degree: {deg}<br>Targets: {d.get('Member_Count', 1)}"
            else:
                cat = "Target"
                eff = d.get("Directionality", "N/A")
                hover = f"<b>🎯 Target: {n}</b><br>Degree: {deg}<br>Protein: {d.get('Protein_Name', n)}<br>Efficacy: {eff}"

            categories[cat]["nodes"].append(n)
            categories[cat]["x"].append(x)
            categories[cat]["y"].append(y)
            categories[cat]["text"].append(hover)
            categories[cat]["color"].append(deg_col if color_by_degree else d.get("Color", "#3498db"))
            categories[cat]["size"].append(node_size)

        node_traces = []
        for cat_name, cat_data in categories.items():
            if cat_data["x"]:
                node_traces.append(go.Scatter(
                    x=cat_data["x"],
                    y=cat_data["y"],
                    mode="markers+text",
                    name=cat_name,
                    marker=dict(
                        symbol=cat_data["symbol"],
                        color=cat_data["color"],
                        size=cat_data["size"],
                        line=dict(width=1.5, color="#ffffff")
                    ),
                    text=[str(n) for n in cat_data["nodes"]],
                    textposition="top center",
                    hovertext=cat_data["text"],
                    hoverinfo="text"
                ))

        fig = go.Figure(
            data=edge_traces + node_traces,
            layout=go.Layout(
                title=dict(text=title, font=dict(size=18, color="#ecf0f1")),
                showlegend=True,
                hovermode="closest",
                paper_bgcolor="#1a1c23",
                plot_bgcolor="#1a1c23",
                margin=dict(b=20, l=10, r=10, t=50),
                xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                yaxis=dict(showgrid=False, zeroline=False, showticklabels=False)
            )
        )
        return fig

    @classmethod
    def create_plotly_sunburst(cls, meta_nodes: List[Dict[str, Any]]) -> go.Figure:
        """
        Generates a hierarchical Sunburst diagram showing Pathways / GO Modules
        and their constituent member protein targets.
        """
        ids = ["All Pathways"]
        labels = ["All Target Pathways"]
        parents = [""]
        values = [sum(m["member_count"] for m in meta_nodes)]
        colors = ["#2c3e50"]

        for m in meta_nodes:
            mn_id = m["meta_node_id"]
            ids.append(mn_id)
            labels.append(f"{m['short_label']} ({m['member_count']})")
            parents.append("All Pathways")
            values.append(m["member_count"])
            colors.append(m["color"])

            for g in m["members"]:
                g_id = f"{mn_id}_{g}"
                ids.append(g_id)
                labels.append(g)
                parents.append(mn_id)
                values.append(1)
                colors.append(m["color"])

        fig = go.Figure(
            go.Sunburst(
                ids=ids,
                labels=labels,
                parents=parents,
                values=values,
                branchvalues="total",
                marker=dict(colors=colors)
            )
        )
        fig.update_layout(
            title="Gene Ontology & Signaling Pathway Hierarchy (Sunburst)",
            paper_bgcolor="#1a1c23",
            font_color="#ecf0f1",
            margin=dict(t=40, l=10, r=10, b=10)
        )
        return fig

    @classmethod
    def create_network_analyzer_figures(cls, analyzer_data: Dict[str, Any]) -> Dict[str, go.Figure]:
        """
        Generates Plotly figures for basic network statistics:
        1. Node Degree Distribution
        2. Shortest Path Length Distribution
        3. Clustering Coefficient vs Degree C(k)
        """
        figs = {}

        # 1. Degree Distribution
        deg_dist = analyzer_data.get("degree_distribution", [])
        if deg_dist:
            k_vals = [d["Degree"] for d in deg_dist]
            counts = [d["Count"] for d in deg_dist]
            fig_deg = go.Figure(data=[
                go.Bar(
                    x=k_vals, y=counts,
                    marker=dict(color="#3498db", line=dict(color="#2980b9", width=1.5)),
                    hovertemplate="Degree: %{x}<br>Node Count: %{y}<extra></extra>"
                )
            ])
            fig_deg.update_layout(
                title="Node Degree Distribution P(k)",
                xaxis_title="Degree (k)",
                yaxis_title="Node Count",
                paper_bgcolor="#1a1c23",
                plot_bgcolor="#1a1c23",
                font_color="#ecf0f1"
            )
            figs["degree_distribution"] = fig_deg

        # 2. Shortest Path Length Distribution
        path_dist = analyzer_data.get("shortest_path_distribution", [])
        if path_dist:
            p_lens = [d["Shortest_Path_Length"] for d in path_dist]
            p_counts = [d["Pair_Count"] for d in path_dist]
            fig_path = go.Figure(data=[
                go.Bar(
                    x=p_lens, y=p_counts,
                    marker=dict(color="#2ecc71", line=dict(color="#27ae60", width=1.5)),
                    hovertemplate="Shortest Path Length: %{x}<br>Pairs: %{y}<extra></extra>"
                )
            ])
            fig_path.update_layout(
                title="Shortest Path Length Distribution",
                xaxis_title="Path Length (hops)",
                yaxis_title="Number of Node Pairs",
                paper_bgcolor="#1a1c23",
                plot_bgcolor="#1a1c23",
                font_color="#ecf0f1"
            )
            figs["shortest_paths"] = fig_path

        # 3. Clustering Coefficient vs Degree
        clust_dist = analyzer_data.get("clustering_by_degree", [])
        if clust_dist:
            c_degs = [d["Degree"] for d in clust_dist]
            c_vals = [d["Avg_Clustering_Coefficient"] for d in clust_dist]
            fig_clust = go.Figure(data=[
                go.Scatter(
                    x=c_degs, y=c_vals,
                    mode="lines+markers",
                    marker=dict(size=8, color="#e74c3c"),
                    line=dict(color="#e74c3c", width=2),
                    hovertemplate="Degree: %{x}<br>Avg Clustering: %{y:.3f}<extra></extra>"
                )
            ])
            fig_clust.update_layout(
                title="Clustering Coefficient vs. Degree C(k)",
                xaxis_title="Degree (k)",
                yaxis_title="Average Clustering Coefficient",
                paper_bgcolor="#1a1c23",
                plot_bgcolor="#1a1c23",
                font_color="#ecf0f1"
            )
            figs["clustering_vs_degree"] = fig_clust

        return figs

    @classmethod
    def create_cytohubba_chart(cls, cytohubba_df, top_n: int = 15) -> go.Figure:
        """
        Creates a Plotly horizontal bar chart of the top screened core therapeutic targets
        ranked by CytoHubba MCC and Consensus Rank.
        """
        df_top = cytohubba_df.head(top_n).iloc[::-1]

        fig = go.Figure(go.Bar(
            x=df_top["MCC"],
            y=df_top["Target"],
            orientation="h",
            marker=dict(
                color=df_top["MCC"],
                colorscale="Reds",
                showscale=True,
                colorbar=dict(title="MCC Score")
            ),
            text=[f"Rank #{int(r)} | Deg: {int(d)}" for r, d in zip(df_top["Consensus_Rank"], df_top["Degree"])],
            textposition="inside",
            hovertemplate="<b>Target: %{y}</b><br>MCC Score: %{x}<br>Consensus Rank: %{text}<extra></extra>"
        ))

        fig.update_layout(
            title=f"Top {top_n} Core Therapeutic Targets Screened by CytoHubba (MCC)",
            xaxis_title="Maximal Clique Centrality (MCC) Score",
            yaxis_title="Target Gene",
            paper_bgcolor="#1a1c23",
            plot_bgcolor="#1a1c23",
            font_color="#ecf0f1",
            margin=dict(l=80, r=20, t=50, b=40)
        )
        return fig

    # -------------------------------------------------------------------------
    # Target Intersections, D-C-T-D / PPI Networks & Pathway Enrichment
    # -------------------------------------------------------------------------
    @classmethod
    def create_venn_figure(cls, sets_dict: Dict[str, Set[str]], title: str = "Common Targets Venn Diagram") -> go.Figure:
        from network_pharma_plots import TargetIntersectionEngine
        return TargetIntersectionEngine.plot_venn_plotly(sets_dict, title=title)

    @classmethod
    def create_upset_figure(cls, sets_dict: Dict[str, Set[str]], title: str = "Target Intersection UpSet Plot") -> go.Figure:
        from network_pharma_plots import TargetIntersectionEngine
        return TargetIntersectionEngine.plot_upset_plotly(sets_dict, title=title)

    @classmethod
    def create_dctd_network_figure(cls, G: nx.DiGraph, layout: str = "multipartite", title: str = "Drug–Compound–Target–Disease Network") -> go.Figure:
        from network_pharma_plots import InteractionTopologyEngine
        return InteractionTopologyEngine.plot_dctd_plotly(G, layout=layout, title=title)

    @classmethod
    def create_ppi_network_figure(cls, G: nx.Graph, layout: str = "force", title: str = "Protein-Protein Interaction Network") -> go.Figure:
        from network_pharma_plots import InteractionTopologyEngine
        return InteractionTopologyEngine.plot_ppi_plotly(G, layout=layout, title=title)

    @classmethod
    def create_pathway_bubble_figure(cls, enrichment_df: pd.DataFrame, top_n: int = 15, x_metric: str = "Gene_Ratio", title: str = "Pathway Enrichment Bubble Plot") -> go.Figure:
        from network_pharma_plots import PathwayEnrichmentEngine
        return PathwayEnrichmentEngine.plot_bubble_plotly(enrichment_df, top_n=top_n, x_metric=x_metric, title=title)

    @classmethod
    def create_pathway_bar_figure(cls, enrichment_df: pd.DataFrame, top_n: int = 15, sort_by: str = "-log10(p_value)", title: str = "Top Enriched Pathways Bar Chart") -> go.Figure:
        from network_pharma_plots import PathwayEnrichmentEngine
        return PathwayEnrichmentEngine.plot_bar_plotly(enrichment_df, top_n=top_n, sort_by=sort_by, title=title)

    @classmethod
    def create_pathway_chord_figure(cls, enrichment_df: pd.DataFrame, target_records: List[Dict[str, Any]], top_pathways: int = 6, title: str = "Target – Pathway Chord Diagram") -> go.Figure:
        from network_pharma_plots import PathwayEnrichmentEngine
        return PathwayEnrichmentEngine.plot_chord_plotly(enrichment_df, target_records, top_pathways=top_pathways, title=title)

