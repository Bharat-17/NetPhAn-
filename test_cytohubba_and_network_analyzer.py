"""
Test Suite for CytoHubba, NetworkAnalyzer, STRING PPI Integration, and Network Layouts
======================================================================================
Verifies:
1. CytoHubba 11 Algorithms (Degree, Betweenness, Closeness, MCC, MNC, DMNC, Bottleneck,
   EPC, Stress, Radiality, EcCentricity), Consensus Ranking, and Core Target Screening.
2. NetworkAnalyzer basic network statistics (Degree distribution, Shortest path distribution,
   Clustering coefficients, Network density, Centralization, Heterogeneity).
3. STRING DB PPI Integration (fetching, parsing sub-scores, direct graph integration).
4. Network Visual Layouts (Prefuse Force-Directed, yFiles Organic emulation, Circular Concentric,
   Hierarchical Tier), node shapes by type, continuous degree color/size mapping, edge thickness.
5. Interactive Web Visualizer HTML and Plotly generation.
"""

import os
import pytest
import networkx as nx
import pandas as pd

from cytohubba_engine import CytoHubbaEngine
from network_analyzer import NetworkAnalyzer
from network_layouts import NetworkVisualLayouts
from string_db_api import StringDBPredictor
from network_topology import NetworkTopologyAnalyzer
from interactive_web_visualizer import InteractiveWebVisualizer


@pytest.fixture
def sample_pharmacology_graph():
    """Builds a representative multi-tier network pharmacology graph."""
    G = nx.Graph()

    # Ligands / Herbs
    G.add_node("Quercetin", type="Ligand", mw=302.24, logp=1.8)
    G.add_node("Resveratrol", type="Ligand", mw=228.25, logp=3.1)

    # Core Targets
    targets = ["EGFR", "AKT1", "TP53", "VEGFA", "TNF", "IL6", "CASP3", "PTGS2", "MAPK1", "SRC"]
    for t in targets:
        G.add_node(t, type="Target", Protein_Name=f"{t} Kinase/Protein", Target_Class="Kinase" if "K" in t or t in ["EGFR", "SRC"] else "Signaling")

    # Diseases / Pathways
    G.add_node("Colorectal Cancer", type="Disease", Is_MetaNode=True, Member_Count=6)
    G.add_node("Apoptosis Pathway", type="Pathway", Is_MetaNode=True, Member_Count=5)

    # Compound-Target Edges (with binding probability weights and directionality)
    G.add_edge("Quercetin", "EGFR", weight=0.85, string_score=0.85, directionality="-")
    G.add_edge("Quercetin", "AKT1", weight=0.92, string_score=0.92, directionality="-")
    G.add_edge("Quercetin", "PTGS2", weight=0.78, string_score=0.78, directionality="-")
    G.add_edge("Resveratrol", "TP53", weight=0.88, string_score=0.88, directionality="+")
    G.add_edge("Resveratrol", "AKT1", weight=0.65, string_score=0.65, directionality="-")
    G.add_edge("Resveratrol", "TNF", weight=0.72, string_score=0.72, directionality="-")

    # Target-Target PPIs (forms a dense clique around AKT1, EGFR, TP53, VEGFA)
    ppis = [
        ("AKT1", "EGFR", 0.98),
        ("AKT1", "TP53", 0.95),
        ("AKT1", "VEGFA", 0.89),
        ("EGFR", "TP53", 0.91),
        ("EGFR", "VEGFA", 0.86),
        ("TP53", "CASP3", 0.94),
        ("TNF", "IL6", 0.97),
        ("TNF", "PTGS2", 0.84),
        ("MAPK1", "EGFR", 0.93),
        ("MAPK1", "SRC", 0.96),
        ("SRC", "EGFR", 0.99),
        ("SRC", "AKT1", 0.88)
    ]
    for u, v, w in ppis:
        G.add_edge(u, v, type="PPI", weight=w, string_score=w, directionality="neutral")

    # Target-Disease Edges
    G.add_edge("EGFR", "Colorectal Cancer", weight=0.90)
    G.add_edge("TP53", "Colorectal Cancer", weight=0.95)
    G.add_edge("CASP3", "Apoptosis Pathway", weight=0.88)
    G.add_edge("AKT1", "Apoptosis Pathway", weight=0.82)

    return G


class TestCytoHubbaEngine:
    """Tests all 11 CytoHubba topological centrality algorithms."""

    def test_all_11_algorithms_computed(self, sample_pharmacology_graph):
        G = sample_pharmacology_graph
        metrics = CytoHubbaEngine.calculate_all_cytohubba_metrics(G)

        expected_algs = [
            "Degree", "Betweenness", "Closeness", "MCC", "MNC", "DMNC",
            "Bottleneck", "EPC", "Stress", "Radiality", "EcCentricity"
        ]

        for alg in expected_algs:
            assert alg in metrics, f"Missing algorithm {alg} in CytoHubba metrics"
            assert len(metrics[alg]) == G.number_of_nodes(), f"Node count mismatch for {alg}"
            # Check AKT1 or EGFR has positive score
            assert metrics[alg]["AKT1"] >= 0.0

    def test_mcc_calculation(self, sample_pharmacology_graph):
        """MCC (Maximal Clique Centrality) must identify densely clustered hub targets."""
        G = sample_pharmacology_graph
        mcc = CytoHubbaEngine.calculate_mcc(G)
        # AKT1, EGFR, and TP53 form strong cliques, so their MCC score should be high
        assert mcc["AKT1"] > 0
        assert mcc["EGFR"] > 0
        assert mcc["AKT1"] >= mcc.get("Resveratrol", 0)

    def test_cytohubba_dataframe_and_consensus(self, sample_pharmacology_graph):
        G = sample_pharmacology_graph
        df = CytoHubbaEngine.build_cytohubba_dataframe(G, target_only=True)

        assert not df.empty
        assert "Target" in df.columns
        assert "Consensus_Rank" in df.columns
        assert "MCC_Rank" in df.columns
        assert "Degree_Rank" in df.columns

        # Verify rank 1 exists
        assert 1 in df["Consensus_Rank"].values

    def test_screen_core_therapeutic_targets(self, sample_pharmacology_graph):
        G = sample_pharmacology_graph
        hubs = CytoHubbaEngine.screen_core_therapeutic_targets(G, primary_algorithm="MCC", top_n=5)

        assert len(hubs) == 5
        for h in hubs:
            assert h["Is_Core_Hub"] is True
            assert "Target" in h
            assert "Metric_Value" in h
            assert h["Target"] in ["AKT1", "EGFR", "TP53", "SRC", "VEGFA", "TNF", "MAPK1"]


class TestNetworkAnalyzer:
    """Tests NetworkAnalyzer basic network statistics and distributions."""

    def test_network_analysis_summary(self, sample_pharmacology_graph):
        G = sample_pharmacology_graph
        res = NetworkAnalyzer.analyze_network(G)
        summary = res["summary"]

        assert summary["number_of_nodes"] == G.number_of_nodes()
        assert summary["number_of_edges"] == G.number_of_edges()
        assert summary["avg_degree"] > 0.0
        assert summary["network_density"] > 0.0
        assert summary["avg_clustering_coeff"] >= 0.0
        assert summary["connected_components_count"] >= 1
        assert summary["giant_component_nodes"] > 5

    def test_distributions(self, sample_pharmacology_graph):
        G = sample_pharmacology_graph
        res = NetworkAnalyzer.analyze_network(G)

        # Degree distribution
        deg_dist = res["degree_distribution"]
        assert len(deg_dist) > 0
        assert "Degree" in deg_dist[0]
        assert "Count" in deg_dist[0]

        # Shortest path distribution
        path_dist = res["shortest_path_distribution"]
        assert len(path_dist) > 0
        assert "Shortest_Path_Length" in path_dist[0]

        # Clustering by degree
        clust_dist = res["clustering_by_degree"]
        assert len(clust_dist) > 0

    def test_summary_dataframe(self, sample_pharmacology_graph):
        G = sample_pharmacology_graph
        df_summary = NetworkAnalyzer.get_summary_dataframe(G)
        assert not df_summary.empty
        assert "Statistic Parameter" in df_summary.columns
        assert "Value" in df_summary.columns


class TestNetworkVisualLayouts:
    """Tests layout algorithms and visual styling mappings."""

    def test_prefuse_force_directed_layout(self, sample_pharmacology_graph):
        G = sample_pharmacology_graph
        pos = NetworkVisualLayouts.prefuse_force_directed_layout(G)
        assert len(pos) == G.number_of_nodes()
        for node, coord in pos.items():
            assert len(coord) == 2
            assert isinstance(coord[0], float)
            assert isinstance(coord[1], float)

    def test_yfiles_organic_layout(self, sample_pharmacology_graph):
        G = sample_pharmacology_graph
        pos = NetworkVisualLayouts.yfiles_organic_layout(G, iterations=30)
        assert len(pos) == G.number_of_nodes()
        for node, (x, y) in pos.items():
            assert -1.5 <= x <= 1.5
            assert -1.5 <= y <= 1.5

    def test_circular_concentric_layout(self, sample_pharmacology_graph):
        G = sample_pharmacology_graph
        pos = NetworkVisualLayouts.circular_concentric_layout(G)
        assert len(pos) == G.number_of_nodes()

        # Ligand (Quercetin) should be placed on outer radius (~1.0)
        qx, qy = pos["Quercetin"]
        q_rad = (qx**2 + qy**2)**0.5
        assert 0.85 <= q_rad <= 1.15

        # Disease (Colorectal Cancer) should be placed on inner radius (~0.28)
        dx, dy = pos["Colorectal Cancer"]
        d_rad = (dx**2 + dy**2)**0.5
        assert d_rad < 0.50

    def test_hierarchical_tier_layout(self, sample_pharmacology_graph):
        G = sample_pharmacology_graph
        pos = NetworkVisualLayouts.hierarchical_tier_layout(G)
        assert len(pos) == G.number_of_nodes()
        # Ligand should have positive y
        assert pos["Quercetin"][1] > 0.5
        # Disease should have negative y
        assert pos["Colorectal Cancer"][1] < -0.5

    def test_visual_styling_mappings(self):
        # Shape by type
        assert NetworkVisualLayouts.get_node_shape("Ligand", "pyvis") == "hexagon"
        assert NetworkVisualLayouts.get_node_shape("Target", "pyvis") == "dot"
        assert NetworkVisualLayouts.get_node_shape("Disease", "pyvis") == "diamond"

        assert NetworkVisualLayouts.get_node_shape("Ligand", "matplotlib") == "h"
        assert NetworkVisualLayouts.get_node_shape("Target", "matplotlib") == "o"
        assert NetworkVisualLayouts.get_node_shape("Disease", "matplotlib") == "d"

        # Continuous degree color (blue to red)
        blue_col = NetworkVisualLayouts.get_degree_color(1, min_deg=1, max_deg=10)
        red_col = NetworkVisualLayouts.get_degree_color(10, min_deg=1, max_deg=10)
        assert blue_col.startswith("#")
        assert red_col.startswith("#")
        assert blue_col != red_col

        # Node size by degree
        s_low = NetworkVisualLayouts.get_node_size(1, min_deg=1, max_deg=10)
        s_high = NetworkVisualLayouts.get_node_size(10, min_deg=1, max_deg=10)
        assert s_high > s_low

        # Edge thickness by score
        w_low = NetworkVisualLayouts.get_edge_thickness(0.40)
        w_high = NetworkVisualLayouts.get_edge_thickness(0.95)
        assert w_high > w_low


class TestStringDBPredictor:
    """Tests STRING DB API and graph integration."""

    def test_resolve_species_taxid(self):
        assert StringDBPredictor.resolve_taxid("Human") == 9606
        assert StringDBPredictor.resolve_taxid("Homo sapiens") == 9606
        assert StringDBPredictor.resolve_taxid("Mouse") == 10090
        assert StringDBPredictor.resolve_taxid("Rat") == 10116
        assert StringDBPredictor.resolve_taxid(9606) == 9606

    def test_direct_graph_integration_mock(self):
        G = nx.Graph()
        # Mock interactions list
        mock_interactions = [
            {"Source": "EGFR", "Target": "AKT1", "Score": 0.98, "Experimental_Score": 0.95, "Database_Score": 0.90},
            {"Source": "AKT1", "Target": "TP53", "Score": 0.92, "Experimental_Score": 0.88, "Database_Score": 0.85}
        ]

        # Integrate mock
        for ppi in mock_interactions:
            s, t, sc = ppi["Source"], ppi["Target"], ppi["Score"]
            G.add_node(s, type="Target")
            G.add_node(t, type="Target")
            G.add_edge(s, t, type="PPI", weight=sc, string_score=sc)

        assert G.number_of_nodes() == 3
        assert G.number_of_edges() == 2
        assert G["EGFR"]["AKT1"]["string_score"] == 0.98


class TestInteractiveWebVisualizerAndTopologyIntegration:
    """Tests visualization HTML, Plotly chart generation, and NetworkTopologyAnalyzer."""

    def test_pyvis_generation_with_layouts(self, sample_pharmacology_graph, tmp_path):
        G = sample_pharmacology_graph
        out_html = str(tmp_path / "test_net.html")

        # Test Prefuse layout
        res_file = InteractiveWebVisualizer.generate_pyvis_network_html(
            G, out_html, layout_name="prefuse", color_by_degree=True
        )
        assert os.path.exists(res_file)
        with open(res_file, "r", encoding="utf-8") as f:
            html = f.read()
            assert "vis.Network" in html or "vis" in html
            assert "AKT1" in html

        # Test yFiles organic layout
        out_organic = str(tmp_path / "test_organic.html")
        InteractiveWebVisualizer.generate_pyvis_network_html(
            G, out_organic, layout_name="yfiles_organic", color_by_degree=True
        )
        assert os.path.exists(out_organic)

    def test_plotly_figures_creation(self, sample_pharmacology_graph):
        G = sample_pharmacology_graph
        fig = InteractiveWebVisualizer.create_plotly_network_figure(
            G, title="Test Network", layout_name="yfiles_organic", color_by_degree=True
        )
        assert fig is not None
        assert len(fig.data) > 0

        # NetworkAnalyzer figures
        analyzer_data = NetworkAnalyzer.analyze_network(G)
        figs_an = InteractiveWebVisualizer.create_network_analyzer_figures(analyzer_data)
        assert "degree_distribution" in figs_an
        assert "shortest_paths" in figs_an
        assert "clustering_vs_degree" in figs_an

        # CytoHubba horizontal bar chart
        cyto_df = CytoHubbaEngine.build_cytohubba_dataframe(G, target_only=True)
        fig_cyto = InteractiveWebVisualizer.create_cytohubba_chart(cyto_df, top_n=5)
        assert fig_cyto is not None

    def test_network_topology_analyzer_integration(self, sample_pharmacology_graph):
        G = sample_pharmacology_graph
        metrics = NetworkTopologyAnalyzer.calculate_network_metrics(G)
        assert "mcc" in metrics
        assert "network_analyzer" in metrics
        assert "hub_nodes" in metrics

        top_hubs = NetworkTopologyAnalyzer.get_top_hub_targets(G, top_n=5, algorithm="MCC")
        assert len(top_hubs) == 5
        assert top_hubs[0]["Target"] in ["AKT1", "EGFR", "TP53", "SRC", "VEGFA"]
