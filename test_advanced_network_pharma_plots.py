"""
Unit Test Suite: Advanced Network Pharmacology Visualizations
=============================================================
Tests:
1. TargetIntersectionEngine (Venn Diagrams & UpSet Plots)
2. InteractionTopologyEngine (D-C-T-D & PPI Networks)
3. PathwayEnrichmentEngine (Bubble, Bar & Chord Plots)
4. InteractiveWebVisualizer Wrappers
"""

import os
import unittest
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import plotly.graph_objects as go

from network_pharma_plots import (
    TargetIntersectionEngine,
    InteractionTopologyEngine,
    PathwayEnrichmentEngine
)
from interactive_web_visualizer import InteractiveWebVisualizer


class TestAdvancedNetworkPharmaPlots(unittest.TestCase):

    def setUp(self):
        # Synthetic benchmark dataset
        self.sample_records = [
            {"Ligand": "Quercetin", "Gene_Symbol": "PTGS2", "Protein_Name": "Prostaglandin G/H synthase 2", "Target_Class": "Enzyme", "Probability_Score": 0.88, "Directionality": "Inhibition (-)", "Directionality_Sign": "-", "Associated_Disease": "Rheumatoid Arthritis", "GDA_Score": 0.84},
            {"Ligand": "Quercetin", "Gene_Symbol": "EGFR", "Protein_Name": "Epidermal growth factor receptor", "Target_Class": "Kinase", "Probability_Score": 0.82, "Directionality": "Inhibition (-)", "Directionality_Sign": "-", "Associated_Disease": "Colorectal Neoplasms", "GDA_Score": 0.87},
            {"Ligand": "Quercetin", "Gene_Symbol": "AKT1", "Protein_Name": "RAC-alpha serine/threonine-protein kinase", "Target_Class": "Kinase", "Probability_Score": 0.79, "Directionality": "Inhibition (-)", "Directionality_Sign": "-", "Associated_Disease": "Colorectal Neoplasms", "GDA_Score": 0.88},
            {"Ligand": "Quercetin", "Gene_Symbol": "TNF", "Protein_Name": "Tumor necrosis factor", "Target_Class": "Cytokine", "Probability_Score": 0.75, "Directionality": "Inhibition (-)", "Directionality_Sign": "-", "Associated_Disease": "Rheumatoid Arthritis", "GDA_Score": 0.94},
            {"Ligand": "Resveratrol", "Gene_Symbol": "PTGS2", "Protein_Name": "Prostaglandin G/H synthase 2", "Target_Class": "Enzyme", "Probability_Score": 0.85, "Directionality": "Inhibition (-)", "Directionality_Sign": "-", "Associated_Disease": "Rheumatoid Arthritis", "GDA_Score": 0.84},
            {"Ligand": "Resveratrol", "Gene_Symbol": "AKT1", "Protein_Name": "RAC-alpha serine/threonine-protein kinase", "Target_Class": "Kinase", "Probability_Score": 0.81, "Directionality": "Activation (+)", "Directionality_Sign": "+", "Associated_Disease": "Colorectal Neoplasms", "GDA_Score": 0.88},
            {"Ligand": "Resveratrol", "Gene_Symbol": "SIRT1", "Protein_Name": "NAD-dependent protein deacetylase sirtuin-1", "Target_Class": "Enzyme", "Probability_Score": 0.92, "Directionality": "Activation (+)", "Directionality_Sign": "+", "Associated_Disease": "Type 2 Diabetes Mellitus", "GDA_Score": 0.80},
            {"Ligand": "Curcumin", "Gene_Symbol": "PTGS2", "Protein_Name": "Prostaglandin G/H synthase 2", "Target_Class": "Enzyme", "Probability_Score": 0.90, "Directionality": "Inhibition (-)", "Directionality_Sign": "-", "Associated_Disease": "Rheumatoid Arthritis", "GDA_Score": 0.84},
            {"Ligand": "Curcumin", "Gene_Symbol": "TNF", "Protein_Name": "Tumor necrosis factor", "Target_Class": "Cytokine", "Probability_Score": 0.86, "Directionality": "Inhibition (-)", "Directionality_Sign": "-", "Associated_Disease": "Rheumatoid Arthritis", "GDA_Score": 0.94},
            {"Ligand": "Curcumin", "Gene_Symbol": "NFKB1", "Protein_Name": "Nuclear factor NF-kappa-B p105 subunit", "Target_Class": "Transcription Factor", "Probability_Score": 0.83, "Directionality": "Inhibition (-)", "Directionality_Sign": "-", "Associated_Disease": "Rheumatoid Arthritis", "GDA_Score": 0.78},
            {"Ligand": "Curcumin", "Gene_Symbol": "MAPK1", "Protein_Name": "Mitogen-activated protein kinase 1", "Target_Class": "Kinase", "Probability_Score": 0.78, "Directionality": "Inhibition (-)", "Directionality_Sign": "-", "Associated_Disease": "Osteoarthritis", "GDA_Score": 0.75}
        ]

    # --- 1. TARGET INTERSECTION TESTS ---
    def test_target_intersection_extraction_and_stats(self):
        sets_dict = TargetIntersectionEngine.extract_sets_from_records(
            self.sample_records,
            group_by="Ligand",
            include_disease=True,
            selected_disease="Rheumatoid Arthritis"
        )
        self.assertIn("Quercetin", sets_dict)
        self.assertIn("Resveratrol", sets_dict)
        self.assertIn("Curcumin", sets_dict)
        self.assertTrue(any("Disease" in k for k in sets_dict.keys()))

        stats_data = TargetIntersectionEngine.compute_intersections(sets_dict)
        self.assertGreater(stats_data["total_unique_genes"], 0)
        self.assertIn("pairwise_intersections", stats_data)
        # PTGS2 should be common between Quercetin, Resveratrol, and Curcumin
        self.assertIn("PTGS2", sets_dict["Quercetin"])
        self.assertIn("PTGS2", sets_dict["Resveratrol"])
        self.assertIn("PTGS2", sets_dict["Curcumin"])

    def test_venn_and_upset_generation(self):
        sets_dict = TargetIntersectionEngine.extract_sets_from_records(
            self.sample_records,
            group_by="Ligand",
            include_disease=False
        )
        # Test Matplotlib Venn
        fig_v = TargetIntersectionEngine.plot_venn_matplotlib(sets_dict)
        self.assertIsInstance(fig_v, plt.Figure)
        plt.close(fig_v)

        # Test Plotly Venn
        fig_pv = TargetIntersectionEngine.plot_venn_plotly(sets_dict)
        self.assertIsInstance(fig_pv, go.Figure)

        # Test Matplotlib UpSet
        fig_u = TargetIntersectionEngine.plot_upset_matplotlib(sets_dict)
        self.assertIsInstance(fig_u, plt.Figure)
        plt.close(fig_u)

        # Test Plotly UpSet
        fig_pu = TargetIntersectionEngine.plot_upset_plotly(sets_dict)
        self.assertIsInstance(fig_pu, go.Figure)

    # --- 2. INTERACTION & TOPOLOGY NETWORK TESTS ---
    def test_dctd_network_construction_and_layouts(self):
        G_dctd = InteractionTopologyEngine.build_dctd_network(self.sample_records, default_herb="TCM Formulation")
        self.assertGreater(G_dctd.number_of_nodes(), 0)
        self.assertGreater(G_dctd.number_of_edges(), 0)

        # Check node types
        types = set(d.get("type") for _, d in G_dctd.nodes(data=True))
        self.assertIn("Herb", types)
        self.assertIn("Compound", types)
        self.assertIn("Target", types)
        self.assertIn("Disease", types)

        # Test Layouts
        pos_multi = InteractionTopologyEngine.layout_dctd_multipartite(G_dctd)
        self.assertEqual(len(pos_multi), G_dctd.number_of_nodes())

        pos_circ = InteractionTopologyEngine.layout_dctd_circular(G_dctd)
        self.assertEqual(len(pos_circ), G_dctd.number_of_nodes())

        # Test Figures
        fig_mpl = InteractionTopologyEngine.plot_dctd_matplotlib(G_dctd, layout="multipartite")
        self.assertIsInstance(fig_mpl, plt.Figure)
        plt.close(fig_mpl)

        fig_plotly = InteractionTopologyEngine.plot_dctd_plotly(G_dctd, layout="circular")
        self.assertIsInstance(fig_plotly, go.Figure)

    def test_ppi_network_and_hub_screening(self):
        target_genes = ["PTGS2", "EGFR", "AKT1", "TNF", "NFKB1", "MAPK1"]
        G_ppi = InteractionTopologyEngine.build_ppi_network(target_genes, string_score=400)
        self.assertGreaterEqual(G_ppi.number_of_nodes(), 4)

        # Verify topological metrics were assigned
        for n, d in G_ppi.nodes(data=True):
            self.assertIn("degree", d)
            self.assertIn("betweenness", d)

        fig_mpl = InteractionTopologyEngine.plot_ppi_matplotlib(G_ppi, layout="force")
        self.assertIsInstance(fig_mpl, plt.Figure)
        plt.close(fig_mpl)

        fig_plotly = InteractionTopologyEngine.plot_ppi_plotly(G_ppi, layout="circular")
        self.assertIsInstance(fig_plotly, go.Figure)

    # --- 3. PATHWAY ENRICHMENT TESTS ---
    def test_pathway_enrichment_calculations(self):
        target_genes = ["PTGS2", "EGFR", "AKT1", "TNF", "NFKB1", "MAPK1", "MAPK3", "CASP3"]
        df_enrich = PathwayEnrichmentEngine.perform_enrichment(target_genes)
        self.assertFalse(df_enrich.empty)

        # Verify standard statistical columns
        expected_cols = ["Pathway_ID", "Pathway_Name", "Gene_Count", "Gene_Ratio", "Enrichment_Factor", "p_value", "FDR", "-log10(p_value)"]
        for col in expected_cols:
            self.assertIn(col, df_enrich.columns)

        # Check p-value ordering and FDR bound
        self.assertTrue((df_enrich["p_value"] >= 0.0).all() and (df_enrich["p_value"] <= 1.0).all())
        self.assertTrue((df_enrich["FDR"] >= 0.0).all() and (df_enrich["FDR"] <= 1.0).all())

    def test_pathway_enrichment_plots(self):
        target_genes = ["PTGS2", "EGFR", "AKT1", "TNF", "NFKB1", "MAPK1", "MAPK3", "CASP3"]
        df_enrich = PathwayEnrichmentEngine.perform_enrichment(target_genes)

        # Bubble Plots
        fig_b_mpl = PathwayEnrichmentEngine.plot_bubble_matplotlib(df_enrich)
        self.assertIsInstance(fig_b_mpl, plt.Figure)
        plt.close(fig_b_mpl)

        fig_b_plotly = PathwayEnrichmentEngine.plot_bubble_plotly(df_enrich)
        self.assertIsInstance(fig_b_plotly, go.Figure)

        # Bar Charts
        fig_bar_mpl = PathwayEnrichmentEngine.plot_bar_matplotlib(df_enrich)
        self.assertIsInstance(fig_bar_mpl, plt.Figure)
        plt.close(fig_bar_mpl)

        fig_bar_plotly = PathwayEnrichmentEngine.plot_bar_plotly(df_enrich)
        self.assertIsInstance(fig_bar_plotly, go.Figure)

        # Chord Diagrams
        fig_chord_mpl = PathwayEnrichmentEngine.plot_chord_matplotlib(df_enrich, self.sample_records)
        self.assertIsInstance(fig_chord_mpl, plt.Figure)
        plt.close(fig_chord_mpl)

        fig_chord_plotly = PathwayEnrichmentEngine.plot_chord_plotly(df_enrich, self.sample_records)
        self.assertIsInstance(fig_chord_plotly, go.Figure)

    # --- 4. INTERACTIVE WEB VISUALIZER WRAPPERS ---
    def test_interactive_web_visualizer_convenience_methods(self):
        sets_dict = TargetIntersectionEngine.extract_sets_from_records(self.sample_records, include_disease=False)
        fig_v = InteractiveWebVisualizer.create_venn_figure(sets_dict)
        self.assertIsInstance(fig_v, go.Figure)

        fig_u = InteractiveWebVisualizer.create_upset_figure(sets_dict)
        self.assertIsInstance(fig_u, go.Figure)

        G_dctd = InteractionTopologyEngine.build_dctd_network(self.sample_records)
        fig_d = InteractiveWebVisualizer.create_dctd_network_figure(G_dctd)
        self.assertIsInstance(fig_d, go.Figure)

        G_ppi = InteractionTopologyEngine.build_ppi_network(["EGFR", "AKT1", "PTGS2"])
        fig_p = InteractiveWebVisualizer.create_ppi_network_figure(G_ppi)
        self.assertIsInstance(fig_p, go.Figure)


if __name__ == "__main__":
    unittest.main()
