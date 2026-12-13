"""
Test Suite: NetPhAn Platform Results Save Verification
Tests the centralized save_all_results_to_platform_results method,
verifying that all Excel sheets, CSVs, Cytoscape files, 600 DPI publication plots,
audit text reports, and HTML summaries are generated and saved into Platform_Results.
"""

import os
import sys
import unittest
import networkx as nx
import pandas as pd
from PIL import Image

os.environ["MPLCONFIGDIR"] = os.path.abspath(".matplotlib_cache")

# Import engines
from network_pharmacology_platform import ModernNetworkPharmacology


class TestSaveAllPlatformResults(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.results_dir = os.path.abspath("Platform_Results")
        os.makedirs(cls.results_dir, exist_ok=True)

        # Create dummy app-like object with necessary attributes without launching Tk
        class HeadlessPlatform:
            def __init__(self, res_dir):
                self.df = None
                self.input_folder = os.path.dirname(res_dir)
                self.G = nx.Graph()
                self.raw_target_records = []
                self.admet_records = []
                self.ai_embedding_records = []
                self.meta_nodes = []
                self.quality_audit = {}
                self.summary_rows = []
                self.species_var = type("Var", (), {"get": lambda s: "Homo sapiens (Human)"})()
                self.ai_model_var = type("Var", (), {"get": lambda s: "ChemBERTa (384-D Transformer)"})()
                self.export_dpi_var = type("Var", (), {"get": lambda s: "600 DPI (Ultra-HD Publication)"})()

            def log(self, msg):
                print(f"[PlatformLog] {msg}")

            def get_export_dpi(self):
                return 600

        cls.platform = HeadlessPlatform(cls.results_dir)
        # Bind the methods from NetworkPharmacologyApp
        cls.platform.plot_cytohubba_top_hubs = ModernNetworkPharmacology.plot_cytohubba_top_hubs
        cls.platform.save_all_results_to_platform_results = ModernNetworkPharmacology.save_all_results_to_platform_results.__get__(cls.platform)
        cls.platform._write_html_summary = ModernNetworkPharmacology._write_html_summary.__get__(cls.platform)

        # Populate sample targets
        sample_targets = [
            {
                "Ligand": "Quercetin",
                "Gene_Symbol": "AKT1",
                "Protein_Name": "RAC-alpha serine/threonine-protein kinase",
                "Target_Class": "Kinase",
                "UniProt_ID": "P31749",
                "Target_ChEMBL_ID": "CHEMBL4005",
                "Species": "Homo sapiens",
                "Probability_Score": 0.942,
                "Probability_Pct": 94.2,
                "Directionality": "Inhibition (-)",
                "Directionality_Sign": "-",
                "Efficacy_Score": -0.85,
                "Agonist_Probability": 0.08,
                "Antagonist_Probability": 0.92,
                "Homolog_Gene": "AKT1",
                "Is_Scaffold_Hop": False,
                "Prediction_Mechanism": "ChEMBL Bioactivity",
                "Functional_Mechanism": "Antagonist / Inhibitor (-)",
                "Interaction_Type": "inhibits (-)",
                "Associated_Disease": "Neoplasms",
                "Disease_UMLS_ID": "C0027651",
                "GDA_Score": 0.82,
                "Unified_Lineage": "Quercetin → AKT1 → 0.9420 → Neoplasms",
                "DrugBank_Validation": "Direct Approved Target",
                "DrugBank_ID": "DB00130",
                "DrugBank_Status": "Investigational",
                "DrugBank_Drug_Count": 4,
                "DrugBank_Approved_Drugs": "Ipatasertib, Capivasertib"
            },
            {
                "Ligand": "Quercetin",
                "Gene_Symbol": "TP53",
                "Protein_Name": "Cellular tumor antigen p53",
                "Target_Class": "Transcription Factor",
                "UniProt_ID": "P04637",
                "Target_ChEMBL_ID": "CHEMBL3371",
                "Species": "Homo sapiens",
                "Probability_Score": 0.895,
                "Probability_Pct": 89.5,
                "Directionality": "Activation (+)",
                "Directionality_Sign": "+",
                "Efficacy_Score": 0.78,
                "Agonist_Probability": 0.88,
                "Antagonist_Probability": 0.12,
                "Homolog_Gene": "TP53",
                "Is_Scaffold_Hop": False,
                "Prediction_Mechanism": "Consensus ML",
                "Functional_Mechanism": "Full Agonist (+)",
                "Interaction_Type": "activates (+)",
                "Associated_Disease": "Colorectal Neoplasms",
                "Disease_UMLS_ID": "C0009402",
                "GDA_Score": 0.91,
                "Unified_Lineage": "Quercetin → TP53 → 0.8950 → Colorectal Neoplasms",
                "DrugBank_Validation": "Target Corroborated",
                "DrugBank_ID": "DB00130",
                "DrugBank_Status": "Investigational",
                "DrugBank_Drug_Count": 2,
                "DrugBank_Approved_Drugs": "Nutlin-3a"
            },
            {
                "Ligand": "Resveratrol",
                "Gene_Symbol": "SIRT1",
                "Protein_Name": "NAD-dependent protein deacetylase sirtuin-1",
                "Target_Class": "Deacetylase",
                "UniProt_ID": "Q96EB6",
                "Target_ChEMBL_ID": "CHEMBL2218",
                "Species": "Homo sapiens",
                "Probability_Score": 0.925,
                "Probability_Pct": 92.5,
                "Directionality": "Activation (+)",
                "Directionality_Sign": "+",
                "Efficacy_Score": 0.89,
                "Agonist_Probability": 0.93,
                "Antagonist_Probability": 0.07,
                "Homolog_Gene": "SIRT1",
                "Is_Scaffold_Hop": False,
                "Prediction_Mechanism": "ChEMBL Bioactivity",
                "Functional_Mechanism": "Full Agonist (+)",
                "Interaction_Type": "activates (+)",
                "Associated_Disease": "Metabolic Syndrome",
                "Disease_UMLS_ID": "C0524910",
                "GDA_Score": 0.84,
                "Unified_Lineage": "Resveratrol → SIRT1 → 0.9250 → Metabolic Syndrome"
            },
            {
                "Ligand": "Resveratrol",
                "Gene_Symbol": "AKT1",
                "Protein_Name": "RAC-alpha serine/threonine-protein kinase",
                "Target_Class": "Kinase",
                "UniProt_ID": "P31749",
                "Target_ChEMBL_ID": "CHEMBL4005",
                "Species": "Homo sapiens",
                "Probability_Score": 0.810,
                "Probability_Pct": 81.0,
                "Directionality": "Inhibition (-)",
                "Directionality_Sign": "-",
                "Efficacy_Score": -0.72,
                "Agonist_Probability": 0.15,
                "Antagonist_Probability": 0.85,
                "Homolog_Gene": "AKT1",
                "Is_Scaffold_Hop": False,
                "Prediction_Mechanism": "Fingerprint TC",
                "Functional_Mechanism": "Antagonist / Inhibitor (-)",
                "Interaction_Type": "inhibits (-)",
                "Associated_Disease": "Neoplasms",
                "Disease_UMLS_ID": "C0027651",
                "GDA_Score": 0.82,
                "Unified_Lineage": "Resveratrol → AKT1 → 0.8100 → Neoplasms"
            }
        ]

        cls.platform.raw_target_records = sample_targets

        # Graph
        cls.platform.G.add_node("Quercetin", type="Ligand", mw=302.24, logp=1.85)
        cls.platform.G.add_node("Resveratrol", type="Ligand", mw=228.24, logp=2.97)
        cls.platform.G.add_node("AKT1", type="Target", Protein_Name="AKT1", Target_Class="Kinase", Associated_Disease="Neoplasms")
        cls.platform.G.add_node("TP53", type="Target", Protein_Name="TP53", Target_Class="Transcription Factor", Associated_Disease="Colorectal Neoplasms")
        cls.platform.G.add_node("SIRT1", type="Target", Protein_Name="SIRT1", Target_Class="Deacetylase", Associated_Disease="Metabolic Syndrome")

        cls.platform.G.add_edge("Quercetin", "AKT1", type="Ligand-Target", interaction="inhibits (-)", weight=0.942, efficacy_score=-0.85)
        cls.platform.G.add_edge("Quercetin", "TP53", type="Ligand-Target", interaction="activates (+)", weight=0.895, efficacy_score=0.78)
        cls.platform.G.add_edge("Resveratrol", "SIRT1", type="Ligand-Target", interaction="activates (+)", weight=0.925, efficacy_score=0.89)
        cls.platform.G.add_edge("Resveratrol", "AKT1", type="Ligand-Target", interaction="inhibits (-)", weight=0.810, efficacy_score=-0.72)
        cls.platform.G.add_edge("AKT1", "TP53", type="PPI", interaction="pp", weight=900)
        cls.platform.G.add_edge("TP53", "SIRT1", type="PPI", interaction="pp", weight=850)

        # ADMET & AI records
        cls.platform.admet_records = [
            {"Ligand": "Quercetin", "SMILES": "O=C1C(O)=C(C2=CC(O)=C(O)C=C2)OC2=CC(O)=CC(O)=C12", "Molecular_Weight": 302.24, "LogP": 1.85, "Lipinski_Druglikeness": "Pass (0 Violations)"},
            {"Ligand": "Resveratrol", "SMILES": "OC1=CC=C(/C=C/C2=CC(O)=CC(O)=C2)C=C1", "Molecular_Weight": 228.24, "LogP": 2.97, "Lipinski_Druglikeness": "Pass (0 Violations)"}
        ]
        cls.platform.ai_embedding_records = [
            {"Ligand": "Quercetin", "AI_Architecture": "ChemBERTa-77M", "Embedding_Dimension": 384, "Scaffold_Hopping_Targets_Identified": 2},
            {"Ligand": "Resveratrol", "AI_Architecture": "ChemBERTa-77M", "Embedding_Dimension": 384, "Scaffold_Hopping_Targets_Identified": 1}
        ]

        # Meta nodes
        cls.platform.meta_nodes = [
            {
                "meta_node_id": "MN_01",
                "name": "PI3K-Akt signaling pathway",
                "go_bp": "Signal transduction",
                "go_mf": "Kinase activity",
                "member_count": 2,
                "members": ["AKT1", "TP53"],
                "top_hub": "AKT1",
                "dominant_direction": "Inhibition (-)",
                "avg_efficacy_score": -0.45,
                "activation_count": 1,
                "inhibition_count": 2
            }
        ]

        # Quality audit
        cls.platform.quality_audit = {
            "status_text": "🟢 High-Quality Gate (Publication Grade)",
            "quality_score": 92,
            "signal_to_noise_ratio": 4.5,
            "min_probability": 0.60,
            "min_string_score": 400,
            "min_efficacy_confidence": 0.55,
            "raw_targets_count": 4,
            "passed_targets_count": 4,
            "rejected_targets_prob": 0,
            "raw_nodes": 5,
            "passed_nodes": 5,
            "node_pruning_pct": 0.0,
            "raw_edges": 6,
            "passed_edges": 6,
            "edge_pruning_pct": 0.0
        }

    def test_01_save_all_results_execution(self):
        res = self.platform.save_all_results_to_platform_results(results_dir=self.results_dir, interactive=False)
        self.assertTrue(res.get("success"), "save_all_results_to_platform_results returned False")
        self.assertGreaterEqual(res.get("saved_files_count", 0), 15, "Expected at least 15 saved result files")

    def test_02_excel_workbook_sheets(self):
        excel_path = os.path.join(self.results_dir, "Network_Pharmacology_Results.xlsx")
        self.assertTrue(os.path.exists(excel_path), f"Master Excel workbook not found: {excel_path}")
        xl = pd.ExcelFile(excel_path)
        expected_sheets = [
            "Targets_Ranked", "Consolidated_Core_Targets", "Network_Topology_Centrality",
            "Network_Edges", "ADMET_Druglikeness", "AI_Structure_Embeddings",
            "Functional_Efficacy", "Hierarchical_MetaNodes", "Quality_Gatekeeper_Audit",
            "Context_Enrichment_Lineage", "Pathway_Enrichment", "DrugBank_Interactions",
            "Cross_Validation_Consensus", "CytoHubba_Rankings"
        ]
        for s in expected_sheets:
            self.assertIn(s, xl.sheet_names, f"Expected sheet '{s}' missing in Master Excel")

    def test_03_standalone_csv_tables(self):
        expected_csvs = [
            "Target_Predictions_Ranked.csv",
            "Consolidated_Core_Targets.csv",
            "Network_Topology_Metrics.csv",
            "Network_Edges.csv",
            "Network_Nodes_Attributes.csv",
            "Context_Enrichment_Lineage.csv",
            "Pathway_Enrichment_Analysis.csv",
            "Cross_Validation_Consensus.csv",
            "CytoHubba_Rankings.csv",
            "ADMET_Druglikeness.csv",
            "AI_Structure_Embeddings.csv",
            "Functional_Efficacy_Breakdown.csv",
            "Hierarchical_MetaNodes.csv",
            "DrugBank_Interactions.csv",
            "Quality_Gatekeeper_Audit.csv"
        ]
        for c in expected_csvs:
            p = os.path.join(self.results_dir, c)
            self.assertTrue(os.path.exists(p), f"Missing CSV: {c}")
            df = pd.read_csv(p)
            self.assertFalse(df.empty, f"CSV {c} is empty")

    def test_04_cytoscape_files(self):
        sif_path = os.path.join(self.results_dir, "Network_Cytoscape.sif")
        self.assertTrue(os.path.exists(sif_path), f"Missing Cytoscape SIF file: {sif_path}")
        with open(sif_path, "r", encoding="utf-8") as f:
            content = f.read()
        self.assertIn("Quercetin", content)
        self.assertIn("AKT1", content)

    def test_05_text_reports(self):
        reports = [
            "ML_Efficacy_Cross_Validation_Report.txt",
            "Quality_Gatekeeper_Audit_Report.txt",
            "Processing_Report.txt"
        ]
        for r in reports:
            p = os.path.join(self.results_dir, r)
            self.assertTrue(os.path.exists(p), f"Missing report text: {r}")
            with open(p, "r", encoding="utf-8") as f:
                c = f.read()
            self.assertGreater(len(c), 50, f"Report {r} too short")

    def test_06_600dpi_publication_plots(self):
        plots = [
            "Cross_Validation_ROC_Curve.png",
            "Cross_Validation_Metrics_Per_Fold.png",
            "Cross_Validation_Consensus_Tiers.png",
            "Cross_Validation_Channel_Heatmap.png",
            "CytoHubba_Top_Hubs.png"
        ]
        for p in plots:
            fp = os.path.join(self.results_dir, p)
            self.assertTrue(os.path.exists(fp), f"Missing publication plot: {p}")
            with Image.open(fp) as im:
                dpi = im.info.get("dpi", (0, 0))
                # Tolerant check for 600 DPI (rounded or integer)
                self.assertGreaterEqual(round(dpi[0]), 590, f"Plot {p} DPI is {dpi}, expected ~600")

    def test_07_html_summary_report(self):
        html_p = os.path.join(self.results_dir, "Summary_Report.html")
        self.assertTrue(os.path.exists(html_p), f"Missing Summary_Report.html: {html_p}")
        with open(html_p, "r", encoding="utf-8") as f:
            c = f.read()
        self.assertIn("Network_Pharmacology_Results.xlsx", c)
        self.assertIn("CytoHubba_Top_Hubs.png", c)
        self.assertIn("Network_Cytoscape.sif", c)


if __name__ == "__main__":
    unittest.main()
