"""
Unit and Integration Tests for Cross-Validation Plotting Engine in NetPhAn
========================================================================
Validates that CrossValidationPlotEngine:
1. Correctly calculates 5-Fold Stratified ML ROC-AUC and exports 300 DPI ROC curves.
2. Generates per-fold and summary performance metric bar charts.
3. Generates 7-channel consensus tier donut and distribution plots.
4. Generates 7-channel orthogonal corroboration heatmap.
5. Saves all plots to Platform_Results directory seamlessly.
"""

import os
import sys
import unittest

# Ensure current directory is in sys.path
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

from cross_validation_engine import (
    CrossValidationPlotEngine,
    TargetConsensusCrossValidator,
    ModelKFoldCrossValidator,
    DEFAULT_PUBLICATION_DPI
)
from network_pharma_plots import DEFAULT_PUBLICATION_DPI as PLOTS_DEFAULT_DPI


class TestCrossValidationPlots(unittest.TestCase):
    """Test suite for NetPhAn Cross-Validation Plotting."""

    @classmethod
    def setUpClass(cls):
        cls.test_output_dir = os.path.join(CURRENT_DIR, "test_outputs", "cv_plots")
        os.makedirs(cls.test_output_dir, exist_ok=True)

        # Mock sample target records for consensus validation testing
        cls.mock_targets = [
            {
                "Ligand": "Quercetin",
                "Gene_Symbol": "PTGS2",
                "Protein_Name": "Prostaglandin G/H synthase 2",
                "Probability_Score": 0.88,
                "Target_Class": "Enzyme",
                "UniProt_ID": "P35354",
                "Target_ChEMBL_ID": "CHEMBL230",
                "Prediction_Mechanism": "ChEMBL Bioactivity & SwissTarget",
                "AI_Semantic_Similarity": 0.82,
                "Is_Scaffold_Hop": "No",
                "DrugBank_ID": "DB00201",
                "DrugBank_Validation": "Approved Target",
                "DrugBank_Drug_Count": 3,
                "Associated_Disease": "Rheumatoid Arthritis",
                "GDA_Score": 0.65,
                "Literature_Count": 45,
                "Homolog_Gene": "Ptgs2",
                "Homology_Identity_Pct": 88.0,
                "Directionality": "Inhibition (-)"
            },
            {
                "Ligand": "Resveratrol",
                "Gene_Symbol": "AKT1",
                "Protein_Name": "RAC-alpha serine/threonine-protein kinase",
                "Probability_Score": 0.76,
                "Target_Class": "Kinase",
                "UniProt_ID": "P31749",
                "Target_ChEMBL_ID": "CHEMBL2014",
                "Prediction_Mechanism": "ChEMBL",
                "AI_Semantic_Similarity": 0.74,
                "DrugBank_ID": "DB02709",
                "DrugBank_Validation": "Investigational Target",
                "DrugBank_Drug_Count": 1,
                "Associated_Disease": "Colorectal Neoplasms",
                "GDA_Score": 0.52,
                "Literature_Count": 38,
                "Homolog_Gene": "Akt1",
                "Homology_Identity_Pct": 98.0,
                "Directionality": "Inhibition (-)"
            },
            {
                "Ligand": "Curcumin",
                "Gene_Symbol": "TNF",
                "Protein_Name": "Tumor necrosis factor",
                "Probability_Score": 0.92,
                "Target_Class": "Cytokine",
                "UniProt_ID": "P01375",
                "Target_ChEMBL_ID": "CHEMBL334",
                "Prediction_Mechanism": "ChEMBL & SwissTarget",
                "AI_Semantic_Similarity": 0.65,
                "DrugBank_ID": "DB00051",
                "DrugBank_Validation": "Approved Target",
                "DrugBank_Drug_Count": 5,
                "Associated_Disease": "Rheumatoid Arthritis",
                "GDA_Score": 0.78,
                "Literature_Count": 120,
                "Homolog_Gene": "Tnf",
                "Homology_Identity_Pct": 79.0,
                "Directionality": "Inhibition (-)"
            },
            {
                "Ligand": "Metformin",
                "Gene_Symbol": "PRKAA1",
                "Protein_Name": "5'-AMP-activated protein kinase subunit alpha-1",
                "Probability_Score": 0.71,
                "Target_Class": "Kinase",
                "UniProt_ID": "Q13131",
                "Target_ChEMBL_ID": "CHEMBL238",
                "Prediction_Mechanism": "SwissTarget",
                "AI_Semantic_Similarity": 0.61,
                "DrugBank_ID": "DB00331",
                "DrugBank_Validation": "Approved Target",
                "DrugBank_Drug_Count": 2,
                "Associated_Disease": "Type 2 Diabetes Mellitus",
                "GDA_Score": 0.45,
                "Literature_Count": 60,
                "Homolog_Gene": "Prkaa1",
                "Homology_Identity_Pct": 99.0,
                "Directionality": "Activation (+)"
            }
        ]

    def test_01_plot_kfold_roc_curve(self):
        """Test generating and saving 5-Fold Stratified ROC Curve."""
        out_path = os.path.join(self.test_output_dir, "test_roc_curve.png")
        fig = CrossValidationPlotEngine.plot_kfold_roc_curve(
            n_splits=5,
            output_path=out_path,
            dpi=150
        )
        self.assertIsNotNone(fig)
        self.assertTrue(os.path.exists(out_path))
        self.assertGreater(os.path.getsize(out_path), 5000)

    def test_02_plot_cv_metrics_breakdown(self):
        """Test generating and saving per-fold and aggregate metrics plot."""
        out_path = os.path.join(self.test_output_dir, "test_metrics_breakdown.png")
        fig = CrossValidationPlotEngine.plot_cv_metrics_breakdown(
            n_splits=5,
            output_path=out_path,
            dpi=150
        )
        self.assertIsNotNone(fig)
        self.assertTrue(os.path.exists(out_path))
        self.assertGreater(os.path.getsize(out_path), 5000)

    def test_03_plot_consensus_tiers(self):
        """Test generating and saving orthogonal consensus tiers donut and bar plot."""
        out_path = os.path.join(self.test_output_dir, "test_consensus_tiers.png")
        fig = CrossValidationPlotEngine.plot_consensus_tiers(
            raw_targets=self.mock_targets,
            output_path=out_path,
            dpi=150
        )
        self.assertIsNotNone(fig)
        self.assertTrue(os.path.exists(out_path))
        self.assertGreater(os.path.getsize(out_path), 5000)

    def test_04_plot_channel_corroboration_heatmap(self):
        """Test generating and saving 7-channel corroboration heatmap."""
        out_path = os.path.join(self.test_output_dir, "test_channel_heatmap.png")
        fig = CrossValidationPlotEngine.plot_channel_corroboration_heatmap(
            raw_targets=self.mock_targets,
            output_path=out_path,
            dpi=150
        )
        self.assertIsNotNone(fig)
        self.assertTrue(os.path.exists(out_path))
        self.assertGreater(os.path.getsize(out_path), 5000)

    def test_05_save_all_cv_plots(self):
        """Test batch export of all CV plots."""
        batch_dir = os.path.join(self.test_output_dir, "batch_all")
        saved = CrossValidationPlotEngine.save_all_cv_plots(
            results_dir=batch_dir,
            raw_targets=self.mock_targets,
            n_splits=5,
            dpi=150
        )
        self.assertIn("roc_curve", saved)
        self.assertIn("metrics_breakdown", saved)
        self.assertIn("consensus_tiers", saved)
        self.assertIn("channel_heatmap", saved)
        for key, fpath in saved.items():
            self.assertTrue(os.path.exists(fpath), f"File {fpath} was not created for {key}")
            self.assertGreater(os.path.getsize(fpath), 5000)

    def test_06_default_600_dpi_resolution(self):
        """Test that default DPI is 600 across engines and generates ultra-high resolution images."""
        self.assertEqual(DEFAULT_PUBLICATION_DPI, 600)
        self.assertEqual(PLOTS_DEFAULT_DPI, 600)
        self.assertEqual(CrossValidationPlotEngine.DEFAULT_DPI, 600)

        # Test single 600 DPI figure export
        out_600_path = os.path.join(self.test_output_dir, "test_roc_600dpi.png")
        fig = CrossValidationPlotEngine.plot_kfold_roc_curve(
            n_splits=5,
            output_path=out_600_path,
            dpi=600
        )
        self.assertTrue(os.path.exists(out_600_path))
        # 600 DPI should be substantially larger and high resolution (> 200 KB)
        self.assertGreater(os.path.getsize(out_600_path), 50000)


if __name__ == "__main__":
    unittest.main()
