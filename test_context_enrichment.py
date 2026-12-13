"""
Test Suite: Automatic Context Enrichment
=======================================
Verifies:
1. DisGeNETClient: Curated, cached, and real-time Gene-Disease Association queries.
2. ContextEnrichmentEngine: Formatting of unified line:
   Compound → Target → Interaction Score → Associated Disease
3. Integration with network_pharma.Pipeline:
   - Target enrichment with disease indications
   - PipelineResult.lineages and PipelineResult.lineage_df
   - NetworkX graph node/edge context annotations
4. Pandas NetPharma Accessor:
   - df.netpharma.enrich_context()
   - df.netpharma.get_lineages()
5. Zero Cytoscape policy verification
"""

import os
import sys
import unittest
import pandas as pd
import networkx as nx

# Ensure local module path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from context_enrichment import DisGeNETClient, ContextEnrichmentEngine
from bio_integrations import (
    PubChemClient, ChEMBLClient, UniProtClient,
    DisGeNETClient as BioDisGeNETClient,
    ContextEnrichmentEngine as BioContextEnrichmentEngine
)
import network_pharma as np


class TestContextEnrichment(unittest.TestCase):
    """Test suite for automatic context enrichment and unified lineages."""

    def test_disgenet_client_curated(self):
        """Test curated GDA retrieval for core target genes."""
        ptgs2_res = DisGeNETClient.get_disease_associations("PTGS2")
        self.assertGreater(len(ptgs2_res), 0)
        self.assertEqual(ptgs2_res[0]["Disease_Name"], "Osteoarthritis")
        self.assertEqual(ptgs2_res[0]["Disease_UMLS_ID"], "C0029408")
        self.assertGreaterEqual(ptgs2_res[0]["GDA_Score"], 0.80)

        # Test EGFR
        egfr_res = DisGeNETClient.get_disease_associations("EGFR")
        self.assertGreater(len(egfr_res), 0)
        self.assertIn("Carcinoma", egfr_res[0]["Disease_Name"])

        # Test top disease convenience method
        top_tnf = DisGeNETClient.get_top_disease("TNF")
        self.assertEqual(top_tnf["Disease_Name"], "Rheumatoid Arthritis")
        self.assertGreaterEqual(top_tnf["GDA_Score"], 0.90)

    def test_context_enrichment_format_lineage(self):
        """Test exact output format: Compound → Target → Interaction Score → Associated Disease."""
        line = ContextEnrichmentEngine.format_lineage(
            compound="Quercetin",
            target="PTGS2",
            score=0.88,
            disease="Osteoarthritis"
        )
        expected = "Quercetin → PTGS2 → 0.88 → Osteoarthritis"
        self.assertEqual(line, expected)
        self.assertIn(" → ", line)
        parts = line.split(" → ")
        self.assertEqual(len(parts), 4)
        self.assertEqual(parts[0], "Quercetin")
        self.assertEqual(parts[1], "PTGS2")
        self.assertEqual(parts[2], "0.88")
        self.assertEqual(parts[3], "Osteoarthritis")

    def test_enrich_target_record_and_dataframe(self):
        """Test enriching an individual target record and building the lineage DataFrame."""
        rec = {
            "Gene_Symbol": "AKT1",
            "Probability_Score": 0.85,
            "Directionality": "Inhibition (-)"
        }
        enriched = ContextEnrichmentEngine.enrich_target_record(
            compound_name="Resveratrol",
            target_record=rec,
            pubchem_cid="445154"
        )
        self.assertEqual(enriched["Ligand"], "Resveratrol")
        self.assertEqual(enriched["PubChem_CID"], "445154")
        self.assertIn("Associated_Disease", enriched)
        self.assertIn("Unified_Lineage", enriched)
        self.assertTrue(enriched["Unified_Lineage"].startswith("Resveratrol → AKT1 → 0.85 → "))

        # Build DataFrame
        df = ContextEnrichmentEngine.build_lineage_dataframe([enriched])
        self.assertIsInstance(df, pd.DataFrame)
        self.assertEqual(len(df), 1)
        self.assertIn("Unified_Lineage", df.columns)
        self.assertIn("Disease_UMLS_ID", df.columns)

    def test_pipeline_integration(self):
        """Test full pipeline execution with context enrichment enabled."""
        pipeline = np.Pipeline(
            species="Homo sapiens (Human)",
            min_probability=0.50,
            databases={"uniprot": True, "chembl": True, "disgenet": True},
            verbose=False
        )

        res = pipeline.run("C1=CC(=C(C=C1C2=C(C(=O)C3=C(C=C(C=C3O2)O)O)O)O)O", ligand_name="Quercetin")

        # 1. Targets ranked should contain context enrichment fields
        self.assertGreater(len(res.targets_ranked), 0)
        top_tgt = res.targets_ranked[0]
        self.assertIn("Associated_Disease", top_tgt)
        self.assertIn("Disease_UMLS_ID", top_tgt)
        self.assertIn("Unified_Lineage", top_tgt)

        # 2. Lineages property
        lineages = res.lineages
        self.assertIsInstance(lineages, list)
        self.assertGreater(len(lineages), 0)
        for lin in lineages[:3]:
            parts = lin.split(" → ")
            self.assertEqual(len(parts), 4, f"Lineage '{lin}' must have 4 arrow-separated segments")

        # 3. Lineage DataFrame
        ldf = res.lineage_df
        self.assertIsInstance(ldf, pd.DataFrame)
        self.assertGreater(len(ldf), 0)
        self.assertIn("Compound", ldf.columns)
        self.assertIn("Target", ldf.columns)
        self.assertIn("Interaction_Score", ldf.columns)
        self.assertIn("Associated_Disease", ldf.columns)
        self.assertIn("Unified_Lineage", ldf.columns)

        # 4. NetworkX graph annotations
        G = res.graph
        self.assertGreater(G.number_of_nodes(), 0)
        has_disease_annot = any(
            ("associated_disease" in G.nodes[n] or "Associated_Disease" in G.nodes[n])
            for n in G.nodes if G.nodes[n].get("type") == "Target"
        )
        self.assertTrue(has_disease_annot)

        has_lineage_edge = any(
            ("unified_lineage" in G.edges[u, v] or "Unified_Lineage" in G.edges[u, v])
            for u, v in G.edges
        )
        self.assertTrue(has_lineage_edge)

    def test_pandas_netpharma_accessor(self):
        """Test df.netpharma.enrich_context() and get_lineages()."""
        raw_df = pd.DataFrame([
            {"Ligand": "Curcumin", "Gene_Symbol": "PTGS2", "Probability_Score": 0.89},
            {"Ligand": "Curcumin", "Gene_Symbol": "TNF", "Probability_Score": 0.82},
            {"Ligand": "Curcumin", "Gene_Symbol": "IL6", "Probability_Score": 0.77}
        ])

        enriched_df = raw_df.netpharma.enrich_context()
        self.assertIn("Associated_Disease", enriched_df.columns)
        self.assertIn("Unified_Lineage", enriched_df.columns)
        self.assertEqual(len(enriched_df), 3)

        lineages = enriched_df.netpharma.get_lineages()
        self.assertEqual(len(lineages), 3)
        self.assertEqual(lineages[0], "Curcumin → PTGS2 → 0.89 → Osteoarthritis")
        self.assertEqual(lineages[1], "Curcumin → TNF → 0.82 → Rheumatoid Arthritis")
        self.assertEqual(lineages[2], "Curcumin → IL6 → 0.77 → Cytokine Release Syndrome")

    def test_zero_cytoscape_integrity(self):
        """Strict verification: zero Cytoscape references across context enrichment files."""
        checked_files = [
            "context_enrichment.py",
            "bio_integrations.py",
            "network_pharma/pipeline.py",
            "network_pharma/result.py",
            "network_pharma/pandas_accessor.py",
            "network_pharmacology_platform.py",
            "app_streamlit.py"
        ]

        workspace_dir = os.path.dirname(os.path.abspath(__file__))
        for fname in checked_files:
            fpath = os.path.join(workspace_dir, fname)
            self.assertTrue(os.path.exists(fpath), f"File {fpath} must exist")
            with open(fpath, "r", encoding="utf-8") as f:
                content = f.read().lower()
                self.assertNotIn("cytoscape", content, f"Found Cytoscape reference in {fname}")
                self.assertNotIn("cyrest", content, f"Found CyREST reference in {fname}")
                self.assertNotIn("py4cytoscape", content, f"Found py4cytoscape reference in {fname}")


if __name__ == "__main__":
    unittest.main()
