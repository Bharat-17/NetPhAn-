"""
Unit Tests for DrugBank Integration in NetPhAn
===============================================
Tests:
1. DrugBankClient compound resolution (reference dictionary, UniChem, PubChem fallback).
2. DrugBankClient target bio-entities lookup (UniProt cross-references, known drug count).
3. DrugBankClient actionability validation (Established Target, Repurposing Hit, Novel Candidate).
4. Pipeline and PipelineResult integration (drugbank_df property, to_dataframes, to_dict, export).
5. Public API exports via network_pharma and network_pharma_api.
"""

import os
import sys
import tempfile
import pandas as pd
import pytest

# Ensure parent directory is on sys.path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from bio_integrations import DrugBankClient
import network_pharma as np_pharma
import network_pharma_api as npa


class TestDrugBankIntegration:
    """Test suite for DrugBank capabilities and NetPhAn integration."""

    def test_client_imports(self):
        """Verifies DrugBankClient is exported through all top-level API packages."""
        assert hasattr(np_pharma, "DrugBankClient"), "np_pharma must export DrugBankClient"
        assert hasattr(npa, "DrugBankClient"), "network_pharma_api must export DrugBankClient"
        assert np_pharma.DrugBankClient is DrugBankClient
        assert npa.DrugBankClient is DrugBankClient

    def test_compound_resolution_known_drugs(self):
        """Tests resolving well-known compounds to DrugBank IDs."""
        aspirin = DrugBankClient.get_drug_info("CC(=O)Oc1ccccc1C(=O)O", "Aspirin")
        assert aspirin["DrugBank_ID"] == "DB00945"
        assert aspirin["DrugBank_Status"] == "Approved / Clinical Drug"
        assert "go.drugbank.com/drugs/DB00945" in aspirin["DrugBank_URL"]

        quercetin = DrugBankClient.get_drug_info("O=C1C(O)=C(c2ccc(O)c(O)c2)Oc2cc(O)cc(O)c12", "Quercetin")
        assert quercetin["DrugBank_ID"] == "DB04216"
        assert quercetin["DrugBank_Status"] == "Approved / Clinical Drug"

        imatinib = DrugBankClient.get_drug_info("Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1", "Imatinib")
        assert imatinib["DrugBank_ID"] == "DB00619"
        assert imatinib["DrugBank_Status"] == "Approved / Clinical Drug"

    def test_compound_resolution_novel_or_unknown(self):
        """Tests handling of novel / hypothetical chemotypes."""
        novel = DrugBankClient.get_drug_info("CCCCCCC1=CC=C(O)C=C1", "Hypothetical_Alkylphenol_XYZ")
        assert novel["DrugBank_ID"] == "N/A"
        assert "Novel" in novel["DrugBank_Status"] or "Investigational" in novel["DrugBank_Status"]
        assert novel["DrugBank_URL"] == ""

    def test_target_validation_evaluation(self):
        """Tests classification into Established Target, Repurposing Hit, and Novel Candidate."""
        # 1. Established Target
        ptgs2_mock = {
            "DrugBank_Target_URL": "https://go.drugbank.com/bio_entities/P35354",
            "DrugBank_Drug_Count": 15,
            "DrugBank_Top_Drugs": "Celecoxib, Aspirin, Ibuprofen",
            "DrugBank_Known_Drugs": [
                {"id": "DB00482", "name": "Celecoxib"},
                {"id": "DB00945", "name": "Aspirin"}
            ]
        }
        status, color, desc = DrugBankClient.evaluate_target_validation("DB00945", "Aspirin", ptgs2_mock)
        assert status == "Established DrugBank Target"
        assert color == "#27ae60"

        # 2. Drug Repurposing Hit (Query drug is approved DB id, but target does not list it)
        status_repurp, color_repurp, _ = DrugBankClient.evaluate_target_validation("DB00619", "Imatinib", ptgs2_mock)
        assert status_repurp == "Drug Repurposing Hit"
        assert color_repurp == "#8e44ad"

        # 3. Novel Interaction Candidate (Query is novel chemotype without DB id)
        status_novel, color_novel, _ = DrugBankClient.evaluate_target_validation("N/A", "Novel_Lead_101", ptgs2_mock)
        assert status_novel == "Novel Interaction Candidate"
        assert color_novel == "#2980b9"

    def test_pipeline_drugbank_dataframes_and_properties(self):
        """Tests PipelineResult.drugbank_df and to_dataframes integration."""
        # Build a synthetic PipelineResult with DrugBank annotations
        targets_df = pd.DataFrame([
            {
                "Ligand": "Aspirin",
                "Gene_Symbol": "PTGS2",
                "Protein_Name": "Prostaglandin G/H synthase 2",
                "UniProt_ID": "P35354",
                "DrugBank_ID": "DB00945",
                "DrugBank_Status": "Approved / Clinical Drug",
                "DrugBank_Validation": "Established DrugBank Target",
                "DrugBank_Drug_Count": 146,
                "DrugBank_Approved_Drugs": "Celecoxib, Aspirin",
                "Probability_Score": 0.88,
                "Directionality": "Inhibition (-)",
                "Directionality_Sign": "-",
                "Efficacy_Score": -0.85
            },
            {
                "Ligand": "Aspirin",
                "Gene_Symbol": "EGFR",
                "Protein_Name": "Epidermal growth factor receptor",
                "UniProt_ID": "P00533",
                "DrugBank_ID": "DB00945",
                "DrugBank_Status": "Approved / Clinical Drug",
                "DrugBank_Validation": "Drug Repurposing Hit",
                "DrugBank_Drug_Count": 62,
                "DrugBank_Approved_Drugs": "Gefitinib, Erlotinib",
                "Probability_Score": 0.65,
                "Directionality": "Inhibition (-)",
                "Directionality_Sign": "-",
                "Efficacy_Score": -0.50
            }
        ])

        import networkx as nx
        G = nx.Graph()
        result = np_pharma.PipelineResult(
            targets_df=targets_df,
            efficacy_df=pd.DataFrame(),
            admet_df=pd.DataFrame(),
            ai_embeddings_df=pd.DataFrame(),
            topology_df=pd.DataFrame(),
            meta_nodes_df=pd.DataFrame(),
            audit_df=pd.DataFrame(),
            edges_df=pd.DataFrame(),
            summary_df=pd.DataFrame([{"Ligand": "Aspirin", "DrugBank_ID": "DB00945"}]),
            G=G,
            meta_G=G,
            meta_nodes=[],
            quality_audit={},
            raw_targets=targets_df.to_dict(orient="records")
        )

        # Verify drugbank_df property
        db_df = result.drugbank_df
        assert isinstance(db_df, pd.DataFrame)
        assert len(db_df) == 2
        assert "DrugBank_Validation" in db_df.columns
        assert "Target_Gene" in db_df.columns
        assert "Target_Name" in db_df.columns
        assert db_df.iloc[0]["DrugBank_Validation"] == "Established DrugBank Target"
        assert db_df.iloc[1]["DrugBank_Validation"] == "Drug Repurposing Hit"

        # Verify to_dataframes includes 'drugbank'
        dfs = result.to_dataframes()
        assert "drugbank" in dfs
        assert len(dfs["drugbank"]) == 2

        # Verify to_dict includes 'drugbank'
        data_dict = result.to_dict()
        assert "drugbank" in data_dict
        assert len(data_dict["drugbank"]) == 2

        # Verify export includes DrugBank_Interactions
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
            exported = result.export(tmp_dir, formats=["excel", "csv"])
            excel_path = exported.get("excel")
            assert excel_path and os.path.exists(excel_path)
            
            with pd.ExcelFile(excel_path) as xls:
                excel_sheets = xls.sheet_names
            assert "DrugBank_Interactions" in excel_sheets, f"DrugBank_Interactions sheet missing in {excel_sheets}"

            csv_file = os.path.join(exported["csv"], "DrugBank_Interactions.csv")
            assert os.path.exists(csv_file), "DrugBank_Interactions.csv missing from CSV export directory"

    def test_pipeline_run_with_drugbank(self):
        """Tests running a real pipeline on Aspirin with DrugBank enabled."""
        pipeline = np_pharma.NetworkPharmacologyPipeline(
            verbose=False,
            databases={
                "pubchem": False,
                "chembl": True,
                "swiss": False,
                "uniprot": False,
                "ncbi": False,
                "ensembl": False,
                "epmc": False,
                "string_db": False,
                "disgenet": False,
                "drugbank": True
            }
        )
        res = pipeline.run("CC(=O)Oc1ccccc1C(=O)O", ligand_name="Aspirin")
        assert isinstance(res, np_pharma.PipelineResult)
        assert "DrugBank_ID" in res.summary_df.columns
        assert res.summary_df.iloc[0]["DrugBank_ID"] == "DB00945"
        assert "DrugBank_Validation" in res.targets_df.columns
        assert not res.drugbank_df.empty
