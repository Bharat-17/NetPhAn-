"""
Test Suite for Similarity Principle Engine & Global Multi-Class Polypharmacology Discovery.
==========================================================================================
Verifies:
1. "Similarity Principle": Chemically similar bioactive molecules share similar macromolecular targets.
2. Global macromolecular class coverage (GPCRs, Kinases, Ion Channels, Transporters, Proteases, Nuclear Receptors, Enzymes).
3. Evaluation of minor structural fragments, functional groups, and electrostatic patterns.
4. Secondary targets, off-targets (hERG, CYP panel), and polypharmacology profiles.
5. High-throughput harvesting of 200+ targets for a single SMILES string.
"""

import pytest
from collections import Counter
from rdkit import Chem

from target_prediction_engine import (
    SimilarityPrincipleEngine,
    MultiTargetSimilarityEngine,
    TargetChemogenomicsDatabase,
    ProteinFamilyClassifier,
    ProbabilityRanker
)
from network_pharma import NetworkPharmacologyPipeline


class TestSimilarityPrincipleEngine:
    """Tests the Similarity Principle Engine for comprehensive target prediction."""

    @pytest.fixture(scope="class")
    def engine(self):
        return SimilarityPrincipleEngine.get_instance()

    def test_database_canonical_scale_and_classes(self, engine):
        """Verify the database has >= 280 canonical targets covering all major macromolecular classes."""
        targets = TargetChemogenomicsDatabase.TARGETS
        assert len(targets) >= 280, f"Expected >= 280 targets, got {len(targets)}"

        classes = set(t["class"] for t in targets)
        expected_classes = {
            "Kinase",
            "G-protein coupled receptor",
            "Ion channel",
            "Electrochemical transporter",
            "Protease",
            "Nuclear receptor",
            "Oxidoreductase",
            "Hydrolase",
            "Transferase",
            "Cytochrome P450",
            "Lyase"
        }
        for ec in expected_classes:
            assert ec in classes, f"Missing target class in canonical database: {ec}"

    def test_pharmacophore_fragment_and_electrostatic_detection(self, engine):
        """Verify detection of minor structural fragments, functional groups, and electrostatic features."""
        # 1. Kinase inhibitor with quinazoline and basic amine
        gefitinib = Chem.MolFromSmiles("COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1")
        tags_gef, props_gef = engine.detect_pharmacophore_fragments(gefitinib)
        assert "quinazoline" in tags_gef
        assert "kinase_hinge" in tags_gef
        assert "morpholine" in tags_gef
        assert props_gef["has_basic_nitrogen"] is True

        # 2. Flavonoid natural product with polyphenol chromone and catechol
        quercetin = Chem.MolFromSmiles("c1cc(c(c(c1)O)O)c2cc(=O)c3c(cc(cc3o2)O)O")
        tags_quer, props_quer = engine.detect_pharmacophore_fragments(quercetin)
        assert "chromone" in tags_quer or "flavonoid" in tags_quer
        assert "polyphenol" in tags_quer
        assert "catechol" in tags_quer

        # 3. Aminergic GPCR antagonist with piperidine
        haloperidol = Chem.MolFromSmiles("c1ccc(cc1)C(=O)CCCN2CCC(CC2)(c3ccc(cc3)Cl)O")
        tags_halo, props_halo = engine.detect_pharmacophore_fragments(haloperidol)
        assert "piperidine" in tags_halo
        assert "aminergic_gpcr" in tags_halo
        assert props_halo["has_basic_nitrogen"] is True

        # 4. Ion channel blocker with dihydropyridine
        amlodipine = Chem.MolFromSmiles("CCOC(=O)C1=C(COCCN)NC(=C(C1c2ccccc2Cl)C(=O)OC)C")
        tags_amlo, props_amlo = engine.detect_pharmacophore_fragments(amlodipine)
        assert "dihydropyridine" in tags_amlo
        assert "ca_channel" in tags_amlo

        # 5. Protease inhibitor with hydroxamate
        vorinostat = Chem.MolFromSmiles("O=C(NO)CCCCCCC(=O)Nc1ccccc1")
        tags_vor, props_vor = engine.detect_pharmacophore_fragments(vorinostat)
        assert "hydroxamate" in tags_vor
        assert "zinc_chelator" in tags_vor

    def test_maximum_targets_single_smiles_gefitinib(self, engine):
        """Verify that a single SMILES yields ~200+ ranked targets across global classes."""
        gefitinib_smiles = "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1"
        targets = engine.predict_targets_for_molecule(
            gefitinib_smiles, ligand_name="Gefitinib", top_k=250, min_prob=0.10
        )

        # Requirement 1: Comprehensive maximum output list (~200+ targets)
        assert len(targets) >= 200, f"Expected >= 200 targets, got {len(targets)}"

        # Primary target should be EGFR with high probability
        top_target = targets[0]
        assert top_target["Gene_Symbol"] == "EGFR"
        assert top_target["Probability_Score"] >= 0.85
        assert top_target["Target_Class"] == "Kinase"

        # Requirement 2: Evaluate targets globally across multiple target classes
        target_classes = Counter(t["Target_Class"] for t in targets)
        assert target_classes["Kinase"] >= 40
        assert target_classes["G-protein coupled receptor"] >= 15
        assert target_classes["Ion channel"] >= 10
        assert target_classes["Nuclear receptor"] >= 10
        assert target_classes["Protease"] >= 10

        # Requirement 3: Secondary targets and polypharmacology off-targets
        # Cardiac safety liability (hERG / KCNH2)
        kcnh2_preds = [t for t in targets if t["Gene_Symbol"] == "KCNH2"]
        assert len(kcnh2_preds) > 0
        assert kcnh2_preds[0]["Probability_Score"] >= 0.40

        # Hepatic Cytochrome P450 panel
        cyp_preds = [t for t in targets if t["Target_Class"] == "Cytochrome P450"]
        assert len(cyp_preds) >= 4

        # Sorted descending by probability
        probs = [t["Probability_Score"] for t in targets]
        assert probs == sorted(probs, reverse=True)

    def test_maximum_targets_single_smiles_quercetin_polypharmacology(self, engine):
        """Verify pleiotropic natural product polypharmacology covering enzymes and kinases."""
        quercetin_smiles = "c1cc(c(c(c1)O)O)c2cc(=O)c3c(cc(cc3o2)O)O"
        targets = engine.predict_targets_for_molecule(
            quercetin_smiles, ligand_name="Quercetin", top_k=250, min_prob=0.10
        )

        assert len(targets) >= 200

        # Top targets should include key multi-target kinase & oxidoreductase hubs
        top_genes = [t["Gene_Symbol"] for t in targets[:10]]
        assert any(g in top_genes for g in ["EGFR", "AKT1", "PIK3CA", "MAPK1", "MAPK3"])

        # Check enzyme presence
        enzyme_classes = {"Oxidoreductase", "Hydrolase", "Transferase", "Protease", "Lyase", "Cytochrome P450"}
        found_enzymes = [t for t in targets if t["Target_Class"] in enzyme_classes]
        assert len(found_enzymes) >= 50

    def test_multitarget_similarity_engine_backward_compatibility(self):
        """Verify MultiTargetSimilarityEngine delegates cleanly to SimilarityPrincipleEngine."""
        multi_engine = MultiTargetSimilarityEngine.get_instance()
        assert isinstance(multi_engine, SimilarityPrincipleEngine)

        targets = multi_engine.predict_targets_for_molecule(
            "c1ccc(cc1)C(=O)CCCN2CCC(CC2)(c3ccc(cc3)Cl)O",
            ligand_name="Haloperidol",
            top_k=200,
            min_prob=0.10
        )
        assert len(targets) >= 150
        # DRD2 should be top target
        assert targets[0]["Gene_Symbol"] == "DRD2"
        assert targets[0]["Target_Class"] == "G-protein coupled receptor"

    def test_pipeline_api_similarity_principle_integration(self):
        """Verify NetworkPharmacologyPipeline yields 200+ targets when configured with max_targets=200."""
        pipeline = NetworkPharmacologyPipeline(
            max_targets_per_ligand=200,
            min_probability=0.10,
            enable_similarity_principle=True,
            databases={"chembl": False, "swiss": False, "uniprot": False, "pubchem": False, "ncbi": False, "ensembl": False, "epmc": False, "string_db": False, "disgenet": False, "drugbank": False},
            verbose=False
        )

        result = pipeline.run("COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1", ligand_name="Gefitinib")
        assert len(result.targets_df) >= 200
        assert "EGFR" in result.targets_df["Gene_Symbol"].values
        assert "Prediction_Mechanism" in result.targets_df.columns
        assert any("Similarity Principle" in str(m) for m in result.targets_df["Prediction_Mechanism"])
