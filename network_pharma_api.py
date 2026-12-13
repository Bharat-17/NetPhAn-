"""
Network Pharmacology Platform - Python API (Root Module)
========================================================
Convenience root-level import module for the Network Pharmacology Python API.
Supports both:
  import network_pharma_api as npa
and:
  import network_pharma as np_pharma
"""

import sys
import os

# Ensure current directory is on sys.path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from network_pharma import (
    NetworkPharmacologyPipeline,
    PipelineResult,
    analyze,
    predict_targets,
    predict_efficacy,
    calculate_admet,
    compute_embeddings,
    filter_quality,
    abstract_meta_nodes,
    validate_and_convert_to_mol,
    mols_from_dataframe,
    dataframe_from_mols,
    enrich_mol_with_predictions,
    draw_molecule_svg,
    draw_mols_grid,
    write_sdf,
    read_sdf,
    QualityConfidenceGatekeeper,
    BiologicalDataAbstractor,
    InteractiveWebVisualizer,
    NetworkTopologyAnalyzer,
    ProteinFamilyClassifier,
    ProbabilityRanker,
    SIBToolsInteroperability,
    AIStructureEmbeddingManager,
    EfficacyClassifierEngine,
    DrugBankClient,
    __version__
)

# Export all
__all__ = [
    "NetworkPharmacologyPipeline",
    "PipelineResult",
    "analyze",
    "predict_targets",
    "predict_efficacy",
    "calculate_admet",
    "compute_embeddings",
    "filter_quality",
    "abstract_meta_nodes",
    "validate_and_convert_to_mol",
    "mols_from_dataframe",
    "dataframe_from_mols",
    "enrich_mol_with_predictions",
    "draw_molecule_svg",
    "draw_mols_grid",
    "write_sdf",
    "read_sdf",
    "QualityConfidenceGatekeeper",
    "BiologicalDataAbstractor",
    "InteractiveWebVisualizer",
    "NetworkTopologyAnalyzer",
    "ProteinFamilyClassifier",
    "ProbabilityRanker",
    "SIBToolsInteroperability",
    "AIStructureEmbeddingManager",
    "EfficacyClassifierEngine",
    "DrugBankClient",
    "__version__"
]
