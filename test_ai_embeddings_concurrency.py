"""
Test Suite: AI Structure Embeddings Concurrency & Thread-Safety
================================================================
Verifies that MolecularGNN, MolecularGNNEmbedder, and AIStructureEmbeddingManager
operate with 100% thread-safety under multi-threaded execution (ThreadPoolExecutor),
preventing race conditions in PyG JIT compilation:
'module torch_geometric.nn.conv.gcn_conv_GCNConv_propagate has no attribute propagate'.
"""

import sys
import threading
import concurrent.futures
import pytest
from rdkit import Chem

from ai_structure_embeddings import (
    MolecularGNNEmbedder,
    AIStructureEmbeddingManager,
    PYG_AVAILABLE
)


TEST_SMILES = [
    "CC(=O)Oc1ccccc1C(=O)O",                               # Aspirin
    "CC(C)Cc1ccc(cc1)C(C)C(=O)O",                          # Ibuprofen
    "CN1CCN(CC1)Cc2ccc(cc2)Nc3nccc(n3)c4cccnc4",           # Imatinib
    "c1cc2c(ncnc2cc1)Nc3cccc(c3)C#C",                      # Erlotinib
    "c1ccc2c(c1)cc(c3c2ccc(c3)O)c4ccc(cc4)O",              # Raloxifene
    "COc1ccc(cc1OC)CCN(C)CCCC(C#N)(c2ccc(cc2OC)OC)C(C)C", # Verapamil
    "c1ccc2c(c1)C(=O)N(C2=O)C3CCC(=O)NC3=O",               # Thalidomide
    "Cc1cc(no1)Nc2ccc(cc2)S(=O)(=O)N"                      # Sulfamethoxazole
]


def test_ai_warm_up():
    """Verify that warm_up executes cleanly without exceptions."""
    AIStructureEmbeddingManager.warm_up(model_type="MolecularGNN")
    if PYG_AVAILABLE:
        model = MolecularGNNEmbedder.get_model()
        assert model is not None, "MolecularGNNEmbedder should return an initialized model"


def test_concurrent_gnn_embeddings():
    """Verify that 16 concurrent worker threads can generate GNN embeddings without race condition."""
    if not PYG_AVAILABLE:
        pytest.skip("PyTorch Geometric is not installed in this environment")

    errors = []

    def embed_worker(smiles):
        try:
            mol = Chem.MolFromSmiles(smiles)
            emb = MolecularGNNEmbedder.embed_mol(mol)
            assert emb is not None, f"Failed to embed {smiles}"
            assert len(emb) == 256, f"Expected 256 dimensions, got {len(emb)}"
            return True
        except Exception as exc:
            errors.append(f"{type(exc).__name__}: {exc}")
            return False

    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as executor:
        futures = [executor.submit(embed_worker, smi) for smi in TEST_SMILES * 4]
        results = [f.result() for f in concurrent.futures.as_completed(futures)]

    assert len(errors) == 0, f"Encountered concurrency errors: {errors}"
    assert all(results), "All embedding tasks should succeed"


def test_concurrent_scaffold_hopping_prediction():
    """Verify that concurrent threads can run predict_target_scaffold_hopping without worker exceptions."""
    errors = []

    def hop_worker(smiles):
        try:
            hops = AIStructureEmbeddingManager.predict_target_scaffold_hopping(smiles, model_type="MolecularGNN")
            assert isinstance(hops, list), "Expected list of predictions"
            return True
        except Exception as exc:
            errors.append(f"{type(exc).__name__}: {exc}")
            return False

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
        futures = [executor.submit(hop_worker, smi) for smi in TEST_SMILES * 2]
        results = [f.result() for f in concurrent.futures.as_completed(futures)]

    assert len(errors) == 0, f"Encountered scaffold-hopping errors: {errors}"
    assert all(results), "All scaffold hopping tasks should succeed"
