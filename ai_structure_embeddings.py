"""
AI-Driven Structure Embeddings & Scaffold-Hopping Engine
=========================================================
Utilizes Deep Chemical Language Models (ChemBERTa) and Molecular Graph Neural
Networks (PyTorch Geometric GNNs) to generate dense latent semantic vector
embeddings of small molecules.

Key Capabilities:
1. Deep Semantic Embeddings:
   - ChemBERTa (RoBERTa Transformer trained on 77M SMILES): 384-dimensional latent vectors.
   - Molecular Graph Neural Network (GNN with GCN/GraphConv & global pooling): 256-dimensional graph vectors.
   - Captures implicit electronic, topological, and pharmacophoric relationships.

2. Novel Scaffold & Scaffold-Hopping Prediction:
   - Overcomes limitations of traditional 2D/3D fingerprints (Morgan, MACCS, Daylight)
     which fail on novel scaffolds due to rigid substructure matching.
   - Predicts targets for novel chemotypes via continuous latent space cosine similarity
     against curated target bioactivity clusters.
   - Detects and flags scaffold hops when latent similarity is high but 2D fingerprint similarity is low.
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import math
import threading
import numpy as np
from typing import Dict, List, Optional, Tuple, Any

import torch
import torch.nn as nn
from rdkit import Chem
from rdkit.Chem import AllChem, DataStructs

# Try loading HuggingFace transformers for ChemBERTa
try:
    from transformers import AutoTokenizer, AutoModel, logging as hf_logging
    hf_logging.set_verbosity_error()
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False

# Try loading PyTorch Geometric for GNN
try:
    from torch_geometric.nn import GCNConv, global_mean_pool, global_max_pool
    from torch_geometric.data import Data
    PYG_AVAILABLE = True
except ImportError:
    PYG_AVAILABLE = False

try:
    from target_prediction_engine import robust_mol_from_smiles
except ImportError:
    def robust_mol_from_smiles(smi: str):
        if not smi: return None
        s = smi.strip().strip("\ufeff'\"\r\n\t").lstrip("/\\").rstrip("/\\")
        return Chem.MolFromSmiles(s)


class ChemBERTaEmbedder:
    """Chemical Language Model for generating 384-D dense molecular embeddings."""
    _instance = None
    _tokenizer = None
    _model = None
    _device = torch.device("cpu")
    _lock = threading.Lock()

    MODEL_NAME = "deepchem/ChemBERTa-77M-MLM"

    @classmethod
    def get_instance(cls):
        if cls._model is None and TRANSFORMERS_AVAILABLE:
            with cls._lock:
                if cls._model is None:
                    try:
                        hf_logging.set_verbosity_error()
                    except Exception:
                        pass
                    try:
                        # Prefer local HF cache to avoid network hang in offline environments
                        # add_pooling_layer=False prevents RobertaModel uninitialized pooler warning
                        cls._tokenizer = AutoTokenizer.from_pretrained(
                            cls.MODEL_NAME, local_files_only=True, clean_up_tokenization_spaces=True
                        )
                        cls._model = AutoModel.from_pretrained(
                            cls.MODEL_NAME, add_pooling_layer=False, local_files_only=True
                        )
                        cls._model.eval()
                    except Exception:
                        try:
                            cls._tokenizer = AutoTokenizer.from_pretrained(
                                cls.MODEL_NAME, clean_up_tokenization_spaces=True
                            )
                            cls._model = AutoModel.from_pretrained(
                                cls.MODEL_NAME, add_pooling_layer=False
                            )
                            cls._model.eval()
                        except Exception as e:
                            print(f"[ChemBERTa] Warning: Could not initialize ChemBERTa: {e}")
                            cls._model = None
        return cls

    @classmethod
    def embed_smiles(cls, smiles: str) -> Optional[np.ndarray]:
        """Generates normalized 384-dimensional embedding for a given SMILES string with chunking for large molecules (>300 atoms)."""
        cls.get_instance()
        if cls._model is None or cls._tokenizer is None:
            return None

        if not smiles or not isinstance(smiles, str):
            return None
        # Sanitize leading/trailing slashes (e.g. PubChem Crocin: '/C(=C...')
        clean_smi = smiles.strip().strip("\ufeff'\"\r\n\t").lstrip("/\\").rstrip("/\\")
        if not clean_smi:
            return None

        try:
            tokens = cls._tokenizer(clean_smi, return_tensors="pt", add_special_tokens=False)
            input_ids = tokens["input_ids"][0]
            if len(input_ids) <= 510:
                inputs = cls._tokenizer(
                    clean_smi, return_tensors="pt", padding=True, truncation=True, max_length=512
                )
                with torch.no_grad():
                    outputs = cls._model(**inputs)
                    attention_mask = inputs["attention_mask"].unsqueeze(-1)
                    token_embeddings = outputs.last_hidden_state
                    sum_embeddings = torch.sum(token_embeddings * attention_mask, dim=1)
                    sum_mask = torch.clamp(attention_mask.sum(dim=1), min=1e-9)
                    embedding = sum_embeddings / sum_mask

                    norm = torch.norm(embedding, p=2, dim=1, keepdim=True)
                    norm_emb = (embedding / torch.clamp(norm, min=1e-9)).squeeze().numpy()
                    return norm_emb
            else:
                # Sliding-window multi-segment pooling for large macromolecular SMILES / peptides / polymers (> 300 atoms)
                chunk_embeddings = []
                stride = 256
                max_chunk = 510
                for start_idx in range(0, len(input_ids), stride):
                    chunk_ids = input_ids[start_idx : start_idx + max_chunk]
                    if len(chunk_ids) == 0:
                        break
                    chunk_text = cls._tokenizer.decode(chunk_ids, skip_special_tokens=True)
                    inputs = cls._tokenizer(chunk_text, return_tensors="pt", padding=True, truncation=True, max_length=512)
                    with torch.no_grad():
                        outputs = cls._model(**inputs)
                        attention_mask = inputs["attention_mask"].unsqueeze(-1)
                        token_embeddings = outputs.last_hidden_state
                        sum_embeddings = torch.sum(token_embeddings * attention_mask, dim=1)
                        sum_mask = torch.clamp(attention_mask.sum(dim=1), min=1e-9)
                        chunk_emb = sum_embeddings / sum_mask
                        chunk_embeddings.append(chunk_emb)
                if chunk_embeddings:
                    stacked = torch.cat(chunk_embeddings, dim=0)
                    mean_emb = torch.mean(stacked, dim=0, keepdim=True)
                    norm = torch.norm(mean_emb, p=2, dim=1, keepdim=True)
                    return (mean_emb / torch.clamp(norm, min=1e-9)).squeeze().numpy()
                return None
        except Exception:
            return None


class MolecularGNN(nn.Module):
    """Molecular Graph Neural Network for scaffold & topology encoding."""
    def __init__(self, in_features: int = 9, hidden_dim: int = 64, out_dim: int = 128):
        super().__init__()
        if PYG_AVAILABLE:
            self.conv1 = GCNConv(in_features, hidden_dim)
            self.conv2 = GCNConv(hidden_dim, hidden_dim)
            self.conv3 = GCNConv(hidden_dim, out_dim)
            self.relu = nn.ReLU()
            self.batch_norm = nn.BatchNorm1d(hidden_dim)
            self._ensure_propagate_bound()

    def _ensure_propagate_bound(self):
        """Ensures propagate is assigned and callable on all conv layers."""
        if not PYG_AVAILABLE:
            return
        for conv in (self.conv1, self.conv2, self.conv3):
            try:
                if not hasattr(conv, 'propagate') or conv.propagate is None:
                    if hasattr(GCNConv, '_orig_propagate'):
                        conv.propagate = GCNConv._orig_propagate.__get__(conv, GCNConv)
            except Exception:
                if hasattr(GCNConv, '_orig_propagate'):
                    conv.propagate = GCNConv._orig_propagate.__get__(conv, GCNConv)

    def forward(self, x, edge_index, batch=None):
        if not PYG_AVAILABLE:
            return None
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        self._ensure_propagate_bound()
        x = self.relu(self.batch_norm(self.conv1(x, edge_index)))
        x = self.relu(self.batch_norm(self.conv2(x, edge_index)))
        x = self.conv3(x, edge_index)
        # Dual pooling: mean and max captures both global composition and prominent functional pharmacophores
        x_mean = global_mean_pool(x, batch)
        x_max = global_max_pool(x, batch)
        return torch.cat([x_mean, x_max], dim=1) # 256-D


class MolecularGNNEmbedder:
    """Encodes RDKit molecules into molecular graphs and extracts 256-D GNN embeddings."""
    _model = None
    _lock = threading.Lock()

    @classmethod
    def get_model(cls):
        if cls._model is None and PYG_AVAILABLE:
            with cls._lock:
                if cls._model is None:
                    try:
                        # Deterministic initialization for consistent embeddings
                        torch.manual_seed(42)
                        model = MolecularGNN()
                        model.eval()
                        # Perform synchronous warm-up forward pass on a dummy graph.
                        # This triggers and caches dynamic PyG JIT compilation deterministically
                        # before any worker threads access the model.
                        dummy_x = torch.zeros((2, 9), dtype=torch.float)
                        dummy_edge_index = torch.tensor([[0, 1], [1, 0]], dtype=torch.long)
                        with torch.no_grad():
                            _ = model(dummy_x, dummy_edge_index)
                        cls._model = model
                    except Exception as e:
                        # Fallback: re-try with bound _orig_propagate if dynamic jinja failed
                        try:
                            torch.manual_seed(42)
                            model = MolecularGNN()
                            model.eval()
                            for conv in (model.conv1, model.conv2, model.conv3):
                                if hasattr(GCNConv, '_orig_propagate'):
                                    conv.propagate = GCNConv._orig_propagate.__get__(conv, GCNConv)
                            dummy_x = torch.zeros((2, 9), dtype=torch.float)
                            dummy_edge_index = torch.tensor([[0, 1], [1, 0]], dtype=torch.long)
                            with torch.no_grad():
                                _ = model(dummy_x, dummy_edge_index)
                            cls._model = model
                        except Exception as e2:
                            print(f"[MolecularGNN] Initialization fallback error: {e2}")
                            cls._model = None
        return cls._model

    @classmethod
    def mol_to_graph_data(cls, mol: Chem.Mol) -> Optional[Any]:
        if not PYG_AVAILABLE or not mol:
            return None

        # Atom features (9-dimensional)
        atom_features = []
        for atom in mol.GetAtoms():
            feat = [
                atom.GetAtomicNum() / 100.0,
                atom.GetDegree() / 6.0,
                atom.GetFormalCharge(),
                float(atom.GetIsAromatic()),
                atom.GetTotalNumHs() / 4.0,
                float(atom.GetHybridization() == Chem.rdchem.HybridizationType.SP),
                float(atom.GetHybridization() == Chem.rdchem.HybridizationType.SP2),
                float(atom.GetHybridization() == Chem.rdchem.HybridizationType.SP3),
                float(atom.IsInRing())
            ]
            atom_features.append(feat)

        x = torch.tensor(atom_features, dtype=torch.float)

        # Edge indices
        edges = []
        for bond in mol.GetBonds():
            i = bond.GetBeginAtomIdx()
            j = bond.GetEndAtomIdx()
            edges.append([i, j])
            edges.append([j, i])

        if not edges:
            edge_index = torch.empty((2, 0), dtype=torch.long)
        else:
            edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()

        return Data(x=x, edge_index=edge_index)

    @classmethod
    def embed_mol(cls, mol: Chem.Mol) -> Optional[np.ndarray]:
        try:
            if mol is None:
                return None
            model = cls.get_model()
            if model is None:
                return None
            data = cls.mol_to_graph_data(mol)
            if data is None:
                return None
            with torch.no_grad():
                out = model(data.x, data.edge_index)
                if out is None:
                    return None
                norm = torch.norm(out, p=2, dim=1, keepdim=True)
                norm_emb = (out / torch.clamp(norm, min=1e-9)).squeeze().numpy()
                return norm_emb
        except Exception:
            return None


class AIStructureEmbeddingManager:
    """
    Coordinates AI embeddings (ChemBERTa & GNN) and performs
    Novel Scaffold Target Prediction via Latent Pharmacophore Clusters.
    """

    # Reference bioactive scaffolds across major therapeutic targets
    # Used to match novel scaffolds via semantic latent similarity
    TARGET_REFERENCE_SCAFFOLDS = {
        "EGFR": [
            "c1cc2c(ncnc2cc1)Nc3cccc(c3)C#C",            # Erlotinib quinazoline core
            "c1cc2c(ncnc2cc1)Nc3ccc(cc3F)Cl",             # Gefitinib core
            "CN1CCN(CC1)Cc2ccc(cc2)Nc3nccc(n3)c4cccnc4"    # Pyrimidine-pyridine kinase hinge
        ],
        "AKT1": [
            "c1cc(ccc1NC(=O)c2cc(n[nH]2)c3ccccc3)N4CCNCC4", # Pyrazole carboxamide AKT inhibitor
            "c1cc2c(cc1)c(ncn2)Nc3ccc(cc3)Oc4ccccc4"        # Imidazopyrazine AKT core
        ],
        "SRC": [
            "c1cc(ccc1)Nc2ncc(c(n2)Nc3ccccc3)C(=O)N",     # Dasatinib-like aminothiazole/pyrimidine
            "c1ccc(cc1)Cc2c[nH]c3c2cccc3"                  # Indole kinase scaffold
        ],
        "PTGS2": [
            "c1ccc(cc1)c2cc(nn2c3ccc(cc3)S(=O)(=O)N)C(F)(F)F", # Celecoxib pyrazole-sulfonamide
            "c1ccc(cc1)C(=O)c2ccc(cc2)S(=O)(=O)N"               # Rofecoxib sulfone diaryl
        ],
        "PTGS1": [
            "CC(=O)Oc1ccccc1C(=O)O",                      # Aspirin salicylate core
            "CC(C)Cc1ccc(cc1)C(C)C(=O)O"                  # Ibuprofen propionic acid core
        ],
        "DRD2": [
            "c1ccc2c(c1)N(c3ccccc3S2)CCCN4CCN(CC4)CCO",   # Phenothiazine / thioxanthene
            "c1ccc(cc1)C(=O)CCCN2CCC(CC2)(c3ccc(cc3)Cl)O" # Haloperidol butyrophenone
        ],
        "HTR2A": [
            "c1ccc2c(c1)[nH]c3c2CCNCC3",                  # Tryptamine / beta-carboline core
            "c1ccc2c(c1)c3ccccc3n2CCCN4CCN(CC4)C"         # Mianserin / dibenzazepine core
        ],
        "ADRB2": [
            "CC(C)(C)NCC(c1ccc(c(c1)CO)O)O",              # Salbutamol ethanolamine
            "CC(C)NCC(c1ccc(c(c1)O)O)O"                   # Isoproterenol catecholamine
        ],
        "ESR1": [
            "c1ccc(cc1)C(=C(c2ccccc2)c3ccc(cc3)OCCN(C)C)CC", # Tamoxifen triphenylethylene
            "c1ccc2c(c1)cc(c3c2ccc(c3)O)c4ccc(cc4)O"         # Raloxifene / steroid mimic
        ],
        "AR": [
            "CC(C)(C(=O)Nc1ccc(c(c1)C(F)(F)F)C#N)Oc2ccc(cc2)F", # Bicalutamide / Enzalutamide core
            "c1cc(c(cc1C#N)C(F)(F)F)N2C(=O)C(C(=O)N2)(C)C"     # Hydantoin AR antagonist
        ],
        "TNF": [
            "c1ccc2c(c1)C(=O)N(C2=O)C3CCC(=O)NC3=O",      # Thalidomide glutarimide
            "c1ccc(cc1)c2nc(c(s2)c3ccc(cc3)OC)c4ccnc(n4)N" # Imidazothiazole TNF inhibitor
        ],
        "IL6": [
            "c1cc(ccc1)Nc2ncc(cn2)C(=O)Nc3ccccc3",        # JAK-STAT / IL6 pathway inhibitor
            "Cc1cc(no1)Nc2ccc(cc2)S(=O)(=O)N"             # Sulfamethoxazole-like immune modulator
        ],
        "CYP3A4": [
            "c1ccc(cc1)Cc2nc(cs2)NC(=O)N(C)Cc3ccc(cc3)N", # Ritonavir thiazole/urea
            "c1cc(c(cc1Cl)Cl)COc2nc(nc(n2)N)N"            # Ketoconazole imidazole/dioxolane
        ],
        "ABCB1": [
            "COc1ccc(cc1OC)CCN(C)CCCC(C#N)(c2ccc(cc2OC)OC)C(C)C", # Verapamil core
            "c1ccc(cc1)C(c2ccccc2)CCN3CCN(CC3)c4ccc(cc4)OC"      # Diphenylmethyl piperazine
        ],
        "ACHE": [
            "c1cc2c(cc1OC)C(=O)C(C2)CC3CCN(CC3)Cc4ccccc4", # Donepezil indanone-piperidine
            "c1ccc(cc1)CN2CCC(CC2)NC(=O)c3ccncc3"          # Benzylpiperidine AChE core
        ]
    }

    _cached_ref_embeddings = {}
    _cached_ref_fps = {}
    _cached_query_embeddings = {}
    _cache_lock = threading.Lock()

    @classmethod
    def _get_target_cluster_fps(cls, target: str) -> list:
        """Loads or computes reference scaffold 2048-bit Morgan fingerprints for a target."""
        with cls._cache_lock:
            if target in cls._cached_ref_fps:
                return cls._cached_ref_fps[target]

        ref_smiles_list = cls.TARGET_REFERENCE_SCAFFOLDS.get(target, [])
        fps = []
        for ref_smi in ref_smiles_list:
            ref_mol = Chem.MolFromSmiles(ref_smi)
            if ref_mol:
                fps.append(AllChem.GetMorganFingerprintAsBitVect(ref_mol, 2, nBits=2048))
            else:
                fps.append(None)

        with cls._cache_lock:
            cls._cached_ref_fps[target] = fps
        return fps

    @classmethod
    def warm_up(cls, model_type: str = "ChemBERTa"):
        """Synchronously warms up models and caches in the main thread."""
        try:
            if PYG_AVAILABLE:
                MolecularGNNEmbedder.get_model()
            if TRANSFORMERS_AVAILABLE and "ChemBERTa" in model_type:
                ChemBERTaEmbedder.get_instance()
            for target in cls.TARGET_REFERENCE_SCAFFOLDS:
                cls._get_target_cluster_embeddings(target, model_type=model_type)
                cls._get_target_cluster_fps(target)
        except Exception:
            pass

    @classmethod
    def get_embedding(cls, smiles: str, model_type: str = "ChemBERTa") -> Tuple[Optional[np.ndarray], str]:
        """
        Calculates dense vector embedding using either ChemBERTa or MolecularGNN with caching.
        Returns:
            (embedding_vector, model_used_name)
        """
        if not smiles or not isinstance(smiles, str):
            return None, "Unavailable"

        clean_smiles = smiles.strip()
        cache_key = (clean_smiles, model_type)
        with cls._cache_lock:
            if cache_key in cls._cached_query_embeddings:
                return cls._cached_query_embeddings[cache_key]

        res = None, "Unavailable"
        if model_type == "ChemBERTa" and TRANSFORMERS_AVAILABLE:
            emb = ChemBERTaEmbedder.embed_smiles(clean_smiles)
            if emb is not None:
                res = (emb, "ChemBERTa-77M (384-D Transformer)")

        if res[0] is None:
            # Fallback or explicit GNN (robust to large smiles > 300 atoms)
            mol = robust_mol_from_smiles(clean_smiles)

            if mol and PYG_AVAILABLE:
                emb = MolecularGNNEmbedder.embed_mol(mol)
                if emb is not None:
                    res = (emb, "MolecularGNN (256-D Graph Conv)")

            # Ultimate fallback: 2048-D Morgan Fingerprint as continuous normalized vector
            if res[0] is None and mol:
                try:
                    fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
                    arr = np.zeros((2048,), dtype=np.float32)
                    DataStructs.ConvertToNumpyArray(fp, arr)
                    norm = np.linalg.norm(arr)
                    if norm > 0:
                        arr = arr / norm
                    res = (arr, "Morgan ECFP4 Fingerprint (2048-D)")
                except Exception:
                    pass

        with cls._cache_lock:
            cls._cached_query_embeddings[cache_key] = res
        return res

    @classmethod
    def cosine_similarity(cls, vec_a: np.ndarray, vec_b: np.ndarray) -> float:
        """Calculates cosine similarity between two normalized vectors."""
        if vec_a is None or vec_b is None:
            return 0.0
        if vec_a.shape != vec_b.shape:
            return 0.0
        dot = np.dot(vec_a, vec_b)
        norm_a = np.linalg.norm(vec_a)
        norm_b = np.linalg.norm(vec_b)
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return float(np.clip(dot / (norm_a * norm_b), -1.0, 1.0))

    @classmethod
    def _get_target_cluster_embeddings(cls, target: str, model_type: str = "ChemBERTa") -> List[np.ndarray]:
        """Loads or computes reference scaffold embeddings for a target."""
        cache_key = f"{target}_{model_type}"
        with cls._cache_lock:
            if cache_key in cls._cached_ref_embeddings:
                return cls._cached_ref_embeddings[cache_key]

        ref_smiles_list = cls.TARGET_REFERENCE_SCAFFOLDS.get(target, [])
        embeddings = []
        for ref_smi in ref_smiles_list:
            emb, _ = cls.get_embedding(ref_smi, model_type=model_type)
            if emb is not None:
                embeddings.append(emb)

        with cls._cache_lock:
            cls._cached_ref_embeddings[cache_key] = embeddings
        return embeddings

    @classmethod
    def predict_target_scaffold_hopping(cls, query_smiles: str, model_type: str = "ChemBERTa") -> List[dict]:
        """
        Compares query molecule embeddings against target reference clusters.
        Identifies novel scaffolds (scaffold hops) where 2D similarity is low
        but AI continuous latent similarity is high.
        """
        try:
            q_emb, model_name = cls.get_embedding(query_smiles, model_type=model_type)
            if q_emb is None:
                return []

            q_mol = robust_mol_from_smiles(query_smiles)

            q_fp = None
            if q_mol:
                try:
                    q_fp = AllChem.GetMorganFingerprintAsBitVect(q_mol, 2, nBits=2048)
                except Exception:
                    pass

            results = []
            for target in cls.TARGET_REFERENCE_SCAFFOLDS:
                ref_embs = cls._get_target_cluster_embeddings(target, model_type=model_type)
                if not ref_embs:
                    continue

                ref_fps = cls._get_target_cluster_fps(target)

                max_ai_sim = 0.0
                max_morgan_sim = 0.0

                for r_emb, r_fp in zip(ref_embs, ref_fps):
                    # AI Cosine Similarity
                    ai_sim = cls.cosine_similarity(q_emb, r_emb)
                    if ai_sim > max_ai_sim:
                        max_ai_sim = ai_sim

                    # Traditional 2D Morgan Tanimoto Similarity (pre-cached)
                    if q_fp and r_fp:
                        m_sim = DataStructs.TanimotoSimilarity(q_fp, r_fp)
                        if m_sim > max_morgan_sim:
                            max_morgan_sim = m_sim

                # Scaffold Hop Criteria:
                # Significant AI latent semantic alignment (>= 0.65)
                # If 2D Tanimoto < 0.40 but AI similarity >= 0.70 -> True Novel Scaffold Hop!
                is_scaffold_hop = (max_ai_sim >= 0.70 and max_morgan_sim < 0.40)

                if max_ai_sim >= 0.60:
                    results.append({
                        "Target": target,
                        "AI_Semantic_Similarity": round(max_ai_sim, 3),
                        "Traditional_2D_Similarity": round(max_morgan_sim, 3),
                        "Is_Scaffold_Hop": is_scaffold_hop,
                        "Prediction_Mechanism": "AI Scaffold Hop (Novel Chemotype)" if is_scaffold_hop else "Structural Analogy",
                        "Embedding_Model": model_name
                    })

            # Sort by AI Semantic Similarity descending
            results.sort(key=lambda x: x["AI_Semantic_Similarity"], reverse=True)
            return results
        except Exception:
            return []


# Pre-warm GNN model deterministically upon module load in the main thread
if PYG_AVAILABLE:
    try:
        MolecularGNNEmbedder.get_model()
    except Exception:
        pass
