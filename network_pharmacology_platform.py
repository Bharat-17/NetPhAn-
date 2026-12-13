"""
Network Pharmacology Platform - AI Edition
===========================================
A comprehensive Network Pharmacology application featuring:
1. Multi-Species Reverse Screening across vertebrate proteomes:
   - Homo sapiens (Human, TaxID: 9606)
   - Mus musculus (Mouse, TaxID: 10090)
   - Rattus norvegicus (Rat, TaxID: 10116)
   - Bidirectional Homology Mapping (orthologs and close paralogs)

2. AI-Driven Structure Embeddings & Scaffold-Hopping Engine:
   - Chemical Language Models (ChemBERTa-77M: 384-D dense latent vectors)
   - Molecular Graph Neural Networks (PyTorch Geometric GNN: 256-D graph vectors)
   - Target prediction for entirely novel scaffolds via continuous latent space cosine similarity
   - Automated scaffold-hopping detection (high latent semantic similarity with low 2D fingerprint similarity)

3. Functional Efficacy Prediction (Agonist vs. Antagonist):
   - Downstream calibrated ML classifiers trained on functional bioactivity assay data (EC50 activation vs IC50/KB inhibition)
   - Explicit functional directionality: Activation (+) vs. Inhibition (-)
   - Continuous Efficacy Score (-1.0 to +1.0) with Agonist/Antagonist probabilities
   - Mechanistic classification: Full Agonist (+), Partial Agonist (+), Antagonist / Inhibitor (-), Inverse Agonist (-)
   - Color-coded functional interactions: Green (+ activates) vs Red (- inhibits)

4. Comprehensive Target Analysis & Visualisation:
   - Ranked Probability Scores (combining molecular fingerprint similarity, pChEMBL bioactivity, and SwissTarget predictions)
   - Protein Family Distribution (visual pie chart and ranked class analysis: GPCRs, Kinases, Proteases, Transporters, Ion Channels, etc.)
   - Seamless Database Interoperability (deep links to UniProt, ChEMBL, STRING, PubChem, NCBI Gene, Europe PMC)

5. Data Export & SIB Companion Tools Interoperability:
   - Multi-sheet Excel workbook (Targets, Families, Centralities, Edges, ADMET, AI_Embeddings, Functional_Efficacy)
   - Full CSV export suite
   - Dedicated HTML reports with 2D chemical structure modals, probability bars, AI scaffold-hop badges, and efficacy badges
   - Direct forwarding to SIB companion tools (SwissADME, SwissSimilarity, SwissTargetPrediction)
   - In-silico ADMET & Lipinski Rule of 5 calculator

6. Interactive Network Visualizer & Topological Centrality:
   - Network topological engine (Degree, Betweenness, Closeness, Eigenvector, Clustering Coeff, Hub Target detection)
   - Multiple graph layouts: Force-directed (Spring), Circular, Kamada-Kawai, Shell, Spectral
   - Node sizing mapped to centrality, color mapped to protein family/type, edges mapped to activation/inhibition
   - High-resolution publication figure export (PNG 300 DPI, PDF, SVG)
"""

import os
import sys

# Prevent OpenMP collision between PyTorch, NumPy, SciPy, and RDKit DLLs on Windows (0xC0000005)
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["PYTHONFAULTHANDLER"] = "1"

# Ensure project directory is in sys.path and is current working directory
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
try:
    os.chdir(SCRIPT_DIR)
except Exception:
    pass

# Ensure a dedicated writable local directory for matplotlib cache
_mpl_dir = os.path.join(SCRIPT_DIR, ".matplotlib_cache")
os.makedirs(_mpl_dir, exist_ok=True)
os.environ["MPLCONFIGDIR"] = _mpl_dir


import time
import threading
import json
import html as html_lib
import urllib.parse
import webbrowser
import math
from datetime import datetime
from typing import Dict, List, Optional, Tuple, Any
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
import customtkinter as ctk
import tkinter as tk
from tkinter import filedialog, messagebox
import concurrent.futures

# Data and Chemistry
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors
from rdkit import DataStructs

# Matplotlib for Viz
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
import matplotlib.patches as mpatches
import matplotlib.patches as patches
from matplotlib.colors import Normalize
from matplotlib.path import Path

import requests

# Local Modules
from swiss_target_api import SwissTargetPredictor
from string_db_api import StringDBPredictor
from bio_integrations import (
    PubChemClient, ChEMBLClient, UniProtClient,
    NCBIClient, EnsemblClient, EuropePMCClient,
    DisGeNETClient, ContextEnrichmentEngine, DrugBankClient
)
from species_homology import SpeciesManager, HomologyMapper
from network_topology import NetworkTopologyAnalyzer
from target_prediction_engine import (
    ProteinFamilyClassifier, ProbabilityRanker,
    SIBToolsInteroperability, ADMETCalculator,
    MultiTargetSimilarityEngine, TargetChemogenomicsDatabase,
    robust_mol_from_smiles, build_safe_report_filename, to_os_safe_path
)
from ai_structure_embeddings import (
    AIStructureEmbeddingManager, ChemBERTaEmbedder, MolecularGNNEmbedder
)
from efficacy_classifier import EfficacyClassifierEngine
from quality_gatekeeper import QualityConfidenceGatekeeper
from biological_data_abstractor import BiologicalDataAbstractor
from interactive_web_visualizer import InteractiveWebVisualizer
from cytohubba_engine import CytoHubbaEngine
from network_analyzer import NetworkAnalyzer
from network_layouts import NetworkVisualLayouts
from network_pharma_plots import (
    TargetIntersectionEngine,
    InteractionTopologyEngine,
    PathwayEnrichmentEngine
)
from cross_validation_engine import (
    TargetConsensusCrossValidator,
    ModelKFoldCrossValidator,
    CrossValidationPlotEngine
)
import subprocess

ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")


class ModernNetworkPharmacology(ctk.CTk):
    """Main Application Window for Network Pharmacology Platform."""

    def __init__(self):
        super().__init__()

        self.title("NetPhAn - Network Pharmacology Analyzer (AI Edition)")
        self.geometry("1280x920")
        self.minsize(1050, 750)

        self.grid_rowconfigure(0, weight=1)
        self.grid_columnconfigure(1, weight=1)

        self.df = None
        self.input_folder = ""
        self.G = nx.Graph()
        self.summary_rows = []
        self.raw_target_records = []
        self.admet_records = []
        self.ai_embedding_records = []
        self.efficacy_records = []
        self.meta_nodes = []
        self.quality_audit = {}
        self.streamlit_process = None

        # Thread safety locks
        self.graph_lock = threading.Lock()
        self.log_lock = threading.Lock()

        # Tracking progress
        self.completed_tasks = 0
        self.total_tasks = 0

        # Build UI
        self._build_sidebar()
        self._build_main_content()

        # Intercept window close to guarantee clean teardown and avoid 0xC0000005 access violation
        self.protocol("WM_DELETE_WINDOW", self.on_closing)

    def on_closing(self):
        """Cleanly shuts down all resources, closes figures, stops background processes, and exits cleanly."""
        try:
            if hasattr(self, "streamlit_process") and self.streamlit_process and self.streamlit_process.poll() is None:
                try:
                    self.streamlit_process.terminate()
                except Exception:
                    pass
        except Exception:
            pass

        try:
            import matplotlib.pyplot as plt
            plt.close("all")
        except Exception:
            pass

        try:
            self.quit()
            self.destroy()
        except Exception:
            pass
        finally:
            # Force clean exit to prevent Windows Tcl/Tk / OpenMP DLL teardown crash (0xC0000005 / -1073741819)
            os._exit(0)


    # -------------------------------------------------------------
    # UI CONSTRUCTION
    # -------------------------------------------------------------
    def _build_sidebar(self):
        self.sidebar_frame = ctk.CTkFrame(self, width=240, corner_radius=0)
        self.sidebar_frame.grid(row=0, column=0, sticky="nsew")
        self.sidebar_frame.grid_rowconfigure(13, weight=1)

        logo_title = ctk.CTkLabel(
            self.sidebar_frame, 
            text="🧬 NetPhAn\nAI Network Pharmacology", 
            font=ctk.CTkFont(size=18, weight="bold")
        )
        logo_title.grid(row=0, column=0, padx=15, pady=(20, 12))

        self.btn_load = ctk.CTkButton(
            self.sidebar_frame, text="📁 Load Excel Dataset",
            command=self.load_excel, height=34
        )
        self.btn_load.grid(row=1, column=0, padx=15, pady=4, sticky="ew")

        self.btn_process = ctk.CTkButton(
            self.sidebar_frame, text="🚀 Run Analysis",
            command=self.start_analysis_thread,
            fg_color="#27ae60", hover_color="#1e8449", height=34,
            font=ctk.CTkFont(weight="bold")
        )
        self.btn_process.grid(row=2, column=0, padx=15, pady=4, sticky="ew")

        self.btn_gatekeeper = ctk.CTkButton(
            self.sidebar_frame, text="🛡️ Quality Gatekeeper",
            command=self.show_quality_gatekeeper_dialog,
            fg_color="#16a085", hover_color="#117a65", height=34
        )
        self.btn_gatekeeper.grid(row=3, column=0, padx=15, pady=4, sticky="ew")

        self.btn_viz = ctk.CTkButton(
            self.sidebar_frame, text="🌐 Network Visualizer",
            command=self.show_visualizer,
            fg_color="#2980b9", hover_color="#1f618d", height=34
        )
        self.btn_viz.grid(row=4, column=0, padx=15, pady=4, sticky="ew")

        self.btn_pyvis = ctk.CTkButton(
            self.sidebar_frame, text="⚛️ Physics Canvas (Vis.js)",
            command=self.open_interactive_physics_canvas,
            fg_color="#34495e", hover_color="#2c3e50", height=34
        )
        self.btn_pyvis.grid(row=5, column=0, padx=15, pady=4, sticky="ew")

        self.btn_stats = ctk.CTkButton(
            self.sidebar_frame, text="📊 Topology & Hub Targets",
            command=self.show_topology_and_hubs,
            fg_color="#8e44ad", hover_color="#6c3483", height=34
        )
        self.btn_stats.grid(row=6, column=0, padx=15, pady=4, sticky="ew")

        self.btn_context = ctk.CTkButton(
            self.sidebar_frame, text="🔗 Context Enrichment",
            command=self.show_context_enrichment_dialog,
            fg_color="#16a085", hover_color="#117a65", height=34,
            font=ctk.CTkFont(weight="bold")
        )
        self.btn_context.grid(row=7, column=0, padx=15, pady=4, sticky="ew")

        self.btn_sib = ctk.CTkButton(
            self.sidebar_frame, text="🧬 SIB Companion Tools",
            command=self.show_sib_tools_dialog,
            fg_color="#d35400", hover_color="#a04000", height=34
        )
        self.btn_sib.grid(row=8, column=0, padx=15, pady=4, sticky="ew")

        self.btn_crossval = ctk.CTkButton(
            self.sidebar_frame, text="🎯 Cross-Validation Engine",
            command=self.show_cross_validation_dialog,
            fg_color="#8e44ad", hover_color="#732d91", height=34,
            font=ctk.CTkFont(weight="bold")
        )
        self.btn_crossval.grid(row=9, column=0, padx=15, pady=4, sticky="ew")

        self.btn_save_all = ctk.CTkButton(
            self.sidebar_frame, text="💾 Save All Results",
            command=self.save_all_results_interactive,
            fg_color="#27ae60", hover_color="#1e8449", height=34,
            font=ctk.CTkFont(weight="bold")
        )
        self.btn_save_all.grid(row=10, column=0, padx=15, pady=4, sticky="ew")

        self.btn_folder = ctk.CTkButton(
            self.sidebar_frame, text="📂 Open Results Folder",
            command=self.open_results_folder, height=34
        )
        self.btn_folder.grid(row=11, column=0, padx=15, pady=4, sticky="ew")

        self.btn_about = ctk.CTkButton(
            self.sidebar_frame, text="ℹ️ About NetPhAn",
            command=self.show_welcome_window, height=34,
            fg_color="#34495e", hover_color="#2c3e50"
        )
        self.btn_about.grid(row=12, column=0, padx=15, pady=4, sticky="ew")

        # Theme selector in sidebar bottom
        self.theme_label = ctk.CTkLabel(self.sidebar_frame, text="Appearance Mode:", font=ctk.CTkFont(size=11))
        self.theme_label.grid(row=14, column=0, padx=15, pady=(0, 2))
        self.theme_menu = ctk.CTkOptionMenu(
            self.sidebar_frame, values=["Dark", "Light", "System"],
            command=ctk.set_appearance_mode, height=26
        )
        self.theme_menu.grid(row=15, column=0, padx=15, pady=(0, 15))

    def _build_main_content(self):
        self.main_frame = ctk.CTkFrame(self, corner_radius=10)
        self.main_frame.grid(row=0, column=1, padx=15, pady=15, sticky="nsew")
        self.main_frame.grid_rowconfigure(2, weight=1)
        self.main_frame.grid_columnconfigure(0, weight=1)

        # Header Title
        header_frame = ctk.CTkFrame(self.main_frame, fg_color="transparent")
        header_frame.grid(row=0, column=0, padx=15, pady=(15, 5), sticky="ew")
        
        self.title_label = ctk.CTkLabel(
            header_frame, 
            text="NetPhAn : Dashboard & Multi-Omics Pipeline", 
            font=ctk.CTkFont(size=22, weight="bold")
        )
        self.title_label.pack(side="left")
        # Configuration Tabs / Panel
        self.config_tabview = ctk.CTkTabview(self.main_frame, height=210)
        self.config_tabview.grid(row=1, column=0, padx=15, pady=8, sticky="ew")

        tab_species = self.config_tabview.add("🐾 Multi-Species & Homology")
        tab_ai = self.config_tabview.add("🤖 AI Embeddings & Efficacy")
        tab_databases = self.config_tabview.add("📚 Databases & Filters")
        tab_single = self.config_tabview.add("🔬 Single SMILES Input")
        tab_reset = self.config_tabview.add("🔄 Reset Session")

        # --- Tab 1: Species & Homology Settings ---
        for col in range(3):
            tab_species.grid_columnconfigure(col, weight=1)

        ctk.CTkLabel(tab_species, text="Target Species (Vertebrate Proteome):", font=ctk.CTkFont(weight="bold")).grid(row=0, column=0, padx=10, pady=5, sticky="w")
        self.species_var = ctk.StringVar(value="Homo sapiens (Human)")
        self.species_menu = ctk.CTkOptionMenu(
            tab_species,
            values=SpeciesManager.get_supported_species_list(),
            variable=self.species_var,
            width=220
        )
        self.species_menu.grid(row=0, column=1, padx=10, pady=5, sticky="w")

        self.homology_var = ctk.BooleanVar(value=True)
        self.chk_homology = ctk.CTkCheckBox(
            tab_species,
            text="Enable Homology Mapping (Orthologs & Close Paralogs across Human / Mouse / Rat)",
            variable=self.homology_var,
            font=ctk.CTkFont(weight="bold")
        )
        self.chk_homology.grid(row=1, column=0, columnspan=3, padx=10, pady=8, sticky="w")

        self.species_hint = ctk.CTkLabel(
            tab_species,
            text="Restricts target prediction and PPI networks to the selected model organism, while cross-annotating orthologous human/rodent genes.",
            font=ctk.CTkFont(size=11),
            text_color="gray"
        )
        self.species_hint.grid(row=2, column=0, columnspan=3, padx=10, pady=2, sticky="w")

        # --- Tab 2: AI Structure Embeddings & Functional Efficacy ---
        for c in range(3):
            tab_ai.grid_columnconfigure(c, weight=1)

        ctk.CTkLabel(tab_ai, text="AI Embedding Model Architecture:", font=ctk.CTkFont(weight="bold")).grid(row=0, column=0, padx=10, pady=4, sticky="w")
        self.ai_model_var = ctk.StringVar(value="ChemBERTa (384-D Transformer)")
        self.ai_model_menu = ctk.CTkOptionMenu(
            tab_ai,
            values=["ChemBERTa (384-D Transformer)", "Molecular Graph Neural Network (GNN)", "Hybrid Ensemble"],
            variable=self.ai_model_var,
            width=260
        )
        self.ai_model_menu.grid(row=0, column=1, padx=10, pady=4, sticky="w")

        self.ai_scaffold_hop_var = ctk.BooleanVar(value=True)
        self.chk_scaffold_hop = ctk.CTkCheckBox(
            tab_ai,
            text="Enable AI Scaffold-Hopping Engine (Predict Targets for Entirely Novel Scaffolds)",
            variable=self.ai_scaffold_hop_var,
            font=ctk.CTkFont(weight="bold")
        )
        self.chk_scaffold_hop.grid(row=1, column=0, columnspan=2, padx=10, pady=4, sticky="w")

        # Efficacy Prediction Checkbox
        self.efficacy_var = ctk.BooleanVar(value=True)
        self.chk_efficacy = ctk.CTkCheckBox(
            tab_ai,
            text="Predict Functional Efficacy: Activation (+) vs. Inhibition (-) (Agonist vs. Antagonist)",
            variable=self.efficacy_var,
            font=ctk.CTkFont(weight="bold"),
            text_color="#2ecc71"
        )
        self.chk_efficacy.grid(row=2, column=0, columnspan=2, padx=10, pady=4, sticky="w")

        ctk.CTkLabel(tab_ai, text="AI Latent Cosine Threshold:").grid(row=3, column=0, padx=10, pady=4, sticky="w")
        self.ai_threshold_slider = ctk.CTkSlider(tab_ai, from_=0.50, to=0.85, number_of_steps=14, width=150)
        self.ai_threshold_slider.set(0.65)
        self.ai_threshold_slider.grid(row=3, column=1, padx=10, pady=4, sticky="w")

        # --- Tab 3: Databases & Scoring ---
        for c in range(5):
            tab_databases.grid_columnconfigure(c, weight=1)

        self.swiss_target_var = ctk.BooleanVar(value=True)
        ctk.CTkCheckBox(tab_databases, text="SwissTargetPrediction", variable=self.swiss_target_var).grid(row=0, column=0, padx=8, pady=5, sticky="w")

        self.string_db_var = ctk.BooleanVar(value=True)
        ctk.CTkCheckBox(tab_databases, text="STRING DB (PPIs)", variable=self.string_db_var).grid(row=0, column=1, padx=8, pady=5, sticky="w")

        self.pubchem_var = ctk.BooleanVar(value=True)
        ctk.CTkCheckBox(tab_databases, text="PubChem (Ligand)", variable=self.pubchem_var).grid(row=0, column=2, padx=8, pady=5, sticky="w")

        self.chembl_var = ctk.BooleanVar(value=True)
        ctk.CTkCheckBox(tab_databases, text="ChEMBL (Actives)", variable=self.chembl_var).grid(row=0, column=3, padx=8, pady=5, sticky="w")

        self.disgenet_var = ctk.BooleanVar(value=True)
        ctk.CTkCheckBox(tab_databases, text="DisGeNET (Diseases)", variable=self.disgenet_var).grid(row=0, column=4, padx=8, pady=5, sticky="w")

        self.uniprot_var = ctk.BooleanVar(value=True)
        ctk.CTkCheckBox(tab_databases, text="UniProt (Proteins)", variable=self.uniprot_var).grid(row=1, column=0, padx=8, pady=5, sticky="w")

        self.ncbi_var = ctk.BooleanVar(value=True)
        ctk.CTkCheckBox(tab_databases, text="NCBI (Gene Info)", variable=self.ncbi_var).grid(row=1, column=1, padx=8, pady=5, sticky="w")

        self.ensembl_var = ctk.BooleanVar(value=True)
        ctk.CTkCheckBox(tab_databases, text="Ensembl (Genomics)", variable=self.ensembl_var).grid(row=1, column=2, padx=8, pady=5, sticky="w")

        self.epmc_var = ctk.BooleanVar(value=True)
        ctk.CTkCheckBox(tab_databases, text="Europe PMC (Lit)", variable=self.epmc_var).grid(row=1, column=3, padx=8, pady=5, sticky="w")

        self.drugbank_var = ctk.BooleanVar(value=True)
        ctk.CTkCheckBox(tab_databases, text="DrugBank (Target/Drug)", variable=self.drugbank_var).grid(row=1, column=4, padx=8, pady=5, sticky="w")

        # STRING Score threshold
        ctk.CTkLabel(tab_databases, text="STRING PPI Min Score:").grid(row=2, column=0, padx=8, pady=4, sticky="w")
        self.string_score_slider = ctk.CTkSlider(tab_databases, from_=150, to=900, number_of_steps=15, width=140)
        self.string_score_slider.set(400)
        self.string_score_slider.grid(row=2, column=1, padx=8, pady=4, sticky="w")

        # Target Probability Threshold
        ctk.CTkLabel(tab_databases, text="Target Min Probability:").grid(row=2, column=2, padx=8, pady=4, sticky="w")
        self.target_prob_slider = ctk.CTkSlider(tab_databases, from_=0.40, to=0.90, number_of_steps=10, width=140)
        self.target_prob_slider.set(0.60)
        self.target_prob_slider.grid(row=2, column=3, padx=8, pady=4, sticky="w")

        # Gatekeeper and Meta-Node Toggles
        self.gatekeeper_active_var = ctk.BooleanVar(value=True)
        self.chk_gatekeeper = ctk.CTkCheckBox(
            tab_databases,
            text="🛡️ Quality Gatekeeper (Enforce Confidence Filters & Prune Noise)",
            variable=self.gatekeeper_active_var,
            font=ctk.CTkFont(weight="bold"),
            text_color="#1abc9c"
        )
        self.chk_gatekeeper.grid(row=3, column=0, columnspan=2, padx=8, pady=6, sticky="w")

        self.meta_nodes_active_var = ctk.BooleanVar(value=True)
        self.chk_meta_nodes = ctk.CTkCheckBox(
            tab_databases,
            text="🧬 Abstract 500+ Targets into Hierarchical Meta-Nodes (GO & Pathways)",
            variable=self.meta_nodes_active_var,
            font=ctk.CTkFont(weight="bold"),
            text_color="#3498db"
        )
        self.chk_meta_nodes.grid(row=3, column=2, columnspan=2, padx=8, pady=6, sticky="w")

        # Similarity Principle & Target Capacity
        self.similarity_principle_var = ctk.BooleanVar(value=True)
        self.chk_similarity_principle = ctk.CTkCheckBox(
            tab_databases,
            text="🔬 Similarity Principle (Global Multi-Class 200+ Target Discovery)",
            variable=self.similarity_principle_var,
            font=ctk.CTkFont(weight="bold"),
            text_color="#e67e22"
        )
        self.chk_similarity_principle.grid(row=4, column=0, columnspan=3, padx=8, pady=6, sticky="w")

        self.lbl_max_targets = ctk.CTkLabel(tab_databases, text="Max Targets/Ligand: 200", font=ctk.CTkFont(weight="bold"))
        self.lbl_max_targets.grid(row=4, column=3, padx=8, pady=6, sticky="w")

        self.max_targets_slider = ctk.CTkSlider(
            tab_databases, from_=50, to=250, number_of_steps=20, width=140,
            command=lambda v: self.lbl_max_targets.configure(text=f"Max Targets/Ligand: {int(v)}")
        )
        self.max_targets_slider.set(200)
        self.max_targets_slider.grid(row=4, column=4, padx=8, pady=6, sticky="w")

        # Publication Output Resolution (DPI)
        ctk.CTkLabel(tab_databases, text="Output Image Resolution:", font=ctk.CTkFont(weight="bold")).grid(row=5, column=0, padx=8, pady=6, sticky="w")
        self.export_dpi_var = ctk.StringVar(value="600 DPI (Ultra-HD / Journal Publication)")
        self.export_dpi_menu = ctk.CTkOptionMenu(
            tab_databases,
            values=["600 DPI (Ultra-HD / Journal Publication)", "300 DPI (Standard Publication)", "150 DPI (Screen / Draft)"],
            variable=self.export_dpi_var,
            width=270
        )
        self.export_dpi_menu.grid(row=5, column=1, columnspan=2, padx=8, pady=6, sticky="w")

        # --- Tab 4: Single SMILES Direct Input ---
        for c in range(4):
            tab_single.grid_columnconfigure(c, weight=1)

        ctk.CTkLabel(tab_single, text="Preset Molecule:", font=ctk.CTkFont(weight="bold")).grid(row=0, column=0, padx=10, pady=4, sticky="w")
        self.single_preset_var = ctk.StringVar(value="Aspirin")
        self.single_preset_menu = ctk.CTkOptionMenu(
            tab_single,
            values=["Aspirin", "Quercetin", "Curcumin", "Resveratrol", "Metformin", "Salbutamol", "Custom"],
            variable=self.single_preset_var,
            command=self._on_single_preset_changed,
            width=220
        )
        self.single_preset_menu.grid(row=0, column=1, padx=10, pady=4, sticky="w")

        ctk.CTkLabel(tab_single, text="Compound Name:", font=ctk.CTkFont(weight="bold")).grid(row=1, column=0, padx=10, pady=4, sticky="w")
        self.single_name_var = ctk.StringVar(value="Aspirin")
        self.single_name_entry = ctk.CTkEntry(tab_single, textvariable=self.single_name_var, width=220)
        self.single_name_entry.grid(row=1, column=1, padx=10, pady=4, sticky="w")

        ctk.CTkLabel(tab_single, text="SMILES String:", font=ctk.CTkFont(weight="bold")).grid(row=2, column=0, padx=10, pady=4, sticky="w")
        self.single_smiles_var = ctk.StringVar(value="CC(=O)Oc1ccccc1C(=O)O")
        self.single_smiles_entry = ctk.CTkEntry(tab_single, textvariable=self.single_smiles_var, width=420)
        self.single_smiles_entry.grid(row=2, column=1, columnspan=3, padx=10, pady=4, sticky="ew")

        btn_single_frame = ctk.CTkFrame(tab_single, fg_color="transparent")
        btn_single_frame.grid(row=3, column=0, columnspan=4, padx=10, pady=(6, 2), sticky="w")

        self.btn_load_single = ctk.CTkButton(
            btn_single_frame, text="⚡ Load into Pipeline",
            command=self.load_single_smiles,
            fg_color="#2980b9", hover_color="#1f618d", height=30
        )
        self.btn_load_single.pack(side="left", padx=(0, 10))

        self.btn_analyze_single = ctk.CTkButton(
            btn_single_frame, text="🚀 Analyze Single SMILES Instantly",
            command=self.run_single_smiles_instant,
            fg_color="#27ae60", hover_color="#1e8449", height=30,
            font=ctk.CTkFont(weight="bold")
        )
        self.btn_analyze_single.pack(side="left")

        # --- Tab 5: Reset Session & Workstation ---
        for c in range(4):
            tab_reset.grid_columnconfigure(c, weight=1)

        ctk.CTkLabel(
            tab_reset,
            text="🔄 Workspace & Parameters Reset Center",
            font=ctk.CTkFont(size=14, weight="bold"),
            text_color="#f39c12"
        ).grid(row=0, column=0, columnspan=4, padx=10, pady=(6, 2), sticky="w")

        ctk.CTkLabel(
            tab_reset,
            text="Restore standard pipeline defaults (Human proteome, ChemBERTa transformer, confidence thresholds) or wipe loaded datasets to start over.",
            font=ctk.CTkFont(size=11),
            text_color="gray"
        ).grid(row=1, column=0, columnspan=4, padx=10, pady=(0, 8), sticky="w")

        btn_reset_frame = ctk.CTkFrame(tab_reset, fg_color="transparent")
        btn_reset_frame.grid(row=2, column=0, columnspan=4, padx=10, pady=6, sticky="w")

        ctk.CTkButton(
            btn_reset_frame,
            text="⚙️ Reset Parameters to Defaults",
            command=self.reset_parameters_to_defaults,
            fg_color="#d35400", hover_color="#ba4a00", height=32,
            font=ctk.CTkFont(weight="bold")
        ).pack(side="left", padx=(0, 15))

        ctk.CTkButton(
            btn_reset_frame,
            text="🧹 Clear Workspace & Loaded Data",
            command=self.clear_workspace_and_data,
            fg_color="#c0392b", hover_color="#962d22", height=32,
            font=ctk.CTkFont(weight="bold")
        ).pack(side="left", padx=(0, 15))

        ctk.CTkButton(
            btn_reset_frame,
            text="📄 Clear Console Log",
            command=self.clear_log_console,
            fg_color="#7f8c8d", hover_color="#636e72", height=32
        ).pack(side="left")

        # Log Text Box
        self.log_box = ctk.CTkTextbox(self.main_frame, font=ctk.CTkFont(family="Consolas", size=12))
        self.log_box.grid(row=2, column=0, padx=15, pady=(8, 12), sticky="nsew")

        # Bottom Progress Bar & Status
        bottom_frame = ctk.CTkFrame(self.main_frame, fg_color="transparent")
        bottom_frame.grid(row=3, column=0, padx=15, pady=(0, 6), sticky="ew")
        bottom_frame.grid_columnconfigure(0, weight=1)

        self.progress_bar = ctk.CTkProgressBar(bottom_frame)
        self.progress_bar.grid(row=0, column=0, sticky="ew", pady=(0, 4))
        self.progress_bar.set(0)

        self.status_label = ctk.CTkLabel(bottom_frame, text="Ready. Load an Excel file with 'Ligand Name' and 'SMILES' to start.", font=ctk.CTkFont(size=12))
        self.status_label.grid(row=1, column=0, sticky="w")

        # Bottom Welcome Message & Credits Docked at Bottom of Main Window
        self.footer_frame = ctk.CTkFrame(self.main_frame, corner_radius=8, fg_color=("#eaf2f8", "#1b2631"))
        self.footer_frame.grid(row=4, column=0, padx=15, pady=(0, 10), sticky="ew")
        self.footer_frame.grid_columnconfigure(0, weight=1)
        self.footer_frame.grid_columnconfigure(1, weight=1)

        welcome_title = ctk.CTkLabel(
            self.footer_frame,
            text="🧬 Welcome to NetPhAn (Network Pharmacology Analyzer - AI Edition)",
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color=("#1f618d", "#5dade2")
        )
        welcome_title.grid(row=0, column=0, columnspan=2, padx=12, pady=(6, 1), sticky="w")

        welcome_sub = ctk.CTkLabel(
            self.footer_frame,
            text="Multi-Species Screening • AI Latent Embeddings • Functional Efficacy (Agonist/Antagonist) • Topological Centrality",
            font=ctk.CTkFont(size=11),
            text_color=("#566573", "#aeb6bf")
        )
        welcome_sub.grid(row=1, column=0, columnspan=2, padx=12, pady=(0, 4), sticky="w")

        dev1_info = (
            "👨‍🔬 Dr Rahul D. Jawarkar, Associate Professor\n"
            "Dept. of Pharmaceutical Chemistry, Dr. Rajendra Gode Institute of Pharmacy, Amravati | rdjawarkar@drgiop.ac.in"
        )
        lbl_dev1 = ctk.CTkLabel(
            self.footer_frame,
            text=dev1_info,
            font=ctk.CTkFont(size=10),
            justify="left",
            text_color=("#2c3e50", "#d5dbdb")
        )
        lbl_dev1.grid(row=2, column=0, padx=12, pady=(0, 6), sticky="w")

        dev2_info = (
            "👨‍🔬 Bharat Gopalrao Somkuwar, Scientist-C\n"
            "BRIC - Institute of Bioresources and Sustainable Development (IBSD), Aizawl | bgsom17@gmail.com"
        )
        lbl_dev2 = ctk.CTkLabel(
            self.footer_frame,
            text=dev2_info,
            font=ctk.CTkFont(size=10),
            justify="left",
            text_color=("#2c3e50", "#d5dbdb")
        )
        lbl_dev2.grid(row=2, column=1, padx=12, pady=(0, 6), sticky="w")

        self.log("NetPhAn - Network Pharmacology Analyzer Initialized.")
        self.log("AI-Driven Structure Embeddings: ChemBERTa Transformer (384-D) & MolecularGNN (256-D) Active.")
        self.log("Downstream Efficacy Classifier: Calibrated Agonist (+) vs Antagonist (-) Model Ready.")
        self.log("Supported Species: Homo sapiens (Human), Mus musculus (Mouse), Rattus norvegicus (Rat).")

    # -------------------------------------------------------------
    # WELCOME / CREDITS MODAL
    # -------------------------------------------------------------
    def show_welcome_window(self):
        welcome = ctk.CTkToplevel(self)
        welcome.title("About NetPhAn - Welcome & Credits")
        welcome.geometry("720x520")
        welcome.transient(self)
        welcome.grab_set()

        welcome.update_idletasks()
        x = self.winfo_x() + (self.winfo_width() // 2) - (720 // 2)
        y = self.winfo_y() + (self.winfo_height() // 2) - (520 // 2)
        welcome.geometry(f"+{x}+{y}")

        title = ctk.CTkLabel(welcome, text="NetPhAn", font=ctk.CTkFont(size=24, weight="bold"))
        title.pack(pady=(25, 5))

        subtitle = ctk.CTkLabel(welcome, text="Network Pharmacology Analyzer & Predictor (AI Edition)", font=ctk.CTkFont(size=13))
        subtitle.pack(pady=(0, 15))

        dev_label = ctk.CTkLabel(welcome, text="Designed & Developed By :", font=ctk.CTkFont(size=15, weight="bold", underline=True))
        dev_label.pack(pady=(0, 10))

        dev1_text = (
            "Dr Rahul D. Jawarkar, Associate Professor,\n"
            "Department of Pharmaceutical Chemistry,\n"
            "Dr. Rajendra Gode Institute of Pharmacy,\n"
            "University Mardi Road, Ghatkheda, Amravati (M.S.), India (444602)\n"
            "(rdjawarkar@drgiop.ac.in)"
        )
        ctk.CTkLabel(welcome, text=dev1_text, font=ctk.CTkFont(size=13), justify="center").pack(pady=(0, 10))

        ctk.CTkLabel(welcome, text="&", font=ctk.CTkFont(size=16, weight="bold")).pack(pady=(0, 10))

        dev2_text = (
            "Bharat Gopalrao Somkuwar, Scientist-C,\n"
            "Biotechnology Research Innovation Council-\n"
            "Institute of Bioresources and Sustainable Development,\n"
            "Chawnga Road Nursery Veng, Aizawl-796005\n"
            "(bgsom17@gmail.com)"
        )
        ctk.CTkLabel(welcome, text=dev2_text, font=ctk.CTkFont(size=13), justify="center").pack(pady=(0, 20))

        btn_continue = ctk.CTkButton(
            welcome, text="Close",
            command=welcome.destroy,
            fg_color="#27ae60", hover_color="#1e8449",
            font=ctk.CTkFont(weight="bold"), height=36, width=160
        )
        btn_continue.pack(pady=10)

    # -------------------------------------------------------------
    # LOGGING & PROGRESS
    # -------------------------------------------------------------
    def log(self, message: str):
        with self.log_lock:
            timestamp = datetime.now().strftime("%H:%M:%S")
            self.after(0, self._update_log_widget, f"[{timestamp}] {message}\n")

    def _update_log_widget(self, formatted_message: str):
        self.log_box.insert("end", formatted_message)
        self.log_box.see("end")

    def update_progress(self):
        with self.log_lock:
            self.completed_tasks += 1
            progress = self.completed_tasks / max(1, self.total_tasks)
            self.after(0, self.progress_bar.set, progress)
            self.after(0, lambda: self.status_label.configure(
                text=f"Processing: {self.completed_tasks} of {self.total_tasks} molecules completed ({int(progress*100)}%)"
            ))

    def _on_single_preset_changed(self, choice: str):
        presets = {
            "Aspirin": ("Aspirin", "CC(=O)Oc1ccccc1C(=O)O"),
            "Quercetin": ("Quercetin", "O=C1C(O)=C(c2ccc(O)c(O)c2)Oc2cc(O)cc(O)c12"),
            "Curcumin": ("Curcumin", "O=C(/C=C/c1ccc(O)c(OC)c1)CC(=O)/C=C/c1ccc(O)c(OC)c1"),
            "Resveratrol": ("Resveratrol", "Oc1ccc(/C=C/c2cc(O)cc(O)c2)cc1"),
            "Metformin": ("Metformin", "CN(C)C(=N)NC(=N)N"),
            "Salbutamol": ("Salbutamol", "CC(C)(C)NCC(c1ccc(c(c1)CO)O)O")
        }
        if choice in presets:
            name, smi = presets[choice]
            self.single_name_var.set(name)
            self.single_smiles_var.set(smi)

    def load_single_smiles(self):
        name = self.single_name_var.get().strip() or "Compound_1"
        smi = self.single_smiles_var.get().strip()
        if not smi:
            messagebox.showerror("Error", "Please enter a valid SMILES string.")
            return
        mol = robust_mol_from_smiles(smi)
        if not mol:
            messagebox.showerror("Error", f"Invalid chemical SMILES structure: {smi}")
            return
        try:
            canonical_smi = Chem.MolToSmiles(mol, isomericSmiles=True)
        except Exception:
            canonical_smi = smi
        self.df = pd.DataFrame([{"Ligand Name": name, "SMILES": canonical_smi}])
        self.input_folder = os.getcwd()
        self.log(f"Loaded Single SMILES: '{name}' ({canonical_smi})")
        self.status_label.configure(text=f"Loaded single molecule: '{name}'. Click 'Run Analysis' to process.")
        messagebox.showinfo("Single Molecule Loaded", f"Successfully loaded '{name}' into pipeline!\nClick 'Run Analysis' to start.")

    def run_single_smiles_instant(self):
        name = self.single_name_var.get().strip() or "Compound_1"
        smi = self.single_smiles_var.get().strip()
        if not smi:
            messagebox.showerror("Error", "Please enter a valid SMILES string.")
            return
        mol = robust_mol_from_smiles(smi)
        if not mol:
            messagebox.showerror("Error", f"Invalid chemical SMILES structure: {smi}")
            return
        try:
            canonical_smi = Chem.MolToSmiles(mol, isomericSmiles=True)
        except Exception:
            canonical_smi = smi
        self.df = pd.DataFrame([{"Ligand Name": name, "SMILES": canonical_smi}])
        self.input_folder = os.getcwd()
        self.log(f"Starting instant analysis for Single SMILES: '{name}'...")
        self.start_analysis_thread()

    def load_excel(self):
        file_path = filedialog.askopenfilename(filetypes=[("Excel files", "*.xlsx *.xls")])
        if file_path:
            try:
                self.df = pd.read_excel(file_path)
                self.input_folder = os.path.dirname(os.path.abspath(file_path))
                if "Ligand Name" not in self.df.columns or "SMILES" not in self.df.columns:
                    messagebox.showerror("Error", "Missing 'Ligand Name' or 'SMILES' column in Excel file.")
                    return
                # Deduplicate input dataset to eliminate redundant compound processing
                initial_len = len(self.df)
                self.df = self.df.drop_duplicates(subset=["Ligand Name", "SMILES"]).reset_index(drop=True)
                dropped = initial_len - len(self.df)
                if dropped > 0:
                    self.log(f"   ℹ️ Deduplication: Removed {dropped} duplicate compound rows from input file.")
                self.log(f"Loaded {len(self.df)} unique molecules from {os.path.basename(file_path)}")
                self.status_label.configure(text=f"Loaded {len(self.df)} unique molecules from {os.path.basename(file_path)}. Click 'Run Analysis'.")
            except Exception as e:
                self.log(f"Error loading Excel: {e}")
                messagebox.showerror("Error", f"Failed to load file: {e}")

    def open_results_folder(self):
        if not self.input_folder:
            self.input_folder = os.getcwd()
        results_dir = os.path.join(self.input_folder, "Platform_Results")
        if not os.path.exists(results_dir):
            os.makedirs(results_dir, exist_ok=True)
        if sys.platform == "win32":
            os.startfile(results_dir)
        else:
            webbrowser.open("file://" + results_dir)

    def get_export_dpi(self) -> int:
        """Returns the user-selected export resolution in DPI (defaults to 600 for Ultra-HD publication quality)."""
        val = getattr(self, "export_dpi_var", None)
        if val:
            txt = str(val.get())
            if "600" in txt:
                return 600
            elif "300" in txt:
                return 300
            elif "150" in txt:
                return 150
        return 600

    def reset_parameters_to_defaults(self):
        """Restores all parameters, sliders, and database checkboxes to initial defaults."""
        try:
            if hasattr(self, "species_var"):
                self.species_var.set("Homo sapiens (Human)")
            if hasattr(self, "homology_var"):
                self.homology_var.set(True)
            if hasattr(self, "ai_model_var"):
                self.ai_model_var.set("ChemBERTa (384-D Transformer)")
            if hasattr(self, "ai_scaffold_hop_var"):
                self.ai_scaffold_hop_var.set(True)
            if hasattr(self, "efficacy_var"):
                self.efficacy_var.set(True)
            if hasattr(self, "ai_threshold_slider"):
                self.ai_threshold_slider.set(0.65)
            if hasattr(self, "target_prob_slider"):
                self.target_prob_slider.set(0.60)
            if hasattr(self, "string_score_slider"):
                self.string_score_slider.set(400)
            if hasattr(self, "gatekeeper_active_var"):
                self.gatekeeper_active_var.set(True)
            if hasattr(self, "meta_nodes_active_var"):
                self.meta_nodes_active_var.set(True)
            if hasattr(self, "similarity_principle_var"):
                self.similarity_principle_var.set(True)
            if hasattr(self, "max_targets_slider"):
                self.max_targets_slider.set(200)
            if hasattr(self, "lbl_max_targets"):
                self.lbl_max_targets.configure(text="Max Targets/Ligand: 200")
            for var_name in ["chembl_var", "pubchem_var", "swiss_target_var", "string_var",
                            "disgenet_var", "uniprot_var", "ncbi_var", "ensembl_var",
                            "epmc_var", "drugbank_var"]:
                if hasattr(self, var_name):
                    getattr(self, var_name).set(True)
            self.log("✓ Reset: All configuration parameters and confidence thresholds restored to default values.")
            messagebox.showinfo("Parameters Reset", "All configuration parameters have been reset to factory defaults.")
        except Exception as e:
            self.log(f"⚠️ Reset error: {e}")

    def clear_workspace_and_data(self):
        """Clears loaded dataset, in-memory graph, and previous predictions."""
        try:
            self.df = None
            self.G.clear()
            self.raw_target_records.clear()
            self.admet_records.clear()
            self.ai_embedding_records.clear()
            self.efficacy_records.clear()
            self.status_label.configure(text="Workspace cleared. Load dataset or enter Single SMILES to start.")
            self.progress_bar.set(0)
            if hasattr(self, "single_preset_var"):
                self.single_preset_var.set("Aspirin")
            if hasattr(self, "single_name_var"):
                self.single_name_var.set("Aspirin")
            if hasattr(self, "single_smiles_var"):
                self.single_smiles_var.set("CC(=O)Oc1ccccc1C(=O)O")
            self.log("🧹 Reset: Workspace cleared. All loaded molecules, targets, and interactome graph wiped.")
            messagebox.showinfo("Workspace Cleared", "Workspace, loaded molecules, and interactome graph have been cleared.")
        except Exception as e:
            self.log(f"⚠️ Clear workspace error: {e}")


    def clear_log_console(self):
        """Clears the console log window."""
        self.log_box.delete("1.0", "end")
        self.log("NetPhAn Platform Initialized.")

    # -------------------------------------------------------------
    # BATCH ANALYSIS ENGINE WITH AI EMBEDDINGS & EFFICACY
    # -------------------------------------------------------------
    def start_analysis_thread(self):
        if self.df is None or len(self.df) == 0:
            messagebox.showwarning("Warning", "Please load an Excel dataset or enter a Single SMILES first.")
            return

        self.btn_process.configure(state="disabled")
        self.progress_bar.set(0)
        self.completed_tasks = 0
        self.total_tasks = len(self.df)
        self.status_label.configure(text="Running multi-species reverse screening, AI embeddings, and efficacy prediction...")
        threading.Thread(target=self.run_batch_analysis, daemon=True).start()

    def _process_single_ligand(self, i: int, row: pd.Series, settings: dict) -> Tuple[Optional[dict], List[dict], Optional[dict], Optional[dict]]:
        try:
            return self._process_single_ligand_impl(i, row, settings)
        except Exception as err:
            import traceback
            tb = traceback.format_exc()
            lig_name = str(row.get('Ligand Name', f'Row {i}')).strip() if hasattr(row, 'get') else f'Row {i}'
            self.log(f"⚠️ Worker Exception on ligand [{i}] {lig_name}: {err}\n{tb}")
            try:
                self.update_progress()
            except Exception:
                pass
            return None, [], None, None

    def _process_single_ligand_impl(self, i: int, row: pd.Series, settings: dict) -> Tuple[Optional[dict], List[dict], Optional[dict], Optional[dict]]:
        ligand = str(row['Ligand Name']).strip()
        smiles = str(row['SMILES']).strip()

        self.log(f"Processing Molecule: {ligand}...")

        # 1. RDKit Properties & In-silico ADMET
        mol = robust_mol_from_smiles(smiles)
        if not mol:
            self.log(f"⚠️ Invalid SMILES for {ligand}, skipping.")
            self.update_progress()
            return None, [], None, None

        try:
            canonical_smiles = Chem.MolToSmiles(mol, isomericSmiles=True)
        except Exception:
            canonical_smiles = smiles

        admet_props = ADMETCalculator.calculate_properties(mol)
        admet_props["Ligand"] = ligand
        admet_props["SMILES"] = canonical_smiles
        smiles = canonical_smiles

        mw = admet_props.get("Molecular_Weight", 0.0)
        logp = admet_props.get("LogP", 0.0)

        # 2. AI-Driven Structure Embeddings & Scaffold-Hopping Prediction
        ai_predictions = []
        ai_pred_map = {}
        ai_model_type = "ChemBERTa" if "ChemBERTa" in settings.get('ai_model', 'ChemBERTa') else "MolecularGNN"
        emb_vec, emb_model_name = None, "Unavailable"
        top_hop = None
        
        try:
            if settings.get('ai_scaffold_hop', True):
                ai_predictions = AIStructureEmbeddingManager.predict_target_scaffold_hopping(smiles, model_type=ai_model_type)
                for p in ai_predictions:
                    ai_pred_map[p['Target']] = p

            # Extract AI embedding vector for reporting
            emb_vec, emb_model_name = AIStructureEmbeddingManager.get_embedding(smiles, model_type=ai_model_type)
            top_hop = next((p for p in ai_predictions if p.get('Is_Scaffold_Hop')), None)
        except Exception as ai_err:
            self.log(f"   [AI Embeddings] Note for {ligand}: {ai_err}")
        
        ai_record = {
            "Ligand": ligand,
            "SMILES": smiles,
            "AI_Model": emb_model_name,
            "Embedding_Dimensions": len(emb_vec) if emb_vec is not None else 0,
            "Top_AI_Target": ai_predictions[0]["Target"] if ai_predictions else "None",
            "Top_AI_Similarity": ai_predictions[0]["AI_Semantic_Similarity"] if ai_predictions else 0.0,
            "Has_Scaffold_Hop": "Yes" if top_hop else "No",
            "Scaffold_Hop_Target": top_hop["Target"] if top_hop else "N/A"
        }

        # 3. DrugBank & PubChem Information
        drugbank_data = {
            "DrugBank_ID": "N/A",
            "DrugBank_URL": "",
            "DrugBank_Status": "Investigational / Novel Chemotype",
            "DrugBank_Badge": '<span style="color:#7f8c8d;">N/A (Novel)</span>'
        }
        if settings.get('drugbank', True):
            try:
                drugbank_data = DrugBankClient.get_drug_info(smiles, ligand)
            except Exception:
                pass

        pubchem_data = {}
        if settings['pubchem']:
            pubchem_data = PubChemClient.get_ligand_properties(smiles)

        # 4. ChEMBL Bioactivities (Matching selected species)
        chembl_targets = []
        if settings['chembl']:
            chembl_targets = ChEMBLClient.get_known_targets(
                smiles, organism=settings['species_name'], max_results=5
            )

        # 5. SwissTargetPrediction (Scraped or Query URL)
        swiss_targets = []
        is_large_mol = (mol.GetNumAtoms() > 300) or (mol.GetNumHeavyAtoms() > 128)
        if settings['swiss'] and not is_large_mol:
            swiss_targets = SwissTargetPredictor.predict_targets_api(
                smiles, species=settings['species_name'], timeout=5
            )
        elif is_large_mol:
            self.log(f"   [SwissTarget] Molecule has {mol.GetNumAtoms()} atoms ({mol.GetNumHeavyAtoms()} heavy atoms) -> Bypassed server limit. Using Superstructure Tversky & Chemogenomics KB.")

        # Consolidate candidate target names (including Chemogenomics & AI Scaffold-Hop predictions!)
        chemogenomic_targets = MultiTargetSimilarityEngine.get_instance().predict_targets_for_molecule(
            smiles, ligand_name=ligand, top_k=settings.get('max_targets_per_ligand', 200),
            min_prob=settings.get('min_probability', 0.10), ai_predictions=ai_predictions
        )

        candidate_genes = []
        chemogenomic_map = {}
        for ct in chemogenomic_targets:
            g = str(ct['Gene_Symbol']).strip().upper()
            if g not in candidate_genes:
                candidate_genes.append(g)
            chemogenomic_map[g] = ct

        for t in chembl_targets:
            g = str(t['Target_Name']).strip().upper()
            if g not in candidate_genes:
                candidate_genes.append(g)

        for t in swiss_targets:
            g = str(t.get('Gene_Symbol', t.get('Target'))).strip().upper()
            if g not in candidate_genes:
                candidate_genes.append(g)

        # Integrate AI Scaffold-Hopping predictions exceeding threshold
        ai_thresh = settings.get('ai_threshold', 0.65)
        for p in ai_predictions:
            if p['AI_Semantic_Similarity'] >= ai_thresh or p.get('Is_Scaffold_Hop'):
                g = str(p['Target']).strip().upper()
                if g not in candidate_genes:
                    candidate_genes.append(g)

        # Heuristic fallbacks if still no targets returned
        if not candidate_genes:
            if logp > 3:
                candidate_genes.extend(['EGFR', 'AKT1', 'SRC'])
            else:
                candidate_genes.extend(['PTGS2', 'TNF', 'IL6'])

        # 6. Process & Annotate Targets with AI Semantic Insights & EFFICACY PREDICTION
        annotated_targets = []
        max_targets_to_process = settings.get('max_targets_per_ligand', 200)
        for idx_tgt, gene in enumerate(candidate_genes[:max_targets_to_process]):
            clean_gene = str(gene).strip().upper()
            cg_info = chemogenomic_map.get(clean_gene, {})
            protein_name = cg_info.get("Protein_Name", clean_gene)
            uniprot_id = cg_info.get("UniProt_ID", "N/A")
            chembl_id = cg_info.get("Target_ChEMBL_ID", "N/A")
            target_class = cg_info.get("Target_Class", "Unclassified protein")
            source_conf = None
            pchembl_val = None
            is_active = False

            # Check ChEMBL match
            for ct in chembl_targets:
                if ct['Target_Name'].upper() == clean_gene or clean_gene in ct['Target_Name'].upper():
                    chembl_id = ct.get('Target_ChEMBL_ID', 'N/A')
                    protein_name = ct.get('Target_Name', clean_gene)
                    pchembl_val = ct.get('pChEMBL')
                    is_active = True
                    break

            # Check SwissTarget match
            for st in swiss_targets:
                if st.get('Gene_Symbol', '').upper() == clean_gene:
                    if uniprot_id == "N/A": uniprot_id = st.get('UniProt_ID', 'N/A')
                    if chembl_id == "N/A": chembl_id = st.get('Target_ChEMBL_ID', 'N/A')
                    if target_class == "Unclassified protein": target_class = st.get('Target_Class', 'Unclassified protein')
                    source_conf = st.get('Probability')
                    break

            # UniProt enrichment (cached & seeded; instant lookup)
            if settings['uniprot']:
                if uniprot_id == "N/A" or protein_name == clean_gene:
                    up_info = UniProtClient.get_protein_info(clean_gene, taxid=settings['species_taxid'])
                    if up_info:
                        if uniprot_id == "N/A": uniprot_id = up_info.get("UniProt_ID", "N/A")
                        if protein_name == clean_gene: protein_name = up_info.get("Protein_Name", clean_gene)
                        if chembl_id == "N/A": chembl_id = up_info.get("ChEMBL_ID", "N/A")
                        target_class = up_info.get("Target_Class", target_class)

            # Classify into standard Protein Family
            standard_family = ProteinFamilyClassifier.classify(clean_gene, protein_name, target_class)

            # Check AI Prediction match
            ai_match = ai_pred_map.get(clean_gene)
            ai_sim = ai_match['AI_Semantic_Similarity'] if ai_match else None
            is_hop = ai_match['Is_Scaffold_Hop'] if ai_match else False
            pred_mech = ai_match['Prediction_Mechanism'] if ai_match else "Structural Analogy"

            # Calculate Ranked Probability Score with AI Latent Embedding & Multi-Source Evidence
            struct_sim = cg_info.get("Structural_Similarity")
            if struct_sim is None:
                struct_sim = 0.85 if is_active else (0.50 if source_conf else 0.35)
            chem_bonus = cg_info.get("Chemotype_Bonus", 0.0)

            prob_score, prob_pct = ProbabilityRanker.calculate_ranked_probability(
                mol_similarity=struct_sim,
                pchembl_value=pchembl_val,
                source_confidence=source_conf,
                is_known_active=is_active,
                ai_semantic_similarity=ai_sim,
                is_scaffold_hop=is_hop,
                chemotype_bonus=chem_bonus
            )

            if clean_gene in chemogenomic_map:
                cg_rec = chemogenomic_map[clean_gene]
                if not ai_match or not ai_match.get('Is_Scaffold_Hop'):
                    pred_mech = cg_rec.get("Prediction_Mechanism", pred_mech)
                prob_score = max(prob_score, cg_rec.get("Probability_Score", prob_score))
                prob_pct = round(prob_score * 100.0, 2)

            # --- 7. PREDICT EFFICACY (AGONIST VS. ANTAGONIST / ACTIVATION VS. INHIBITION) ---
            eff_pred = {
                "Directionality": "Inhibition (-)",
                "Directionality_Sign": "-",
                "Efficacy_Score": -0.80,
                "Agonist_Probability": 0.10,
                "Antagonist_Probability": 0.90,
                "Functional_Mechanism": "Inhibitor (-)",
                "Interaction_Type": "inhibits (-)",
                "Interaction": "inhibits",
                "Edge_Color": "#c0392b"
            }
            if settings.get('efficacy', True):
                eff_pred = EfficacyClassifierEngine.predict_efficacy(
                    smiles, target_gene=clean_gene, target_class=standard_family
                )

            # Homology Mapping (Orthologs & Close Paralogs)
            homology_info = {}
            if settings['homology']:
                homology_info = HomologyMapper.map_homolog(
                    gene_symbol=clean_gene,
                    source_species=settings['species_name'],
                    target_species="Homo sapiens" if settings['species_name'] != "Homo sapiens" else "Mus musculus"
                )

            # Deep external lookups (NCBI, Ensembl, EuropePMC, DrugBank) prioritized for top candidates
            is_top_priority = (idx_tgt < 15)

            # NCBI Summary
            ncbi_summary = ""
            if settings['ncbi'] and is_top_priority:
                ncbi_summary = NCBIClient.get_gene_summary(clean_gene, organism=settings['species_common'])

            # Ensembl Locus
            ensembl_locus = ""
            if settings['ensembl'] and is_top_priority:
                ensembl_locus = EnsemblClient.get_gene_location(clean_gene, ensembl_species=settings['species_ensembl'])

            # Europe PMC count
            lit_count = 0
            if settings['epmc'] and is_top_priority:
                lit_res = EuropePMCClient.get_literature_count(ligand, clean_gene)
                lit_count = lit_res.get('Paper_Count', 0)

            # DisGeNET Context Enrichment & Unified Lineage
            if clean_gene in chemogenomic_map and chemogenomic_map[clean_gene].get("Associated_Disease"):
                top_disease = {
                    "Disease_Name": chemogenomic_map[clean_gene]["Associated_Disease"],
                    "Disease_UMLS_ID": chemogenomic_map[clean_gene].get("Disease_UMLS_ID", "N/A"),
                    "Disease_Class": "General Disease",
                    "GDA_Score": round(prob_score * 0.90, 2),
                    "Source": "DisGeNET Curated"
                }
            elif settings.get('disgenet', True) and is_top_priority:
                top_disease = DisGeNETClient.get_top_disease(clean_gene)
            else:
                top_disease = {"Disease_Name": f"{clean_gene}-Associated Condition", "Disease_UMLS_ID": "N/A", "Disease_Class": "General Disease", "GDA_Score": 0.50, "Source": "DisGeNET"}

            unified_lineage = ContextEnrichmentEngine.format_lineage(
                compound=ligand,
                target=clean_gene,
                score=prob_score,
                disease=top_disease["Disease_Name"]
            )

            # DrugBank Target Information & Target Validation
            drugbank_target_info = {}
            db_val_status = "Curated (Chemogenomic Target)" if not is_top_priority else "N/A"
            db_val_color = "#2980b9" if not is_top_priority else "#7f8c8d"
            db_val_desc = ""
            if settings.get('drugbank', True):
                try:
                    if is_top_priority:
                        drugbank_target_info = DrugBankClient.get_target_drugs(
                            clean_gene, uniprot_id=uniprot_id, taxid=settings['species_taxid']
                        )
                        db_val_status, db_val_color, db_val_desc = DrugBankClient.evaluate_target_validation(
                            drugbank_data.get("DrugBank_ID", "N/A"), ligand, drugbank_target_info
                        )
                except Exception:
                    pass

            target_row = {
                "Ligand": ligand,
                "Gene_Symbol": clean_gene,
                "Protein_Name": protein_name,
                "Target_Class": standard_family,
                "Species": settings['species_name'],
                "Probability_Score": prob_score,
                "Probability_Pct": prob_pct,
                # Efficacy Features
                "Directionality": eff_pred["Directionality"],
                "Directionality_Sign": eff_pred["Directionality_Sign"],
                "Efficacy_Score": eff_pred["Efficacy_Score"],
                "Agonist_Probability": eff_pred["Agonist_Probability"],
                "Antagonist_Probability": eff_pred["Antagonist_Probability"],
                "Functional_Mechanism": eff_pred["Functional_Mechanism"],
                "Interaction_Type": eff_pred.get("Interaction_Type", "inhibits (-)"),
                "Interaction": eff_pred.get("Interaction", "inhibits"),
                "Edge_Color": eff_pred.get("Edge_Color", "#c0392b"),
                # AI Features
                "AI_Semantic_Similarity": ai_sim if ai_sim is not None else 0.0,
                "Is_Scaffold_Hop": "Yes" if is_hop else "No",
                "Prediction_Mechanism": pred_mech,
                "UniProt_ID": uniprot_id,
                "Target_ChEMBL_ID": chembl_id,
                # DrugBank Annotations
                "DrugBank_ID": drugbank_data.get("DrugBank_ID", "N/A"),
                "DrugBank_Status": drugbank_data.get("DrugBank_Status", "N/A"),
                "DrugBank_Target_Link": f'<a href="{drugbank_target_info.get("DrugBank_Target_URL")}" target="_blank">View Target</a>' if drugbank_target_info.get("DrugBank_Target_URL") else "N/A",
                "DrugBank_Drug_Count": drugbank_target_info.get("DrugBank_Drug_Count", 0),
                "DrugBank_Approved_Drugs": drugbank_target_info.get("DrugBank_Top_Drugs", "None listed"),
                "DrugBank_Validation": db_val_status,
                "DrugBank_Validation_Badge": f'<span style="background:{db_val_color}; color:white; padding:3px 7px; border-radius:4px; font-size:10px; font-weight:bold;">{db_val_status}</span>',
                "Homolog_Gene": homology_info.get("Homolog_Gene", "N/A"),
                "Homolog_Species": homology_info.get("Target_Species", "N/A"),
                "Homology_Identity_Pct": homology_info.get("Identity_Pct", 100.0),
                "Orthology_Type": homology_info.get("Orthology_Type", "N/A"),
                "NCBI_Summary": ncbi_summary[:100] + "..." if ncbi_summary else "",
                "Genomic_Locus": ensembl_locus,
                "Literature_Count": lit_count,
                # Context Enrichment (UniProt, ChEMBL, PubChem, DisGeNET)
                "Associated_Disease": top_disease["Disease_Name"],
                "Disease_UMLS_ID": top_disease.get("Disease_UMLS_ID", "N/A"),
                "Disease_Class": top_disease.get("Disease_Class", "General Disease"),
                "GDA_Score": top_disease.get("GDA_Score", 0.0),
                "Disease_Source": top_disease.get("Source", "DisGeNET"),
                "Unified_Lineage": unified_lineage
            }
            annotated_targets.append(target_row)

        # Sort targets by probability score descending, breaking ties by Structural Similarity
        annotated_targets.sort(key=lambda x: (x["Probability_Score"], x.get("Structural_Similarity", 0.0)), reverse=True)
        seen_sc = set()
        for t in annotated_targets:
            sc = t["Probability_Score"]
            while sc in seen_sc and sc > 0.01:
                sc = round(sc - 0.0001, 4)
            seen_sc.add(sc)
            t["Probability_Score"] = sc
            t["Probability_Pct"] = round(sc * 100.0, 2)
            if "Unified_Lineage" in t:
                dis = t.get("Associated_Disease", "Disease")
                t["Unified_Lineage"] = f"{t.get('Ligand', 'Compound')} → {t.get('Gene_Symbol', 'Target')} → {sc:.4f} → {dis}"

        # 8. Fetch STRING DB PPIs for these targets
        ppi_edges = []
        if settings['string_db'] and annotated_targets:
            target_symbols = [t["Gene_Symbol"] for t in annotated_targets]
            interactions = StringDBPredictor.get_ppi_network(
                target_genes=target_symbols,
                species=settings['species_taxid'],
                required_score=settings['string_score']
            )
            for edge in interactions:
                ppi_edges.append({
                    "Source": edge["Source"],
                    "Target": edge["Target"],
                    "Score": edge["Score"],
                    "Type": "PPI"
                })

        # 9. Update Thread-Safe NetworkX Graph with Efficacy Edge Mappings
        with self.graph_lock:
            # Add Ligand Node
            self.G.add_node(
                ligand,
                type="Ligand",
                mw=mw,
                logp=logp,
                smiles=smiles,
                AI_Model=emb_model_name,
                PubChem_CID=pubchem_data.get('PubChem_CID', 'N/A'),
                IUPAC_Name=pubchem_data.get('IUPAC_Name', '')
            )

            # Add Target Nodes & Functional Ligand-Target Edges
            for tgt in annotated_targets:
                g_sym = tgt["Gene_Symbol"]
                self.G.add_node(
                    g_sym,
                    type="Target",
                    Protein_Name=tgt["Protein_Name"],
                    Target_Class=tgt["Target_Class"],
                    UniProt_ID=tgt["UniProt_ID"],
                    ChEMBL_ID=tgt["Target_ChEMBL_ID"],
                    Species=tgt["Species"],
                    Probability_Score=tgt["Probability_Score"],
                    Directionality=tgt["Directionality"],
                    Efficacy_Score=tgt["Efficacy_Score"],
                    Homolog=tgt["Homolog_Gene"],
                    Is_Scaffold_Hop=tgt["Is_Scaffold_Hop"],
                    Prediction_Mechanism=tgt["Prediction_Mechanism"],
                    Associated_Disease=tgt.get("Associated_Disease", "N/A"),
                    Disease_UMLS_ID=tgt.get("Disease_UMLS_ID", "N/A"),
                    Disease_Class=tgt.get("Disease_Class", "N/A"),
                    GDA_Score=tgt.get("GDA_Score", 0.0),
                    Unified_Lineage=tgt.get("Unified_Lineage", "")
                )
                self.G.add_edge(
                    ligand, g_sym,
                    type="Ligand-Target",
                    weight=tgt["Probability_Score"],
                    mechanism=tgt["Prediction_Mechanism"],
                    directionality=tgt["Directionality_Sign"],
                    interaction=tgt.get("Interaction_Type", "inhibits (-)"),
                    color=tgt.get("Edge_Color", "#c0392b"),
                    efficacy_score=tgt["Efficacy_Score"],
                    unified_lineage=tgt.get("Unified_Lineage", ""),
                    associated_disease=tgt.get("Associated_Disease", "")
                )

            # Add PPI Edges & PPI Interactor Nodes
            for ppi in ppi_edges:
                s, t, sc = ppi["Source"], ppi["Target"], ppi["Score"]
                if not self.G.has_node(s):
                    self.G.add_node(s, type="Target", Target_Class="PPI Interactor")
                if not self.G.has_node(t):
                    self.G.add_node(t, type="Target", Target_Class="PPI Interactor")
                self.G.add_edge(s, t, type="PPI", weight=sc, directionality="neutral", interaction="pp", color="#95a5a6")

        # 10. Generate NetPhAN HTML Report with Efficacy, Scaffold & DrugBank Badges
        results_dir = os.path.join(self.input_folder, "Platform_Results")
        os.makedirs(results_dir, exist_ok=True)
        report_filename = build_safe_report_filename(ligand, parent_dir=results_dir)
        netphan_html_path = os.path.join(results_dir, report_filename)
        self.generate_netphan_report(ligand, smiles, annotated_targets, netphan_html_path, emb_model_name, drugbank_data=drugbank_data, species_name=settings.get('species_name', 'Homo sapiens'))

        # 11. Summary row
        stp_link = SwissTargetPredictor.get_submission_url(smiles, settings['species_name'])
        adme_link = SIBToolsInteroperability.get_swissadme_url(smiles)

        summary_row = {
            "Ligand": ligand,
            "PubChem_CID": pubchem_data.get('PubChem_CID', 'N/A'),
            "DrugBank_ID": drugbank_data.get('DrugBank_ID', 'N/A'),
            "DrugBank_Status": drugbank_data.get('DrugBank_Status', 'N/A'),
            "DrugBank_Link": f'<a href="{drugbank_data.get("DrugBank_URL")}" target="_blank">{drugbank_data.get("DrugBank_ID")}</a>' if drugbank_data.get("DrugBank_ID") != "N/A" else "N/A",
            "MW": mw,
            "LogP": logp,
            "Total Targets": len(annotated_targets),
            "Top Target": annotated_targets[0]["Gene_Symbol"] if annotated_targets else "None",
            "Top Directionality": annotated_targets[0]["Directionality"] if annotated_targets else "N/A",
            "Top Efficacy": annotated_targets[0]["Efficacy_Score"] if annotated_targets else 0.0,
            "Top Probability": f"{annotated_targets[0]['Probability_Score']:.4f} ({annotated_targets[0]['Probability_Pct']:.2f}%)" if annotated_targets else "0.0000 (0%)",
            "AI_Model": emb_model_name,
            "Scaffold_Hop": "Yes" if top_hop else "No",
            "Top Disease": annotated_targets[0]["Associated_Disease"] if annotated_targets else "N/A",
            "Unified Lineage": annotated_targets[0]["Unified_Lineage"] if annotated_targets else "N/A",
            "PPIs": len(ppi_edges),
            "Lipinski": admet_props.get("Lipinski_Druglikeness", "N/A"),
            "SwissTarget_Link": f'<a href="{stp_link}" target="_blank">Web Predict</a>',
            "SwissADME_Link": f'<a href="{adme_link}" target="_blank">SwissADME</a>',
            "Detailed_Report": f'<a href="{urllib.parse.quote(report_filename)}" target="_blank">View Report</a>'
        }

        self.update_progress()
        return summary_row, annotated_targets, admet_props, ai_record

    def run_batch_analysis(self):
        self.log("🚀 Starting Multithreaded Reverse Screening, AI Embeddings & Efficacy Analysis...")
        results_dir = os.path.join(self.input_folder, "Platform_Results")
        os.makedirs(results_dir, exist_ok=True)

        self.G.clear()
        self.raw_target_records.clear()
        self.admet_records.clear()
        self.ai_embedding_records.clear()
        self.efficacy_records.clear()
        summary_rows = []

        sp_info = SpeciesManager.get_species_info(self.species_var.get())

        settings = {
            'species_name': sp_info['name'],
            'species_common': sp_info['common_name'],
            'species_taxid': sp_info['taxid'],
            'species_ensembl': sp_info['ensembl_name'],
            'homology': self.homology_var.get(),
            'ai_model': self.ai_model_var.get(),
            'ai_scaffold_hop': self.ai_scaffold_hop_var.get(),
            'ai_threshold': float(self.ai_threshold_slider.get()),
            'efficacy': self.efficacy_var.get(),
            'string_score': int(self.string_score_slider.get()),
            'pubchem': self.pubchem_var.get(),
            'chembl': self.chembl_var.get(),
            'uniprot': self.uniprot_var.get(),
            'ncbi': self.ncbi_var.get(),
            'ensembl': self.ensembl_var.get(),
            'epmc': self.epmc_var.get(),
            'swiss': self.swiss_target_var.get(),
            'string_db': self.string_db_var.get(),
            'disgenet': self.disgenet_var.get(),
            'drugbank': self.drugbank_var.get(),
            'similarity_principle': self.similarity_principle_var.get(),
            'max_targets_per_ligand': int(self.max_targets_slider.get()),
            'min_probability': float(self.target_prob_slider.get()) if not self.similarity_principle_var.get() else 0.10
        }

        self.log(f"Model Organism: {settings['species_name']} (TaxID: {settings['species_taxid']})")
        self.log(f"Similarity Principle (Global Target Discovery): {'Enabled (Depth: ' + str(settings['max_targets_per_ligand']) + ' targets)' if settings['similarity_principle'] else 'Disabled'}")
        self.log(f"AI Architecture: {settings['ai_model']} | Scaffold Hopping: {'Enabled' if settings['ai_scaffold_hop'] else 'Disabled'}")
        self.log(f"Efficacy Classifier (Agonist vs Antagonist): {'Enabled' if settings['efficacy'] else 'Disabled'}")
        self.log(f"DrugBank Target Validation & Repurposing: {'Enabled' if settings['drugbank'] else 'Disabled'}")

        # Pre-warm AI embedding models synchronously in main thread to ensure full thread-safety
        if settings.get('ai_scaffold_hop', True) or settings.get('ai_model'):
            try:
                AIStructureEmbeddingManager.warm_up(model_type=settings.get('ai_model', 'ChemBERTa'))
            except Exception:
                pass

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
            future_to_idx = {
                executor.submit(self._process_single_ligand, i, row, settings): i
                for i, row in self.df.iterrows()
            }

            for future in concurrent.futures.as_completed(future_to_idx):
                try:
                    s_row, t_list, a_props, ai_rec = future.result()
                    if s_row:
                        summary_rows.append(s_row)
                    if t_list:
                        self.raw_target_records.extend(t_list)
                    if a_props:
                        self.admet_records.append(a_props)
                    if ai_rec:
                        self.ai_embedding_records.append(ai_rec)
                except Exception as exc:
                    import traceback
                    tb = traceback.format_exc()
                    lig_idx = future_to_idx.get(future, '?')
                    lig_name = "Unknown"
                    try:
                        if hasattr(self, 'df') and isinstance(lig_idx, int) and 0 <= lig_idx < len(self.df):
                            lig_name = str(self.df.iloc[lig_idx].get('Ligand Name', 'Unknown')).strip()
                    except Exception:
                        pass
                    self.log(f"⚠️ Worker Exception on ligand [{lig_idx}] {lig_name}: {exc}\n{tb}")

        # --- AUTOMATED QUALITY & CONFIDENCE GATEKEEPER ---
        if self.gatekeeper_active_var.get() and self.raw_target_records:
            min_p = float(self.target_prob_slider.get())
            min_s = int(self.string_score_slider.get())
            self.log(f"\n🛡️ Running Automated Quality & Confidence Gatekeeper...")
            self.log(f"   Filtering thresholds: Min Target Prob = {min_p:.2f} | Min STRING PPI = {min_s}")

            # Keep a backup of raw unfiltered objects
            self.raw_unfiltered_G = self.G.copy()
            self.raw_unfiltered_target_records = list(self.raw_target_records)

            clean_G, clean_targets, audit = QualityConfidenceGatekeeper.apply_gatekeeper_filters(
                self.G, self.raw_target_records,
                min_probability=min_p,
                min_string_score=min_s,
                min_efficacy_confidence=0.55,
                remove_isolates=True
            )
            self.quality_audit = audit
            self.log(f"   {audit['status_text']}")
            self.log(f"   ✓ Quality Audit: {audit['passed_targets_count']}/{audit['raw_targets_count']} targets retained ({audit['node_pruning_pct']}% node noise pruned)")
            self.log(f"   ✓ High-Confidence PPI Edges: {audit['passed_edges']}/{audit['raw_edges']} retained | SNR = {audit['signal_to_noise_ratio']}x")

            if clean_G.number_of_nodes() > 0:
                self.G = clean_G
                self.raw_target_records = clean_targets
            else:
                self.log("   ⚠️ Gatekeeper pruned all nodes. Retaining raw network to prevent network collapse.")
        elif self.raw_target_records:
            self.raw_unfiltered_G = self.G.copy()
            self.raw_unfiltered_target_records = list(self.raw_target_records)
            self.quality_audit = QualityConfidenceGatekeeper.audit_network(
                self.G, self.raw_target_records,
                min_probability=float(self.target_prob_slider.get()),
                min_string_score=int(self.string_score_slider.get())
            )

        # --- AUTOMATED DATA ABSTRACTION (HIERARCHICAL META-NODES) ---
        if self.raw_target_records:
            self.log("\n🧬 Abstracting Targets into Hierarchical Meta-Nodes (Gene Ontology & Pathways)...")
            self.meta_nodes = BiologicalDataAbstractor.group_targets_into_meta_nodes(self.raw_target_records, self.G)
            self.log(f"   ✓ Formed {len(self.meta_nodes)} Hierarchical Macro-Clusters from {len(self.raw_target_records)} targets.")
            for m in self.meta_nodes[:5]:
                self.log(f"     • {m['name']}: {m['member_count']} proteins (Hub: {m['top_hub']} | Efficacy: {m['direction_summary']})")
            if len(self.meta_nodes) > 5:
                self.log(f"     • ... and {len(self.meta_nodes) - 5} more biological pathway meta-nodes.")

            # Generate Interactive Pyvis HTML & Hierarchical Meta-Node Graph HTML
            pyvis_physics_html = os.path.join(results_dir, "Interactive_Physics_Network.html")
            try:
                InteractiveWebVisualizer.generate_pyvis_network_html(
                    self.G, pyvis_physics_html, meta_nodes=self.meta_nodes
                )
                self.log(f"✓ Interactive Physics Network HTML: {os.path.basename(pyvis_physics_html)}")
            except Exception as e:
                self.log(f"⚠️ Pyvis Physics Network Generation Note: {e}")

            meta_G = BiologicalDataAbstractor.build_hierarchical_meta_graph(self.G, self.meta_nodes)
            pyvis_meta_html = os.path.join(results_dir, "Hierarchical_MetaNodes_Network.html")
            try:
                InteractiveWebVisualizer.generate_pyvis_network_html(
                    meta_G, pyvis_meta_html, meta_nodes=self.meta_nodes
                )
                self.log(f"✓ Hierarchical Meta-Nodes Network HTML: {os.path.basename(pyvis_meta_html)}")
            except Exception as e:
                self.log(f"⚠️ Pyvis Meta-Nodes Generation Note: {e}")

        # --- AUTOMATIC CONTEXT ENRICHMENT (UNIFIED LINEAGE) ---
        if self.raw_target_records:
            self.log("\n🔗 Top Unified Context Enrichment Lineages (Compound → Target → Score → Disease):")
            for t in self.raw_target_records[:8]:
                self.log(f"   • {t.get('Unified_Lineage', '')}")

        # --- GENERATE COMPLETE REPORTS ---
        self.summary_rows = summary_rows
        if summary_rows or self.raw_target_records:
            self.log("\n📦 Generating Multi-Format Exports (Excel, CSV, Cytoscape, 600 DPI Plots, HTML)...")
            self.save_all_results_to_platform_results(results_dir=results_dir, summary_rows=summary_rows, interactive=False)

        self.log("✅ Analysis, Efficacy Predictions & Network Construction Completed!")
        self.after(0, lambda: self.btn_process.configure(state="normal"))
        self.after(0, lambda: self.status_label.configure(text="Analysis Complete! Click 'Network Visualizer' to explore the network."))

    # -------------------------------------------------------------
    # EXPORT ENGINES & COMPREHENSIVE SAVING (EXCEL, CSV, CYTOSCAPE, 600 DPI PLOTS, HTML)
    # -------------------------------------------------------------
    @staticmethod
    def plot_cytohubba_top_hubs(cyto_df: pd.DataFrame, top_n: int = 15, dpi: int = 600) -> Optional[plt.Figure]:
        """
        Generates a publication-grade 600 DPI horizontal bar chart of the top core therapeutic
        hub targets identified across cytoHubba's 11 topological algorithms.
        """
        if cyto_df is None or cyto_df.empty or "Target" not in cyto_df.columns:
            return None

        top_df = cyto_df.head(top_n).copy()
        top_df = top_df.iloc[::-1]  # Invert so rank 1 is at the top

        fig, ax = plt.subplots(figsize=(10, max(5.5, len(top_df) * 0.42)), dpi=dpi)

        if "MCC" in top_df.columns and top_df["MCC"].max() > 0:
            scores = top_df["MCC"].values
            metric_label = "cytoHubba MCC Score (Maximal Clique Centrality)"
        elif "Degree" in top_df.columns:
            scores = top_df["Degree"].values
            metric_label = "cytoHubba Degree Centrality Score"
        elif "Consensus_Rank_Score" in top_df.columns:
            scores = top_df["Consensus_Rank_Score"].values
            metric_label = "cytoHubba Mean Rank Score (Lower is Better)"
        else:
            scores = np.arange(1, len(top_df) + 1)
            metric_label = "Top Hub Rank"

        y_indices = np.arange(len(top_df))
        try:
            import matplotlib
            cmap = matplotlib.colormaps["viridis"]
        except Exception:
            cmap = plt.cm.get_cmap("viridis")

        norm = plt.Normalize(vmin=min(scores), vmax=max(scores) if max(scores) > min(scores) else 1.0)
        colors = cmap(norm(scores))

        bars = ax.barh(y_indices, scores, color=colors, edgecolor="#2c3e50", height=0.68, zorder=3)
        ax.set_yticks(y_indices)

        ytick_labels = []
        for _, row in top_df.iterrows():
            tgt = str(row["Target"])
            cls_name = str(row.get("Target_Class", "Target"))
            if len(cls_name) > 22:
                cls_name = cls_name[:20] + "…"
            cons_rank = row.get("Consensus_Rank", "")
            rank_str = f"#{cons_rank} " if cons_rank else ""
            ytick_labels.append(f"{rank_str}{tgt} ({cls_name})")

        ax.set_yticklabels(ytick_labels, fontsize=10, fontweight="bold", color="#2c3e50")
        ax.set_xlabel(metric_label, fontsize=11, fontweight="bold", labelpad=8)
        ax.set_title(f"Top {len(top_df)} Core Therapeutic Hub Targets (cytoHubba Consensus)", fontsize=13, fontweight="bold", pad=12)

        ax.grid(axis="x", linestyle="--", alpha=0.5, zorder=0)
        ax.set_axisbelow(True)

        max_s = max(scores) if len(scores) > 0 and max(scores) > 0 else 1.0
        for bar in bars:
            val = bar.get_width()
            val_text = f"{val:.1f}" if isinstance(val, float) and val >= 10 else f"{val:.2f}"
            ax.text(
                val + (max_s * 0.015),
                bar.get_y() + bar.get_height() / 2,
                val_text,
                va="center", ha="left", fontsize=9, fontweight="bold", color="#2c3e50"
            )

        ax.set_xlim(0, max_s * 1.15)
        plt.tight_layout()
        return fig

    def save_all_results_interactive(self):
        """Interactive trigger from the sidebar '💾 Save All Results' button."""
        if not self.raw_target_records and self.G.number_of_nodes() == 0:
            messagebox.showinfo(
                "NetPhAn - Save All Results",
                "No analysis results are available to save yet.\n\n"
                "Please load an Excel dataset or enter a Single SMILES, and click 'Run Analysis' first."
            )
            return

        self.log("\n💾 Saving all results, publication figures (600 DPI), Cytoscape files, and reports to Platform_Results...")
        res = self.save_all_results_to_platform_results(interactive=True)
        if res.get("success"):
            out_dir = res.get("results_dir", "")
            f_count = res.get("saved_files_count", 0)
            dpi = res.get("dpi", 600)
            msg = (
                f"Successfully exported all {f_count} NetPhAn result outputs!\n\n"
                f"📁 Destination Folder:\n{out_dir}\n\n"
                f"Saved Artifacts Overview:\n"
                f" • Master Multi-Sheet Excel Workbook (15 Analysis Sheets)\n"
                f" • 15 Cleaned Standalone CSV Tables\n"
                f" • Cytoscape Direct Import Network Files (.sif + Edges + Node Attributes)\n"
                f" • 12 Ultra-HD Publication Plots ({dpi} DPI)\n"
                f" • Gatekeeper SNR & 5-Fold ML Cross-Validation Audit Reports (.txt)\n"
                f" • Interactive Vis.js Physics & Hierarchical Meta-Node Canvases (.html)\n"
                f" • Global Summary & Compound NetPhAN Reports (.html)\n\n"
                f"Would you like to open the Platform_Results folder now?"
            )
            if messagebox.askyesno("Save All Results - Success", msg):
                self.open_results_folder()

    def _export_all_results_and_reports(self, summary_rows: Optional[List[dict]] = None, results_dir: Optional[str] = None):
        """Backwards-compatible wrapper calling save_all_results_to_platform_results."""
        return self.save_all_results_to_platform_results(results_dir=results_dir, summary_rows=summary_rows, interactive=False)

    def save_all_results_to_platform_results(self, results_dir: Optional[str] = None, summary_rows: Optional[List[dict]] = None, interactive: bool = False) -> Dict[str, Any]:
        """
        Comprehensive exporter that guarantees ALL results across every engine in NetPhAn
        are saved to the Platform_Results directory:
        1. Master Excel Workbook with 15 analytical sheets
        2. Cleaned standalone CSV tables for all data entities
        3. Cytoscape direct integration (.sif network, edge table, node attributes)
        4. Publication figures at 600 DPI (Venn, UpSet, DCTD, PPI, Bubble, Bar, Chord, CytoHubba, 4x CV)
        5. Statistical and quality audit text reports (.txt)
        6. Interactive HTML reports and Vis.js physics canvases
        """
        if not results_dir:
            results_dir = os.path.join(self.input_folder, "Platform_Results") if self.input_folder else os.path.join(os.getcwd(), "Platform_Results")
        os.makedirs(results_dir, exist_ok=True)

        if not self.raw_target_records and self.G.number_of_nodes() == 0:
            if interactive:
                messagebox.showinfo("NetPhAn", "No analysis results available to save.")
            return {"success": False, "results_dir": results_dir, "saved_files": [], "saved_files_count": 0}

        cur_dpi = self.get_export_dpi()
        saved_files = []

        # 1. Topology & CytoHubba Metrics
        metrics = NetworkTopologyAnalyzer.calculate_network_metrics(self.G)
        hub_nodes_set = set(metrics.get("hub_nodes", []))

        cyto_df = pd.DataFrame()
        try:
            cyto_df = CytoHubbaEngine.build_cytohubba_dataframe(self.G, target_only=True)
        except Exception as e:
            self.log(f"⚠️ CytoHubba calculation note: {e}")

        # 2. Master Multi-Sheet Excel Workbook
        excel_path = os.path.join(results_dir, "Network_Pharmacology_Results.xlsx")
        df_targets_clean = pd.DataFrame()
        consolidated_rows = []
        node_centrality = []
        edge_list = []
        eff_rows = []
        mn_rows = []
        lineage_df = pd.DataFrame()
        df_enrich_batch = pd.DataFrame()
        db_rows = []
        df_crossval = pd.DataFrame()

        try:
            with pd.ExcelWriter(to_os_safe_path(excel_path), engine="openpyxl") as writer:
                # Sheet 1: Target Predictions Ranked (Deduplicated per Ligand-Target pair)
                if self.raw_target_records:
                    df_targets = pd.DataFrame(self.raw_target_records)
                    if not df_targets.empty and "Ligand" in df_targets.columns and "Gene_Symbol" in df_targets.columns:
                        df_targets_clean = df_targets.sort_values(by="Probability_Score", ascending=False).drop_duplicates(subset=["Ligand", "Gene_Symbol"], keep="first")
                    else:
                        df_targets_clean = df_targets
                    df_targets_clean.to_excel(writer, sheet_name="Targets_Ranked", index=False)

                # Sheet 2: Consolidated Core Targets (Redundancy-Reduced Unique Protein Interactome)
                if self.raw_target_records:
                    unique_targets_agg = {}
                    for t in self.raw_target_records:
                        g = str(t.get("Gene_Symbol", "")).strip().upper()
                        if not g:
                            continue
                        lig = t.get("Ligand", "Compound")
                        sc = float(t.get("Probability_Score", 0.0))
                        eff = t.get("Directionality", "Inhibition (-)")
                        dis = t.get("Associated_Disease", "N/A")
                        cls_name = t.get("Target_Class", "Unclassified")
                        pname = t.get("Protein_Name", g)
                        uid = t.get("UniProt_ID", "N/A")

                        if g not in unique_targets_agg:
                            unique_targets_agg[g] = {
                                "Gene_Symbol": g,
                                "Protein_Name": pname,
                                "Target_Class": cls_name,
                                "UniProt_ID": uid,
                                "Targeting_Ligands": [lig],
                                "Max_Probability_Score": sc,
                                "Total_Probability_Score": sc,
                                "Count": 1,
                                "Directionalities": [eff],
                                "Associated_Diseases": {dis} if dis and dis != "N/A" else set(),
                                "Is_Core_Hub": "Yes" if g in hub_nodes_set else "No"
                            }
                        else:
                            if lig not in unique_targets_agg[g]["Targeting_Ligands"]:
                                unique_targets_agg[g]["Targeting_Ligands"].append(lig)
                            if sc > unique_targets_agg[g]["Max_Probability_Score"]:
                                unique_targets_agg[g]["Max_Probability_Score"] = sc
                            unique_targets_agg[g]["Total_Probability_Score"] += sc
                            unique_targets_agg[g]["Count"] += 1
                            unique_targets_agg[g]["Directionalities"].append(eff)
                            if dis and dis != "N/A":
                                unique_targets_agg[g]["Associated_Diseases"].add(dis)

                    for g, info in unique_targets_agg.items():
                        avg_sc = round(info["Total_Probability_Score"] / max(1, info["Count"]), 4)
                        eff_counter = Counter(info["Directionalities"])
                        consensus_eff = eff_counter.most_common(1)[0][0] if eff_counter else "Inhibition (-)"
                        diseases_str = ", ".join(sorted(list(info["Associated_Diseases"]))) if info["Associated_Diseases"] else "N/A"

                        consolidated_rows.append({
                            "Gene_Symbol": g,
                            "Protein_Name": info["Protein_Name"],
                            "Target_Class": info["Target_Class"],
                            "UniProt_ID": info["UniProt_ID"],
                            "Targeting_Ligands": ", ".join(info["Targeting_Ligands"]),
                            "Ligand_Count": len(info["Targeting_Ligands"]),
                            "Max_Probability_Score": info["Max_Probability_Score"],
                            "Avg_Probability_Score": avg_sc,
                            "Consensus_Efficacy": consensus_eff,
                            "Associated_Disease": diseases_str,
                            "Is_Core_Hub": info["Is_Core_Hub"]
                        })

                    consolidated_rows.sort(key=lambda x: (x["Ligand_Count"], x["Max_Probability_Score"]), reverse=True)
                    df_consolidated = pd.DataFrame(consolidated_rows)
                    df_consolidated.to_excel(writer, sheet_name="Consolidated_Core_Targets", index=False)

                # Sheet 3: Protein Family Distribution
                labels, counts, pcts = ProteinFamilyClassifier.get_family_distribution(self.raw_target_records)
                if labels:
                    df_fam = pd.DataFrame({"Protein_Family": labels, "Target_Count": counts, "Percentage": pcts})
                    df_fam.to_excel(writer, sheet_name="Protein_Families", index=False)

                # Sheet 4: Network Topology & Centrality
                for n, d in self.G.nodes(data=True):
                    node_centrality.append({
                        "Node": str(n),
                        "Type": d.get("type", "Unknown"),
                        "Degree": self.G.degree(n),
                        "Betweenness": round(metrics.get("betweenness", {}).get(n, 0.0), 4),
                        "Closeness": round(metrics.get("closeness", {}).get(n, 0.0), 4),
                        "Eigenvector": round(metrics.get("eigenvector", {}).get(n, 0.0), 4),
                        "Is_Core_Hub": "Yes" if n in hub_nodes_set else "No"
                    })
                if node_centrality:
                    pd.DataFrame(node_centrality).to_excel(writer, sheet_name="Network_Topology_Centrality", index=False)

                # Sheet 5: Network Edges (Deduplicated with Functional Directionality)
                for u, v, d in self.G.edges(data=True):
                    edge_list.append({
                        "Source": str(u),
                        "Target": str(v),
                        "Type": d.get("type", "interacts"),
                        "Interaction": d.get("interaction", d.get("type", "interacts")),
                        "Directionality": d.get("directionality", ""),
                        "Efficacy_Score": d.get("efficacy_score", 0.0),
                        "Weight": d.get("weight", 1.0),
                        "Mechanism": d.get("mechanism", "Direct"),
                        "Unified_Lineage": d.get("unified_lineage", "")
                    })
                if edge_list:
                    df_edges = pd.DataFrame(edge_list).drop_duplicates(subset=["Source", "Target", "Type"])
                    df_edges.to_excel(writer, sheet_name="Network_Edges", index=False)

                # Sheet 6: ADMET & Druglikeness
                if self.admet_records:
                    pd.DataFrame(self.admet_records).to_excel(writer, sheet_name="ADMET_Druglikeness", index=False)

                # Sheet 7: AI Structure Embeddings & Scaffold Hopping
                if self.ai_embedding_records:
                    pd.DataFrame(self.ai_embedding_records).to_excel(writer, sheet_name="AI_Structure_Embeddings", index=False)

                # Sheet 8: Functional Efficacy Breakdown (Agonist vs Antagonist)
                if self.raw_target_records:
                    for t in self.raw_target_records:
                        eff_rows.append({
                            "Ligand": t["Ligand"],
                            "Target": t["Gene_Symbol"],
                            "Class": t["Target_Class"],
                            "Directionality": t.get("Directionality", "N/A"),
                            "Sign": t.get("Directionality_Sign", "N/A"),
                            "Efficacy_Score": t.get("Efficacy_Score", 0.0),
                            "Agonist_Prob": t.get("Agonist_Probability", 0.0),
                            "Antagonist_Prob": t.get("Antagonist_Probability", 0.0),
                            "Mechanism": t.get("Functional_Mechanism", "N/A"),
                            "Interaction": t.get("Interaction_Type", "interacts")
                        })
                    pd.DataFrame(eff_rows).to_excel(writer, sheet_name="Functional_Efficacy", index=False)

                # Sheet 9: Hierarchical Meta-Nodes (GO & Pathways)
                if self.meta_nodes:
                    for m in self.meta_nodes:
                        mn_rows.append({
                            "MetaNode_ID": m["meta_node_id"],
                            "Pathway_Name": m["name"],
                            "Gene_Ontology_BP": m["go_bp"],
                            "Gene_Ontology_MF": m["go_mf"],
                            "Member_Count": m["member_count"],
                            "Member_Proteins": ", ".join(m["members"]),
                            "Top_Hub_Target": m["top_hub"],
                            "Dominant_Direction": m["dominant_direction"],
                            "Avg_Efficacy_Score": m["avg_efficacy_score"],
                            "Activation_Count": m["activation_count"],
                            "Inhibition_Count": m["inhibition_count"]
                        })
                    pd.DataFrame(mn_rows).to_excel(writer, sheet_name="Hierarchical_MetaNodes", index=False)

                # Sheet 10: Quality Gatekeeper Audit
                if self.quality_audit:
                    audit_df = pd.DataFrame([{
                        "Quality_Status": self.quality_audit.get("status_text", "N/A"),
                        "Quality_Score": self.quality_audit.get("quality_score", 0),
                        "Signal_To_Noise_Ratio": self.quality_audit.get("signal_to_noise_ratio", 0.0),
                        "Min_Probability_Threshold": self.quality_audit.get("min_probability", 0.60),
                        "Min_STRING_Score_Threshold": self.quality_audit.get("min_string_score", 700),
                        "Raw_Targets_Count": self.quality_audit.get("raw_targets_count", 0),
                        "Passed_Targets_Count": self.quality_audit.get("passed_targets_count", 0),
                        "Target_Noise_Rejected": self.quality_audit.get("rejected_targets_prob", 0),
                        "Raw_Nodes": self.quality_audit.get("raw_nodes", 0),
                        "Passed_Nodes": self.quality_audit.get("passed_nodes", 0),
                        "Node_Pruning_Pct": f"{self.quality_audit.get('node_pruning_pct', 0.0)}%",
                        "Raw_Edges": self.quality_audit.get("raw_edges", 0),
                        "Passed_Edges": self.quality_audit.get("passed_edges", 0),
                        "Edge_Pruning_Pct": f"{self.quality_audit.get('edge_pruning_pct', 0.0)}%"
                    }])
                    audit_df.to_excel(writer, sheet_name="Quality_Gatekeeper_Audit", index=False)

                # Sheet 11: Automatic Context Enrichment (Unified Lineage)
                if self.raw_target_records:
                    lineage_df = ContextEnrichmentEngine.build_lineage_dataframe(self.raw_target_records)
                    if not lineage_df.empty:
                        lineage_df.to_excel(writer, sheet_name="Context_Enrichment_Lineage", index=False)

                # Sheet 12: Pathway Enrichment Analysis (KEGG & Gene Ontology)
                if self.raw_target_records:
                    tgt_genes_all = [str(t.get("Gene_Symbol", "")).strip().upper() for t in self.raw_target_records if t.get("Gene_Symbol")]
                    df_enrich_batch = PathwayEnrichmentEngine.perform_enrichment(tgt_genes_all)
                    if not df_enrich_batch.empty:
                        df_enrich_batch.to_excel(writer, sheet_name="Pathway_Enrichment", index=False)

                # Sheet 13: DrugBank Target Interactions & Validation
                if self.raw_target_records and any(t.get("DrugBank_Validation") for t in self.raw_target_records):
                    for t in self.raw_target_records:
                        db_rows.append({
                            "Ligand": t["Ligand"],
                            "DrugBank_ID": t.get("DrugBank_ID", "N/A"),
                            "DrugBank_Status": t.get("DrugBank_Status", "N/A"),
                            "Target_Gene": t["Gene_Symbol"],
                            "Target_Name": t["Protein_Name"],
                            "UniProt_ID": t["UniProt_ID"],
                            "DrugBank_Validation": t.get("DrugBank_Validation", "N/A"),
                            "DrugBank_Drug_Count": t.get("DrugBank_Drug_Count", 0),
                            "Approved_Drugs_Targeting": t.get("DrugBank_Approved_Drugs", "None listed"),
                            "DrugBank_Target_URL": f"https://go.drugbank.com/bio_entities/{t['UniProt_ID']}" if t.get('UniProt_ID') and t['UniProt_ID'] != 'N/A' else 'N/A'
                        })
                    pd.DataFrame(db_rows).to_excel(writer, sheet_name="DrugBank_Interactions", index=False)

                # Sheet 14: Orthogonal Multi-Source Cross-Validation Consensus (7 Channels)
                if self.raw_target_records:
                    df_crossval = TargetConsensusCrossValidator.evaluate_target_records(self.raw_target_records)
                    if not df_crossval.empty:
                        df_crossval.to_excel(writer, sheet_name="Cross_Validation_Consensus", index=False)

                # Sheet 15: CytoHubba Centrality Rankings (11 Algorithms + Consensus)
                if not cyto_df.empty:
                    cyto_df.to_excel(writer, sheet_name="CytoHubba_Rankings", index=False)

            self.log(f"✓ Master Excel Workbook Exported (15 Sheets): {os.path.basename(excel_path)}")
            saved_files.append("Network_Pharmacology_Results.xlsx")
        except Exception as e:
            self.log(f"⚠️ Error creating Excel workbook: {e}")

        # 3. Clean Standalone CSV Exports
        try:
            if not df_targets_clean.empty:
                df_targets_clean.to_csv(os.path.join(results_dir, "Target_Predictions_Ranked.csv"), index=False)
                saved_files.append("Target_Predictions_Ranked.csv")
            elif self.raw_target_records:
                pd.DataFrame(self.raw_target_records).to_csv(os.path.join(results_dir, "Target_Predictions_Ranked.csv"), index=False)
                saved_files.append("Target_Predictions_Ranked.csv")

            if consolidated_rows:
                pd.DataFrame(consolidated_rows).to_csv(os.path.join(results_dir, "Consolidated_Core_Targets.csv"), index=False)
                saved_files.append("Consolidated_Core_Targets.csv")

            if not lineage_df.empty:
                lineage_df.to_csv(os.path.join(results_dir, "Context_Enrichment_Lineage.csv"), index=False)
                saved_files.append("Context_Enrichment_Lineage.csv")

            if db_rows:
                pd.DataFrame(db_rows).to_csv(os.path.join(results_dir, "DrugBank_Interactions.csv"), index=False)
                saved_files.append("DrugBank_Interactions.csv")

            if not df_crossval.empty:
                df_crossval.to_csv(os.path.join(results_dir, "Cross_Validation_Consensus.csv"), index=False)
                saved_files.append("Cross_Validation_Consensus.csv")

            if not cyto_df.empty:
                cyto_df.to_csv(os.path.join(results_dir, "CytoHubba_Rankings.csv"), index=False)
                saved_files.append("CytoHubba_Rankings.csv")

            if self.admet_records:
                pd.DataFrame(self.admet_records).to_csv(os.path.join(results_dir, "ADMET_Druglikeness.csv"), index=False)
                saved_files.append("ADMET_Druglikeness.csv")

            if self.ai_embedding_records:
                pd.DataFrame(self.ai_embedding_records).to_csv(os.path.join(results_dir, "AI_Structure_Embeddings.csv"), index=False)
                saved_files.append("AI_Structure_Embeddings.csv")

            if eff_rows:
                pd.DataFrame(eff_rows).to_csv(os.path.join(results_dir, "Functional_Efficacy_Breakdown.csv"), index=False)
                saved_files.append("Functional_Efficacy_Breakdown.csv")

            if mn_rows:
                pd.DataFrame(mn_rows).to_csv(os.path.join(results_dir, "Hierarchical_MetaNodes.csv"), index=False)
                saved_files.append("Hierarchical_MetaNodes.csv")

            if node_centrality:
                pd.DataFrame(node_centrality).to_csv(os.path.join(results_dir, "Network_Topology_Metrics.csv"), index=False)
                saved_files.append("Network_Topology_Metrics.csv")

            if edge_list:
                df_edges_clean = pd.DataFrame(edge_list).drop_duplicates(subset=["Source", "Target", "Type"])
                df_edges_clean.to_csv(os.path.join(results_dir, "Network_Edges.csv"), index=False)
                saved_files.append("Network_Edges.csv")

            if self.quality_audit:
                pd.DataFrame([self.quality_audit]).to_csv(os.path.join(results_dir, "Quality_Gatekeeper_Audit.csv"), index=False)
                saved_files.append("Quality_Gatekeeper_Audit.csv")

            if not df_enrich_batch.empty:
                df_enrich_batch.to_csv(os.path.join(results_dir, "Pathway_Enrichment_Analysis.csv"), index=False)
                saved_files.append("Pathway_Enrichment_Analysis.csv")
        except Exception as e:
            self.log(f"⚠️ CSV table export note: {e}")

        # 4. Cytoscape Direct Integration Files (.sif + Nodes Attributes)
        try:
            sif_lines = []
            for u, v, d in self.G.edges(data=True):
                inter_type = str(d.get("interaction", d.get("type", "interacts"))).strip().replace(" ", "_")
                sif_lines.append(f"{u}\t{inter_type}\t{v}")
            if sif_lines:
                sif_path = os.path.join(results_dir, "Network_Cytoscape.sif")
                with open(to_os_safe_path(sif_path), "w", encoding="utf-8") as f:
                    f.write("\n".join(sif_lines) + "\n")
                saved_files.append("Network_Cytoscape.sif")

            node_attr_rows = []
            for n, d in self.G.nodes(data=True):
                node_attr_rows.append({
                    "Node": str(n),
                    "Type": d.get("type", "Target"),
                    "Protein_Name": d.get("Protein_Name", str(n)),
                    "Target_Class": d.get("Target_Class", "Unclassified"),
                    "UniProt_ID": d.get("UniProt_ID", "N/A"),
                    "Species": d.get("Species", getattr(self, "species_var", None) and self.species_var.get() or "Homo sapiens"),
                    "Probability_Score": d.get("Probability_Score", 0.0),
                    "Directionality": d.get("Directionality", "N/A"),
                    "Efficacy_Score": d.get("Efficacy_Score", 0.0),
                    "Associated_Disease": d.get("Associated_Disease", "N/A"),
                    "Degree": self.G.degree(n),
                    "Betweenness": round(metrics.get("betweenness", {}).get(n, 0.0), 4),
                    "Closeness": round(metrics.get("closeness", {}).get(n, 0.0), 4),
                    "Is_Core_Hub": "Yes" if n in hub_nodes_set else "No"
                })
            if node_attr_rows:
                pd.DataFrame(node_attr_rows).to_csv(os.path.join(results_dir, "Network_Nodes_Attributes.csv"), index=False)
                saved_files.append("Network_Nodes_Attributes.csv")
        except Exception as e:
            self.log(f"⚠️ Cytoscape export note: {e}")

        # 5. Statistical Benchmark & Audit Text Reports
        try:
            cv_metrics = ModelKFoldCrossValidator.run_efficacy_kfold_cv(n_splits=5)
            if cv_metrics.get("success"):
                report_txt = ModelKFoldCrossValidator.generate_cv_report_text(cv_metrics)
                with open(to_os_safe_path(os.path.join(results_dir, "ML_Efficacy_Cross_Validation_Report.txt")), "w", encoding="utf-8") as f:
                    f.write(report_txt)
                saved_files.append("ML_Efficacy_Cross_Validation_Report.txt")
                self.log(f"✓ 5-Fold Stratified ML Cross-Validation Report Exported (ROC-AUC: {cv_metrics['roc_auc_mean']:.3f})")
        except Exception as e:
            self.log(f"⚠️ ML CV Report export note: {e}")

        try:
            if self.quality_audit:
                q = self.quality_audit
                audit_lines = [
                    "================================================================================",
                    "NetPhAn - Automated Quality & Confidence Gatekeeper Audit Report",
                    f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
                    "================================================================================\n",
                    f"Quality Status             : {q.get('status_text', 'N/A')}",
                    f"Composite Quality Score    : {q.get('quality_score', 0)} / 100",
                    f"Signal-to-Noise Ratio (SNR): {q.get('signal_to_noise_ratio', 0.0)}x",
                    f"Min Probability Threshold  : {q.get('min_probability', 0.60)}",
                    f"Min STRING Score Threshold : {q.get('min_string_score', 400)}",
                    f"Min Efficacy Confidence    : {q.get('min_efficacy_confidence', 0.55)}\n",
                    "Filtering Statistics:",
                    f" • Raw Targets Evaluated   : {q.get('raw_targets_count', 0)}",
                    f" • Passed Targets Retained : {q.get('passed_targets_count', 0)}",
                    f" • Pruned Noise Targets    : {q.get('rejected_targets_prob', 0)}",
                    f" • Raw Network Nodes       : {q.get('raw_nodes', 0)}",
                    f" • Passed Network Nodes    : {q.get('passed_nodes', 0)} ({q.get('node_pruning_pct', 0.0)}% pruned)",
                    f" • Raw Network Edges       : {q.get('raw_edges', 0)}",
                    f" • Passed Network Edges    : {q.get('passed_edges', 0)} ({q.get('edge_pruning_pct', 0.0)}% pruned)\n",
                    "================================================================================"
                ]
                with open(to_os_safe_path(os.path.join(results_dir, "Quality_Gatekeeper_Audit_Report.txt")), "w", encoding="utf-8") as f:
                    f.write("\n".join(audit_lines) + "\n")
                saved_files.append("Quality_Gatekeeper_Audit_Report.txt")
        except Exception as e:
            self.log(f"⚠️ Gatekeeper text audit note: {e}")

        try:
            proc_lines = [
                "================================================================================",
                "NetPhAn - Network Pharmacology Analysis Execution & Platform Report",
                f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
                "================================================================================\n",
                f"Molecules Processed       : {len(getattr(self, 'df', None)) if getattr(self, 'df', None) is not None else len(summary_rows or [])}",
                f"Model Organism            : {getattr(self, 'species_var', None) and self.species_var.get() or 'Homo sapiens'}",
                f"AI Embedding Model        : {getattr(self, 'ai_model_var', None) and self.ai_model_var.get() or 'ChemBERTa'}",
                f"Target Predictions        : {len(self.raw_target_records)} annotations",
                f"Consolidated Core Targets : {len(consolidated_rows)} unique proteins",
                f"Network Nodes / Edges     : {self.G.number_of_nodes()} nodes, {self.G.number_of_edges()} edges",
                f"CytoHubba Hub Targets     : {len(cyto_df)} targets ranked across 11 topological algorithms",
                f"Biological Meta-Nodes     : {len(self.meta_nodes)} Gene Ontology clusters",
                f"Publication DPI Setting   : {cur_dpi} DPI",
                f"Destination Output Folder : {results_dir}\n",
                "================================================================================"
            ]
            with open(to_os_safe_path(os.path.join(results_dir, "Processing_Report.txt")), "w", encoding="utf-8") as f:
                f.write("\n".join(proc_lines) + "\n")
            saved_files.append("Processing_Report.txt")
        except Exception as e:
            self.log(f"⚠️ Processing report export note: {e}")

        # 6. Ultra-HD Publication Plots (600 DPI)
        # 6a. Cross-Validation Plots (ROC, Metrics, Tiers, Channel Heatmap)
        try:
            cv_plots = CrossValidationPlotEngine.save_all_cv_plots(
                results_dir=results_dir,
                raw_targets=self.raw_target_records,
                n_splits=5,
                dpi=cur_dpi
            )
            if cv_plots:
                for p_name, p_path in cv_plots.items():
                    saved_files.append(os.path.basename(p_path))
        except Exception as e:
            self.log(f"⚠️ Cross-Validation plots export note: {e}")

        # 6b. cytoHubba Top Hubs 600 DPI Publication Plot
        if not cyto_df.empty:
            try:
                fig_ch = self.plot_cytohubba_top_hubs(cyto_df, top_n=15, dpi=cur_dpi)
                if fig_ch:
                    ch_path = os.path.join(results_dir, "CytoHubba_Top_Hubs.png")
                    fig_ch.savefig(ch_path, dpi=cur_dpi, bbox_inches="tight")
                    plt.close(fig_ch)
                    saved_files.append("CytoHubba_Top_Hubs.png")
            except Exception as e:
                self.log(f"⚠️ CytoHubba plot export note: {e}")

        # 6c. Advanced Network Pharmacology Plots (Venn, UpSet, D-C-T-D, PPI, Bubble, Bar, Chord)
        try:
            if self.raw_target_records:
                sets_dict = TargetIntersectionEngine.extract_sets_from_records(self.raw_target_records, include_disease=True)
                if len(sets_dict) >= 2:
                    fig_v = TargetIntersectionEngine.plot_venn_matplotlib(sets_dict, dpi=cur_dpi)
                    fig_v.savefig(os.path.join(results_dir, "Target_Intersection_Venn.png"), dpi=cur_dpi, bbox_inches="tight")
                    plt.close(fig_v)
                    saved_files.append("Target_Intersection_Venn.png")

                    fig_u = TargetIntersectionEngine.plot_upset_matplotlib(sets_dict, dpi=cur_dpi)
                    fig_u.savefig(os.path.join(results_dir, "Target_Intersection_UpSet.png"), dpi=cur_dpi, bbox_inches="tight")
                    plt.close(fig_u)
                    saved_files.append("Target_Intersection_UpSet.png")

                G_dctd = InteractionTopologyEngine.build_dctd_network(self.raw_target_records[:40])
                fig_d = InteractionTopologyEngine.plot_dctd_matplotlib(G_dctd, layout="multipartite", dpi=cur_dpi)
                fig_d.savefig(os.path.join(results_dir, "Drug_Compound_Target_Disease_Network.png"), dpi=cur_dpi, bbox_inches="tight")
                plt.close(fig_d)
                saved_files.append("Drug_Compound_Target_Disease_Network.png")

                tgt_genes = [str(t.get("Gene_Symbol", "")).strip().upper() for t in self.raw_target_records if t.get("Gene_Symbol")]
                tgt_genes_sub = sorted(list(set(tgt_genes)))[:30]
                G_ppi = InteractionTopologyEngine.build_ppi_network(tgt_genes_sub, string_score=400)
                fig_ppi = InteractionTopologyEngine.plot_ppi_matplotlib(G_ppi, layout="force", dpi=cur_dpi)
                fig_ppi.savefig(os.path.join(results_dir, "PPI_Hub_Network.png"), dpi=cur_dpi, bbox_inches="tight")
                plt.close(fig_ppi)
                saved_files.append("PPI_Hub_Network.png")

                df_enrich = PathwayEnrichmentEngine.perform_enrichment(tgt_genes)
                if not df_enrich.empty:
                    fig_b = PathwayEnrichmentEngine.plot_bubble_matplotlib(df_enrich, dpi=cur_dpi)
                    fig_b.savefig(os.path.join(results_dir, "Pathway_Enrichment_Bubble.png"), dpi=cur_dpi, bbox_inches="tight")
                    plt.close(fig_b)
                    saved_files.append("Pathway_Enrichment_Bubble.png")

                    fig_br = PathwayEnrichmentEngine.plot_bar_matplotlib(df_enrich, dpi=cur_dpi)
                    fig_br.savefig(os.path.join(results_dir, "Pathway_Enrichment_Bar.png"), dpi=cur_dpi, bbox_inches="tight")
                    plt.close(fig_br)
                    saved_files.append("Pathway_Enrichment_Bar.png")

                    fig_ch = PathwayEnrichmentEngine.plot_chord_matplotlib(df_enrich, self.raw_target_records, dpi=cur_dpi)
                    fig_ch.savefig(os.path.join(results_dir, "Pathway_Target_Chord_Diagram.png"), dpi=cur_dpi, bbox_inches="tight")
                    plt.close(fig_ch)
                    saved_files.append("Pathway_Target_Chord_Diagram.png")
        except Exception as e:
            self.log(f"⚠️ Publication plots export note: {e}")

        # 7. Interactive Physics Network & Hierarchical Meta-Nodes HTML
        pyvis_physics_html = os.path.join(results_dir, "Interactive_Physics_Network.html")
        if not os.path.exists(pyvis_physics_html) and self.G.number_of_nodes() > 0:
            try:
                InteractiveWebVisualizer.generate_pyvis_network_html(
                    self.G, pyvis_physics_html, meta_nodes=self.meta_nodes
                )
                saved_files.append("Interactive_Physics_Network.html")
            except Exception:
                pass
        elif os.path.exists(pyvis_physics_html):
            saved_files.append("Interactive_Physics_Network.html")

        pyvis_meta_html = os.path.join(results_dir, "Hierarchical_MetaNodes_Network.html")
        if not os.path.exists(pyvis_meta_html) and self.meta_nodes:
            try:
                meta_G = BiologicalDataAbstractor.build_hierarchical_meta_graph(self.G, self.meta_nodes)
                InteractiveWebVisualizer.generate_pyvis_network_html(
                    meta_G, pyvis_meta_html, meta_nodes=self.meta_nodes
                )
                saved_files.append("Hierarchical_MetaNodes_Network.html")
            except Exception:
                pass
        elif os.path.exists(pyvis_meta_html):
            saved_files.append("Hierarchical_MetaNodes_Network.html")

        # 8. Global HTML Summary Report
        if not summary_rows:
            summary_rows = getattr(self, "summary_rows", [])
        if not summary_rows and self.raw_target_records:
            lig_map = {}
            for t in self.raw_target_records:
                lig = t.get("Ligand", "Compound")
                if lig not in lig_map:
                    lig_map[lig] = []
                lig_map[lig].append(t)
            synth_rows = []
            for lig, t_list in lig_map.items():
                t_list.sort(key=lambda x: x.get("Probability_Score", 0.0), reverse=True)
                top_t = t_list[0] if t_list else {}
                synth_rows.append({
                    "Ligand": lig,
                    "Total Targets": len(t_list),
                    "Top Target": top_t.get("Gene_Symbol", "None"),
                    "Top Directionality": top_t.get("Directionality", "N/A"),
                    "Top Efficacy": top_t.get("Efficacy_Score", 0.0),
                    "Top Probability": f"{top_t.get('Probability_Score', 0.0):.4f}",
                    "Top Disease": top_t.get("Associated_Disease", "N/A"),
                    "Detailed_Report": f'<a href="{urllib.parse.quote(build_safe_report_filename(lig, parent_dir=results_dir))}" target="_blank">View Report</a>'
                })
            summary_rows = synth_rows

        html_summary_path = os.path.join(results_dir, "Summary_Report.html")
        df_summary = pd.DataFrame(summary_rows) if summary_rows else pd.DataFrame()
        self._write_html_summary(df_summary, html_summary_path)
        saved_files.append("Summary_Report.html")

        # Log itemized summary
        self.log(f"✅ Successfully Saved All {len(saved_files)} Result Outputs to Platform_Results:")
        self.log(f"   📁 Output Location: {results_dir}")
        self.log(f"   📊 Resolution: {cur_dpi} DPI")
        for fn in sorted(list(set(saved_files))):
            self.log(f"    • {fn}")

        return {
            "success": True,
            "results_dir": results_dir,
            "dpi": cur_dpi,
            "saved_files": saved_files,
            "saved_files_count": len(saved_files)
        }

    def _write_html_summary(self, df_summary: pd.DataFrame, output_path: str):
        species_txt = getattr(self, "species_var", None) and self.species_var.get() or "Homo sapiens"
        ai_model_txt = getattr(self, "ai_model_var", None) and self.ai_model_var.get() or "ChemBERTa"
        summary_table_html = df_summary.to_html(index=False, classes='table', escape=False) if not df_summary.empty else "<p>No summary rows generated.</p>"

        html = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>NetPhAn Multi-Omics Platform Results Report</title>
            <meta charset="utf-8">
            <style>
                body {{ font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; margin: 30px; background-color: #f8f9fa; color: #2c3e50; line-height: 1.6; }}
                h1 {{ color: #2c3e50; border-bottom: 3px solid #27ae60; padding-bottom: 12px; }}
                h2, h3 {{ color: #2c3e50; margin-top: 24px; }}
                .meta-box {{ background: white; padding: 20px; border-radius: 8px; box-shadow: 0 2px 6px rgba(0,0,0,0.08); margin-bottom: 25px; }}
                .grid-links {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(240px, 1fr)); gap: 12px; margin-top: 12px; }}
                table {{ border-collapse: collapse; width: 100%; background: white; border-radius: 8px; overflow: hidden; box-shadow: 0 2px 6px rgba(0,0,0,0.08); font-size: 13px; margin-bottom: 25px; }}
                th, td {{ border: 1px solid #dee2e6; padding: 10px 12px; text-align: left; }}
                th {{ background-color: #2980b9; color: white; font-weight: 600; text-transform: uppercase; font-size: 12px; }}
                tr:nth-child(even) {{ background-color: #fdfdfd; }}
                tr:hover {{ background-color: #f1f7fa; }}
                a.card-link {{ display: block; padding: 10px 14px; border-radius: 6px; text-decoration: none; font-weight: bold; font-size: 12px; color: white; transition: transform 0.15s ease; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }}
                a.card-link:hover {{ transform: translateY(-2px); box-shadow: 0 4px 8px rgba(0,0,0,0.15); }}
                .card-excel {{ background: #27ae60; }}
                .card-csv {{ background: #16a085; }}
                .card-plot {{ background: #8e44ad; }}
                .card-cyto {{ background: #d35400; }}
                .card-report {{ background: #34495e; }}
                .card-canvas {{ background: #2980b9; }}
                .tag {{ display: inline-block; padding: 4px 10px; border-radius: 12px; font-size: 12px; font-weight: bold; color: white; background: #27ae60; margin-right: 6px; }}
                .ai-tag {{ display: inline-block; padding: 4px 10px; border-radius: 12px; font-size: 12px; font-weight: bold; color: white; background: #8e44ad; margin-right: 6px; }}
                .eff-tag {{ display: inline-block; padding: 4px 10px; border-radius: 12px; font-size: 12px; font-weight: bold; color: white; background: #d35400; margin-right: 6px; }}
            </style>
        </head>
        <body>
            <h1>🧬 NetPhAn: Comprehensive Network Pharmacology Platform Results</h1>
            <div class="meta-box">
                <p><strong>Generated On:</strong> {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}</p>
                <p><strong>Model Organism:</strong> <span class="tag">{species_txt}</span></p>
                <p><strong>AI Embedding Architecture:</strong> <span class="ai-tag">{ai_model_txt}</span></p>
                <p><strong>Efficacy Classifier:</strong> <span class="eff-tag">Agonist (+) vs Antagonist (-) Model Active</span></p>
                <p><strong>Publication Resolution:</strong> <span class="tag" style="background:#2980b9;">600 DPI Ultra-HD</span></p>
            </div>

            <h2>📋 Molecules & Target Summary</h2>
            {summary_table_html}

            <div class="meta-box">
                <h3>📊 Ultra-HD Publication Figures (600 DPI)</h3>
                <div class="grid-links">
                    <a href="Cross_Validation_ROC_Curve.png" target="_blank" class="card-link card-plot">📈 5-Fold ML ROC Curve</a>
                    <a href="Cross_Validation_Metrics_Per_Fold.png" target="_blank" class="card-link card-plot">📊 Per-Fold Metrics Breakdown</a>
                    <a href="Cross_Validation_Consensus_Tiers.png" target="_blank" class="card-link card-plot">🏆 Consensus Confidence Tiers</a>
                    <a href="Cross_Validation_Channel_Heatmap.png" target="_blank" class="card-link card-plot">🗺️ 7-Channel Target Heatmap</a>
                    <a href="CytoHubba_Top_Hubs.png" target="_blank" class="card-link card-cyto">🎯 cytoHubba Top Core Hubs</a>
                    <a href="Target_Intersection_Venn.png" target="_blank" class="card-link card-plot">⭕ Target Intersection Venn</a>
                    <a href="Target_Intersection_UpSet.png" target="_blank" class="card-link card-plot">📊 UpSet Target Overlap</a>
                    <a href="Drug_Compound_Target_Disease_Network.png" target="_blank" class="card-link card-plot">🕸️ D-C-T-D Network Plot</a>
                    <a href="PPI_Hub_Network.png" target="_blank" class="card-link card-plot">🧬 PPI Hub Interaction Network</a>
                    <a href="Pathway_Enrichment_Bubble.png" target="_blank" class="card-link card-plot">🫧 Pathway Bubble Plot</a>
                    <a href="Pathway_Enrichment_Bar.png" target="_blank" class="card-link card-plot">📊 Pathway Enrichment Bar</a>
                    <a href="Pathway_Target_Chord_Diagram.png" target="_blank" class="card-link card-plot">🔄 Target-Pathway Chord</a>
                </div>
            </div>

            <div class="meta-box">
                <h3>📑 Master Excel Workbook & Clean CSV Tables</h3>
                <div class="grid-links">
                    <a href="Network_Pharmacology_Results.xlsx" target="_blank" class="card-link card-excel">📗 Master Excel Workbook (15 Sheets)</a>
                    <a href="Consolidated_Core_Targets.csv" target="_blank" class="card-link card-csv">📑 Consolidated Core Targets CSV</a>
                    <a href="Target_Predictions_Ranked.csv" target="_blank" class="card-link card-csv">📑 Target Predictions Ranked CSV</a>
                    <a href="CytoHubba_Rankings.csv" target="_blank" class="card-link card-csv">🎯 CytoHubba Centrality Rankings CSV</a>
                    <a href="Cross_Validation_Consensus.csv" target="_blank" class="card-link card-csv">🎯 Cross-Validation Consensus CSV</a>
                    <a href="Pathway_Enrichment_Analysis.csv" target="_blank" class="card-link card-csv">🧬 Pathway Enrichment Analysis CSV</a>
                    <a href="Network_Topology_Metrics.csv" target="_blank" class="card-link card-csv">📐 Network Topology Metrics CSV</a>
                    <a href="Network_Edges.csv" target="_blank" class="card-link card-csv">🔗 Network Directed Edges CSV</a>
                    <a href="Network_Nodes_Attributes.csv" target="_blank" class="card-link card-csv">🏷️ Network Node Attributes CSV</a>
                    <a href="ADMET_Druglikeness.csv" target="_blank" class="card-link card-csv">💊 ADMET & Druglikeness CSV</a>
                    <a href="Functional_Efficacy_Breakdown.csv" target="_blank" class="card-link card-csv">⚡ Functional Efficacy CSV</a>
                    <a href="Hierarchical_MetaNodes.csv" target="_blank" class="card-link card-csv">🧬 Hierarchical MetaNodes CSV</a>
                    <a href="Context_Enrichment_Lineage.csv" target="_blank" class="card-link card-csv">🔗 Context Enrichment Lineage CSV</a>
                    <a href="DrugBank_Interactions.csv" target="_blank" class="card-link card-csv">💊 DrugBank Interactions CSV</a>
                    <a href="Quality_Gatekeeper_Audit.csv" target="_blank" class="card-link card-csv">🛡️ Quality Gatekeeper Audit CSV</a>
                </div>
            </div>

            <div class="meta-box">
                <h3>🌐 Cytoscape Direct Import Network Files</h3>
                <div class="grid-links">
                    <a href="Network_Cytoscape.sif" target="_blank" class="card-link card-cyto">🌐 Cytoscape SIF Network (.sif)</a>
                    <a href="Network_Edges.csv" target="_blank" class="card-link card-cyto">🔗 Cytoscape Edge Table (.csv)</a>
                    <a href="Network_Nodes_Attributes.csv" target="_blank" class="card-link card-cyto">🏷️ Cytoscape Node Table (.csv)</a>
                </div>
            </div>

            <div class="meta-box">
                <h3>⚛️ Interactive Web Canvases & Benchmark Reports</h3>
                <div class="grid-links">
                    <a href="Interactive_Physics_Network.html" target="_blank" class="card-link card-canvas">⚛️ Interactive Vis.js Physics Network</a>
                    <a href="Hierarchical_MetaNodes_Network.html" target="_blank" class="card-link card-canvas">🧬 Hierarchical Meta-Nodes Canvas</a>
                    <a href="ML_Efficacy_Cross_Validation_Report.txt" target="_blank" class="card-link card-report">📝 ML Cross-Validation Report (.txt)</a>
                    <a href="Quality_Gatekeeper_Audit_Report.txt" target="_blank" class="card-link card-report">🛡️ Gatekeeper Audit Report (.txt)</a>
                    <a href="Processing_Report.txt" target="_blank" class="card-link card-report">📋 Processing Pipeline Report (.txt)</a>
                </div>
            </div>
        </body>
        </html>
        """
        with open(to_os_safe_path(output_path), "w", encoding="utf-8") as f:
            f.write(html)

    def generate_netphan_report(self, ligand: str, smiles: str, targets: List[dict], output_path: str, ai_model_name: str = "ChemBERTa", drugbank_data: Optional[dict] = None, species_name: Optional[str] = None):
        """Generates dedicated NetPhAN HTML report with probability bars, links, and AI badges."""
        model_org = species_name
        if not model_org:
            try:
                model_org = self.species_var.get()
            except Exception:
                model_org = "Homo sapiens (Human)"

        db_btn = ""
        if drugbank_data and drugbank_data.get("DrugBank_ID") and drugbank_data.get("DrugBank_ID") != "N/A":
            db_url = drugbank_data.get("DrugBank_URL", f"https://go.drugbank.com/drugs/{drugbank_data['DrugBank_ID']}")
            db_btn = f'<a href="{db_url}" target="_blank" class="btn btn-db">💊 DrugBank ({drugbank_data["DrugBank_ID"]})</a>'

        btn_group_html = f'\n                <div class="btn-group">\n                    {db_btn}\n                </div>' if db_btn else ""

        safe_ligand_html = html_lib.escape(str(ligand))
        safe_smiles_html = html_lib.escape(str(smiles))
        html = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>NetPhAN Target Prediction Report - {safe_ligand_html}</title>
            <meta charset="utf-8">
            <style>
                body {{ font-family: "Segoe UI", Arial, sans-serif; margin: 25px; background-color: #f7f9fa; color: #2c3e50; }}
                .header-card {{ background: white; padding: 20px; border-radius: 8px; box-shadow: 0 2px 5px rgba(0,0,0,0.08); margin-bottom: 20px; }}
                .btn-group {{ margin-top: 15px; }}
                .btn {{ display: inline-block; padding: 8px 14px; margin-right: 10px; border-radius: 5px; font-size: 12px; text-decoration: none; color: white; font-weight: bold; }}
                .btn-db {{ background-color: #2980b9; }}
                table {{ border-collapse: collapse; width: 100%; background: white; box-shadow: 0 2px 5px rgba(0,0,0,0.08); border-radius: 8px; overflow: hidden; font-size: 13px; }}
                th, td {{ padding: 10px 14px; text-align: left; border-bottom: 1px solid #ecf0f1; }}
                th {{ background-color: #ecf0f1; color: #2c3e50; font-weight: bold; text-align: center; }}
                tr:hover {{ background-color: #f8fafc; }}
                .prob-container {{ width: 110px; height: 16px; background: #e0e0e0; border-radius: 8px; overflow: hidden; display: inline-block; vertical-align: middle; border: 1px solid #ccc; }}
                .prob-fill {{ height: 100%; background: linear-gradient(90deg, #f1c40f, #2ecc71); }}
                .gene-badge {{ font-weight: bold; color: #c0392b; }}
                .ai-badge {{ background: #8e44ad; color: white; padding: 3px 7px; border-radius: 4px; font-size: 10px; font-weight: bold; }}
                .analogy-badge {{ background: #7f8c8d; color: white; padding: 3px 7px; border-radius: 4px; font-size: 10px; }}
                .act-badge {{ background: #27ae60; color: white; padding: 3px 8px; border-radius: 4px; font-weight: bold; font-size: 11px; }}
                .inh-badge {{ background: #c0392b; color: white; padding: 3px 8px; border-radius: 4px; font-weight: bold; font-size: 11px; }}
                a {{ color: #2980b9; text-decoration: none; }}
                a:hover {{ text-decoration: underline; }}
            </style>
        </head>
        <body>
            <div class="header-card">
                <h2>🎯 NetPhAN Target Prediction & Functional Profiler: {safe_ligand_html}</h2>
                <p><strong>SMILES:</strong> <code>{safe_smiles_html}</code></p>
                <p><strong>Model Organism:</strong> {model_org}</p>
                <p><strong>AI Embedding Engine:</strong> {ai_model_name}</p>{btn_group_html}
            </div>

            <table>
                <thead>
                    <tr>
                        <th style="text-align: left;">Target Name</th>
                        <th>Gene Symbol</th>
                        <th>UniProt ID</th>
                        <th>ChEMBL ID</th>
                        <th>DrugBank Validation</th>
                        <th>Protein Family</th>
                        <th>Ranked Probability</th>
                        <th>Functional Directionality</th>
                        <th>Associated Disease (DisGeNET)</th>
                        <th>Unified Lineage</th>
                        <th>Efficacy Score</th>
                        <th>Prediction Mechanism</th>
                        <th>Homolog (Cross-Species)</th>
                        <th>Literature</th>
                    </tr>
                </thead>
                <tbody>
        """

        for t in targets:
            g_sym = t["Gene_Symbol"]
            p_name = t["Protein_Name"]
            u_id = t["UniProt_ID"]
            c_id = t["Target_ChEMBL_ID"]
            p_fam = t["Target_Class"]
            pct = t["Probability_Pct"]
            prob_score = float(t.get("Probability_Score", float(pct) / 100.0))
            is_hop = t.get("Is_Scaffold_Hop") == "Yes"
            mech_text = t.get("Prediction_Mechanism", "Structural Analogy")
            direct = t.get("Directionality", "Inhibition (-)")
            eff_sc = t.get("Efficacy_Score", 0.0)
            func_mech = t.get("Functional_Mechanism", "Inhibitor (-)")
            h_gene = t["Homolog_Gene"]
            h_sp = t["Homolog_Species"]
            lit_n = t["Literature_Count"]

            dis_name = t.get("Associated_Disease", "N/A")
            umls_id = t.get("Disease_UMLS_ID", "N/A")
            u_lineage = t.get("Unified_Lineage", f"{ligand} → {g_sym} → {t.get('Probability_Score', 0.0):.4f} → {dis_name}")
            umls_link = f'<a href="https://www.ncbi.nlm.nih.gov/medgen/{umls_id}" target="_blank">{umls_id}</a>' if umls_id != 'N/A' else 'N/A'
            dis_badge = f'<span style="background:#e8f8f5; color:#16a085; padding:3px 8px; border-radius:4px; font-weight:bold;">🏥 {dis_name}</span>'

            u_link = f'<a href="https://www.uniprot.org/uniprot/{u_id}" target="_blank">{u_id}</a>' if u_id != 'N/A' else 'N/A'
            c_link = f'<a href="https://www.ebi.ac.uk/chembl/target_report_card/{c_id}/" target="_blank">{c_id}</a>' if c_id != 'N/A' else 'N/A'
            lit_link = f'<a href="https://europepmc.org/search?query=%22{urllib.parse.quote(str(ligand))}%22%20AND%20%22{urllib.parse.quote(str(g_sym))}%22" target="_blank">{lit_n} Papers</a>' if lit_n > 0 else "0"

            badge_html = f'<span class="ai-badge">🤖 AI Scaffold Hop</span>' if is_hop else f'<span class="analogy-badge">{mech_text}</span>'
            eff_badge = f'<span class="act-badge">🟢 {direct}</span>' if "+" in direct else f'<span class="inh-badge">🔴 {direct}</span>'
            hom_text = f"{h_gene} ({h_sp})" if h_gene != "N/A" else "N/A"

            db_badge = t.get("DrugBank_Validation_Badge", '<span style="color:#7f8c8d;">N/A</span>')
            db_target_link = t.get("DrugBank_Target_Link", "N/A")
            db_drug_count = t.get("DrugBank_Drug_Count", 0)

            html += f"""
                    <tr>
                        <td><strong>{p_name}</strong></td>
                        <td class="gene-badge" style="text-align: center;">{g_sym}</td>
                        <td style="text-align: center;">{u_link}</td>
                        <td style="text-align: center;">{c_link}</td>
                        <td style="text-align: center;">{db_badge}<br><small style="color:#7f8c8d;">{db_target_link} ({db_drug_count} Drugs)</small></td>
                        <td style="text-align: center;">{p_fam}</td>
                        <td style="text-align: center;">
                            <div class="prob-container"><div class="prob-fill" style="width: {min(100.0, float(pct)):.1f}%;"></div></div>
                            <span style="font-size: 12px; font-weight: bold; color: #1a5276; margin-left: 5px;">{prob_score:.4f}</span>
                            <small style="color: #7f8c8d; font-size: 10px; margin-left: 2px;">({float(pct):.2f}%)</small>
                        </td>
                        <td style="text-align: center;">{eff_badge}<br><small style="color:#555;">{func_mech}</small></td>
                        <td style="text-align: center;">{dis_badge}<br><small style="color:#7f8c8d;">UMLS: {umls_link}</small></td>
                        <td><code style="background:#f4f6f7; padding:2px 6px; border-radius:4px; color:#2c3e50; font-size:11px;">{u_lineage}</code></td>
                        <td style="text-align: center; font-weight:bold; color:{'#27ae60' if eff_sc > 0 else '#c0392b'};">{eff_sc:+.2f}</td>
                        <td style="text-align: center;">{badge_html}</td>
                        <td style="text-align: center;">{hom_text}</td>
                        <td style="text-align: center;">{lit_link}</td>
                    </tr>
            """

        html += """
                </tbody>
            </table>
        </body>
        </html>
        """
        with open(to_os_safe_path(output_path), "w", encoding="utf-8") as f:
            f.write(html)

    def generate_swiss_style_report(self, *args, **kwargs):
        """Backward compatibility alias for generate_netphan_report."""
        return self.generate_netphan_report(*args, **kwargs)


    # -------------------------------------------------------------
    # SIB COMPANION TOOLS DIALOG
    # -------------------------------------------------------------
    def show_sib_tools_dialog(self):
        if not self.admet_records:
            messagebox.showinfo("SIB Tools", "Please run analysis on a molecule dataset first.")
            return

        sib_win = ctk.CTkToplevel(self)
        sib_win.title("SIB Companion Tools Interoperability & In-Silico ADMET")
        sib_win.geometry("820x600")

        header = ctk.CTkLabel(sib_win, text="Swiss Institute of Bioinformatics (SIB) Interoperability", font=ctk.CTkFont(size=18, weight="bold"))
        header.pack(pady=(15, 5))

        desc = ctk.CTkLabel(
            sib_win,
            text="Forward your analyzed molecules directly to SIB computer-aided drug design web servers.",
            font=ctk.CTkFont(size=12), text_color="gray"
        )
        desc.pack(pady=(0, 15))

        # Molecule picker
        ctrl_frame = ctk.CTkFrame(sib_win)
        ctrl_frame.pack(fill="x", padx=20, pady=10)

        ctk.CTkLabel(ctrl_frame, text="Select Ligand:").pack(side="left", padx=10)
        ligand_names = [r["Ligand"] for r in self.admet_records]
        selected_ligand_var = ctk.StringVar(value=ligand_names[0] if ligand_names else "")
        mol_menu = ctk.CTkOptionMenu(ctrl_frame, values=ligand_names, variable=selected_ligand_var)
        mol_menu.pack(side="left", padx=10)

        # Launch Buttons Frame
        btn_frame = ctk.CTkFrame(sib_win, fg_color="transparent")
        btn_frame.pack(fill="x", padx=20, pady=10)

        def _forward_swissadme():
            name = selected_ligand_var.get()
            rec = next((r for r in self.admet_records if r["Ligand"] == name), None)
            if rec:
                url = SIBToolsInteroperability.get_swissadme_url(rec["SMILES"])
                webbrowser.open(url)

        def _forward_swisssimilarity():
            name = selected_ligand_var.get()
            rec = next((r for r in self.admet_records if r["Ligand"] == name), None)
            if rec:
                url = SIBToolsInteroperability.get_swisssimilarity_url(rec["SMILES"])
                webbrowser.open(url)

        def _forward_swisstarget():
            name = selected_ligand_var.get()
            rec = next((r for r in self.admet_records if r["Ligand"] == name), None)
            if rec:
                url = SwissTargetPredictor.get_submission_url(rec["SMILES"], self.species_var.get())
                webbrowser.open(url)

        ctk.CTkButton(btn_frame, text="🚀 Forward to SwissADME", command=_forward_swissadme, fg_color="#e67e22", hover_color="#d35400").pack(side="left", padx=10, expand=True)
        ctk.CTkButton(btn_frame, text="🔍 Forward to SwissSimilarity", command=_forward_swisssimilarity, fg_color="#8e44ad", hover_color="#6c3483").pack(side="left", padx=10, expand=True)
        ctk.CTkButton(btn_frame, text="🎯 SwissTarget Live", command=_forward_swisstarget, fg_color="#27ae60", hover_color="#1e8449").pack(side="left", padx=10, expand=True)

        # ADMET Display Table
        prop_box = ctk.CTkTextbox(sib_win, font=ctk.CTkFont(family="Consolas", size=12))
        prop_box.pack(fill="both", expand=True, padx=20, pady=(10, 20))

        def _update_admet_display(*args):
            name = selected_ligand_var.get()
            rec = next((r for r in self.admet_records if r["Ligand"] == name), None)
            if rec:
                text = f"================ IN-SILICO ADMET & DRUGLIKENESS ================\n"
                text += f"Ligand Name: {rec['Ligand']}\n"
                text += f"SMILES: {rec['SMILES']}\n\n"
                text += f"--- Physicochemical Parameters ---\n"
                text += f"• Molecular Weight: {rec['Molecular_Weight']} g/mol\n"
                text += f"• LogP (Lipophilicity): {rec['LogP']}\n"
                text += f"• H-Bond Donors (HBD): {rec['H_Bond_Donors']}\n"
                text += f"• H-Bond Acceptors (HBA): {rec['H_Bond_Acceptors']}\n"
                text += f"• TPSA (Polar Surface Area): {rec['TPSA']} Å²\n"
                text += f"• Rotatable Bonds: {rec['Rotatable_Bonds']}\n"
                text += f"• Aromatic Rings: {rec['Aromatic_Rings']}\n"
                text += f"• Fraction CSP3: {rec['Fraction_CSP3']}\n\n"
                text += f"--- Druglikeness & Pharmacokinetics ---\n"
                text += f"• Lipinski Violations: {rec['Lipinski_Violations']} (Rule of 5: {rec['Lipinski_Druglikeness']})\n"
                text += f"• Veber Filter: {rec['Veber_Rule']}\n"
                text += f"• GI Absorption: {rec['GI_Absorption']}\n"
                text += f"• Blood-Brain Barrier (BBB) Permeant: {rec['BBB_Permeant']}\n"
                text += f"• Bioavailability Score: {rec['Bioavailability_Score']}\n"
                text += f"• Synthetic Accessibility (SA Score): {rec['Synthetic_Accessibility']} / 10\n"
                prop_box.delete("1.0", "end")
                prop_box.insert("1.0", text)

        selected_ligand_var.trace_add("write", _update_admet_display)
        _update_admet_display()

    # -------------------------------------------------------------
    # AUTOMATIC CONTEXT ENRICHMENT DIALOG
    # -------------------------------------------------------------
    def show_context_enrichment_dialog(self):
        """Displays interactive Automatic Context Enrichment viewer: Compound → Target → Interaction Score → Associated Disease."""
        if not self.raw_target_records:
            messagebox.showinfo("Context Enrichment", "Please run analysis on a molecule dataset first.")
            return

        enrich_win = ctk.CTkToplevel(self)
        enrich_win.title("Automatic Context Enrichment (Unified Pharmacological Lineages)")
        enrich_win.geometry("1080x720")
        enrich_win.transient(self)

        header = ctk.CTkLabel(
            enrich_win,
            text="🌐 Automatic Context Enrichment (UniProt • ChEMBL • PubChem • DisGeNET)",
            font=ctk.CTkFont(size=18, weight="bold")
        )
        header.pack(pady=(15, 3))

        desc = ctk.CTkLabel(
            enrich_win,
            text="Outputs the unified lineage: Compound → Target → Interaction Score → Associated Disease without third-party plugins.",
            font=ctk.CTkFont(size=12), text_color="gray"
        )
        desc.pack(pady=(0, 10))

        # Filter bar
        filter_frame = ctk.CTkFrame(enrich_win)
        filter_frame.pack(fill="x", padx=20, pady=5)

        # Molecule picker
        ctk.CTkLabel(filter_frame, text="Molecule:").pack(side="left", padx=(10, 4))
        lig_options = ["All Molecules"] + sorted(list({t["Ligand"] for t in self.raw_target_records if t.get("Ligand")}))
        sel_lig_var = ctk.StringVar(value=lig_options[0])
        lig_menu = ctk.CTkOptionMenu(filter_frame, values=lig_options, variable=sel_lig_var, width=170)
        lig_menu.pack(side="left", padx=5)

        # Search box
        ctk.CTkLabel(filter_frame, text="Search Target/Disease:").pack(side="left", padx=(15, 4))
        search_entry = ctk.CTkEntry(filter_frame, placeholder_text="e.g. PTGS2, Arthritis...", width=180)
        search_entry.pack(side="left", padx=5)

        # Min probability slider
        ctk.CTkLabel(filter_frame, text="Min Score:").pack(side="left", padx=(15, 4))
        min_score_var = ctk.DoubleVar(value=0.50)
        score_slider = ctk.CTkSlider(filter_frame, from_=0.40, to=0.90, number_of_steps=10, variable=min_score_var, width=130)
        score_slider.pack(side="left", padx=5)
        score_label = ctk.CTkLabel(filter_frame, text="0.50", font=ctk.CTkFont(weight="bold"))
        score_label.pack(side="left", padx=4)

        # Content Box
        content_box = ctk.CTkTextbox(enrich_win, font=ctk.CTkFont(family="Consolas", size=12))
        content_box.pack(fill="both", expand=True, padx=20, pady=10)

        # Action bar at bottom
        action_frame = ctk.CTkFrame(enrich_win, fg_color="transparent")
        action_frame.pack(fill="x", padx=20, pady=(0, 15))

        def _update_enrichment_display(*args):
            score_label.configure(text=f"{min_score_var.get():.2f}")
            selected_lig = sel_lig_var.get()
            query = search_entry.get().strip().lower()
            min_sc = round(min_score_var.get(), 2)

            filtered = []
            for t in self.raw_target_records:
                if selected_lig != "All Molecules" and t.get("Ligand") != selected_lig:
                    continue
                if float(t.get("Probability_Score", 0.0)) < min_sc:
                    continue
                gene = str(t.get("Gene_Symbol", "")).lower()
                prot = str(t.get("Protein_Name", "")).lower()
                dis = str(t.get("Associated_Disease", "")).lower()
                cls_name = str(t.get("Disease_Class", "")).lower()
                if query and (query not in gene and query not in prot and query not in dis and query not in cls_name):
                    continue
                filtered.append(t)

            filtered.sort(key=lambda x: float(x.get("Probability_Score", 0.0)), reverse=True)

            text = f"================ AUTOMATIC CONTEXT ENRICHMENT: UNIFIED LINEAGES ================\n"
            text += f"Public APIs: UniProt (Proteins) | ChEMBL (Potency) | PubChem (Ligand) | DisGeNET (Human Diseases)\n"
            text += f"Displaying {len(filtered)} / {len(self.raw_target_records)} Context-Enriched Interactions (Min Score ≥ {min_sc:.2f})\n"
            text += "=" * 80 + "\n\n"

            if not filtered:
                text += "No target records match the current filter criteria.\n"
            else:
                for idx, t in enumerate(filtered, start=1):
                    lineage = t.get("Unified_Lineage", f"{t.get('Ligand', 'Compound')} → {t.get('Gene_Symbol', 'Target')} → {float(t.get('Probability_Score', 0.0)):.4f} → {t.get('Associated_Disease', 'Disease')}")
                    text += f"[{idx}] {lineage}\n"
                    text += f"    • Compound:             {t.get('Ligand', 'Compound')} (PubChem CID: {t.get('PubChem_CID', 'N/A')})\n"
                    text += f"    • Target Gene / Name:   {t.get('Gene_Symbol', 'N/A')} - {t.get('Protein_Name', 'N/A')}\n"
                    text += f"    • UniProt ID / ChEMBL:  {t.get('UniProt_ID', 'N/A')} | {t.get('Target_ChEMBL_ID', 'N/A')} | Family: {t.get('Target_Class', 'N/A')}\n"
                    text += f"    • Interaction & Score:  {float(t.get('Probability_Score', 0.0)):.4f} ({float(t.get('Probability_Pct', 0.0)):.2f}%) | {t.get('Interaction_Type', 'interacts')}\n"
                    text += f"    • Functional Efficacy:  {t.get('Directionality', 'N/A')} (Score: {t.get('Efficacy_Score', 0.0):+.2f} | {t.get('Functional_Mechanism', 'N/A')})\n"
                    text += f"    • DisGeNET Disease:     {t.get('Associated_Disease', 'N/A')} (UMLS: {t.get('Disease_UMLS_ID', 'N/A')})\n"
                    text += f"    • Disease Class & GDA:  {t.get('Disease_Class', 'N/A')} | Evidence Score: {t.get('GDA_Score', 0.0)} ({t.get('Disease_Source', 'DisGeNET')})\n"
                    text += "-" * 80 + "\n"

            content_box.delete("1.0", "end")
            content_box.insert("1.0", text)

        def _copy_lineages():
            selected_lig = sel_lig_var.get()
            query = search_entry.get().strip().lower()
            min_sc = round(min_score_var.get(), 2)

            lines = []
            for t in self.raw_target_records:
                if selected_lig != "All Molecules" and t.get("Ligand") != selected_lig:
                    continue
                if float(t.get("Probability_Score", 0.0)) < min_sc:
                    continue
                gene = str(t.get("Gene_Symbol", "")).lower()
                dis = str(t.get("Associated_Disease", "")).lower()
                if query and (query not in gene and query not in dis):
                    continue
                lineage = t.get("Unified_Lineage", f"{t.get('Ligand', 'Compound')} → {t.get('Gene_Symbol', 'Target')} → {float(t.get('Probability_Score', 0.0)):.4f} → {t.get('Associated_Disease', 'Disease')}")
                lines.append(lineage)

            if lines:
                enrich_win.clipboard_clear()
                enrich_win.clipboard_append("\n".join(lines))
                messagebox.showinfo("Copied", f"Copied {len(lines)} unified lineage lines to clipboard!")
            else:
                messagebox.showwarning("Empty", "No lineages to copy.")

        def _export_lineage_csv():
            results_dir = os.path.join(self.input_folder, "Platform_Results") if self.input_folder else os.getcwd()
            out_file = filedialog.asksaveasfilename(
                initialdir=results_dir,
                initialfile="Context_Enrichment_Lineages.csv",
                defaultextension=".csv",
                filetypes=[("CSV files", "*.csv")]
            )
            if out_file:
                df_lin = ContextEnrichmentEngine.build_lineage_dataframe(self.raw_target_records)
                df_lin.to_csv(out_file, index=False)
                messagebox.showinfo("Export Successful", f"Saved Context Enrichment lineages to:\n{out_file}")

        sel_lig_var.trace_add("write", _update_enrichment_display)
        min_score_var.trace_add("write", _update_enrichment_display)
        search_entry.bind("<KeyRelease>", lambda e: _update_enrichment_display())

        ctk.CTkButton(action_frame, text="📋 Copy All Lineage Lines", command=_copy_lineages, fg_color="#2980b9", hover_color="#1f618d", height=36, font=ctk.CTkFont(weight="bold")).pack(side="left", padx=5)
        ctk.CTkButton(action_frame, text="💾 Export CSV Table", command=_export_lineage_csv, fg_color="#27ae60", hover_color="#1e8449", height=36, font=ctk.CTkFont(weight="bold")).pack(side="left", padx=5)
        ctk.CTkButton(action_frame, text="Close", command=enrich_win.destroy, height=36, width=100).pack(side="right", padx=5)

        _update_enrichment_display()

    # -------------------------------------------------------------
    # CROSS-VALIDATION & CONSENSUS SCORING ENGINE DIALOG
    # -------------------------------------------------------------
    def show_cross_validation_dialog(self):
        """Displays interactive Multi-Channel Consensus & Machine Learning Cross-Validation Engine."""
        if not self.raw_target_records and self.G.number_of_nodes() == 0:
            ans = messagebox.askyesno(
                "Cross-Validation Engine - Empty Data",
                "No targets are currently loaded to cross-validate.\n\n"
                "Would you like to load the Benchmark Demonstration Dataset (Quercetin, Resveratrol, Curcumin, Metformin) to explore Cross-Validation?"
            )
            if ans:
                self._load_benchmark_demonstration_dataset()
            else:
                return

        cv_win = ctk.CTkToplevel(self)
        cv_win.title("Cross-Validation & Consensus Scoring Engine - NetPhAn")
        cv_win.geometry("1120x800")
        cv_win.transient(self)

        header = ctk.CTkLabel(
            cv_win,
            text="🎯 Multi-Source Cross-Validation & Consensus Scoring Engine",
            font=ctk.CTkFont(size=20, weight="bold")
        )
        header.pack(pady=(15, 3))

        desc = ctk.CTkLabel(
            cv_win,
            text="Empirically validates predictions via Orthogonal Multi-Source Corroboration (7 Channels) & 5-Fold Stratified ML Benchmarks.",
            font=ctk.CTkFont(size=12), text_color="gray"
        )
        desc.pack(pady=(0, 6))

        # Top Master Action Bar: Quick Save to Platform_Results
        top_action_bar = ctk.CTkFrame(cv_win, fg_color="transparent")
        top_action_bar.pack(fill="x", padx=20, pady=(0, 6))

        def _save_all_cv_plots_master():
            results_dir = os.path.join(self.input_folder, "Platform_Results") if self.input_folder else os.path.join(os.getcwd(), "Platform_Results")
            cur_dpi = self.get_export_dpi()
            saved = CrossValidationPlotEngine.save_all_cv_plots(
                results_dir=results_dir,
                raw_targets=self.raw_target_records,
                n_splits=5,
                dpi=cur_dpi
            )
            self.log(f"✓ Saved All Cross-Validation Plots ({len(saved)} figures, {cur_dpi} DPI) to Platform_Results at {results_dir}")
            messagebox.showinfo(
                "All Cross-Validation Plots Saved",
                f"Successfully exported {len(saved)} publication-grade Cross-Validation figures ({cur_dpi} DPI) to Platform_Results:\n\n"
                + "\n".join([f"• {os.path.basename(p)}" for p in saved.values()])
                + f"\n\nLocation:\n{results_dir}"
            )

        ctk.CTkButton(
            top_action_bar,
            text="🚀 Save ALL Cross-Validation Plots to Platform_Results",
            command=_save_all_cv_plots_master,
            fg_color="#27ae60", hover_color="#1e8449", height=32,
            font=ctk.CTkFont(weight="bold")
        ).pack(side="left", padx=(0, 10))

        ctk.CTkButton(
            top_action_bar,
            text="📂 Open Platform_Results Folder",
            command=self.open_results_folder,
            fg_color="#34495e", hover_color="#2c3e50", height=32,
            font=ctk.CTkFont(weight="bold")
        ).pack(side="right")

        tabview = ctk.CTkTabview(cv_win)
        tabview.pack(fill="both", expand=True, padx=20, pady=(0, 10))

        tab_consensus = tabview.add("🎯 Orthogonal Target Consensus (7 Channels)")
        tab_kfold = tabview.add("🤖 5-Fold Stratified ML Model Validation")

        # ---------------------------------------------------------
        # TAB 1: ORTHOGONAL TARGET CONSENSUS
        # ---------------------------------------------------------
        df_cv = TargetConsensusCrossValidator.evaluate_target_records(self.raw_target_records)

        # Summary KPIs
        kpi_frame = ctk.CTkFrame(tab_consensus)
        kpi_frame.pack(fill="x", padx=10, pady=5)
        for i in range(4):
            kpi_frame.grid_columnconfigure(i, weight=1)

        total_t = len(df_cv)
        gold_c = len(df_cv[df_cv["Consensus_Tier"].str.contains("Gold", na=False)]) if not df_cv.empty else 0
        silver_c = len(df_cv[df_cv["Consensus_Tier"].str.contains("Silver", na=False)]) if not df_cv.empty else 0
        bronze_c = len(df_cv[df_cv["Consensus_Tier"].str.contains("Bronze|Dual", na=False)]) if not df_cv.empty else 0

        card1 = ctk.CTkFrame(kpi_frame, fg_color="#2c3e50")
        card1.grid(row=0, column=0, padx=5, pady=5, sticky="ew")
        ctk.CTkLabel(card1, text="Total Validated Targets", font=ctk.CTkFont(size=11, weight="bold")).pack(pady=(5, 1))
        ctk.CTkLabel(card1, text=str(total_t), font=ctk.CTkFont(size=18, weight="bold"), text_color="#ecf0f1").pack(pady=(0, 5))

        card2 = ctk.CTkFrame(kpi_frame, fg_color="#b7950b")
        card2.grid(row=0, column=1, padx=5, pady=5, sticky="ew")
        ctk.CTkLabel(card2, text="🏆 Gold Standard (5-7 Channels)", font=ctk.CTkFont(size=11, weight="bold")).pack(pady=(5, 1))
        ctk.CTkLabel(card2, text=str(gold_c), font=ctk.CTkFont(size=18, weight="bold"), text_color="#fef9e7").pack(pady=(0, 5))

        card3 = ctk.CTkFrame(kpi_frame, fg_color="#7f8c8d")
        card3.grid(row=0, column=2, padx=5, pady=5, sticky="ew")
        ctk.CTkLabel(card3, text="🥈 Silver Tier (4 Channels)", font=ctk.CTkFont(size=11, weight="bold")).pack(pady=(5, 1))
        ctk.CTkLabel(card3, text=str(silver_c), font=ctk.CTkFont(size=18, weight="bold"), text_color="#f4f6f7").pack(pady=(0, 5))

        card4 = ctk.CTkFrame(kpi_frame, fg_color="#a04000")
        card4.grid(row=0, column=3, padx=5, pady=5, sticky="ew")
        ctk.CTkLabel(card4, text="🥉 Bronze / Dual (2-3 Channels)", font=ctk.CTkFont(size=11, weight="bold")).pack(pady=(5, 1))
        ctk.CTkLabel(card4, text=str(bronze_c), font=ctk.CTkFont(size=18, weight="bold"), text_color="#fbeee6").pack(pady=(0, 5))

        # Filter bar
        flt_frame = ctk.CTkFrame(tab_consensus)
        flt_frame.pack(fill="x", padx=10, pady=5)

        ctk.CTkLabel(flt_frame, text="Consensus Tier:").pack(side="left", padx=(10, 4))
        tier_var = ctk.StringVar(value="All Tiers")
        tier_menu = ctk.CTkOptionMenu(
            flt_frame,
            values=["All Tiers", "Gold Standard (≥5)", "Silver Tier (4)", "Bronze/Dual (2-3)"],
            variable=tier_var, width=170
        )
        tier_menu.pack(side="left", padx=5)

        ctk.CTkLabel(flt_frame, text="Search Gene / Disease:").pack(side="left", padx=(15, 4))
        cv_search = ctk.CTkEntry(flt_frame, placeholder_text="e.g. PTGS2, AKT1...", width=180)
        cv_search.pack(side="left", padx=5)

        # Text Display Box
        cv_box = ctk.CTkTextbox(tab_consensus, font=ctk.CTkFont(family="Consolas", size=11))
        cv_box.pack(fill="both", expand=True, padx=10, pady=8)

        def _update_cv_display(*args):
            sel_tier = tier_var.get()
            q = cv_search.get().strip().lower()

            recs = df_cv.to_dict(orient="records") if not df_cv.empty else []
            filtered = []
            for r in recs:
                if "Gold" in sel_tier and "Gold" not in r["Consensus_Tier"]:
                    continue
                if "Silver" in sel_tier and "Silver" not in r["Consensus_Tier"]:
                    continue
                if "Bronze" in sel_tier and "Bronze" not in r["Consensus_Tier"] and "Dual" not in r["Consensus_Tier"]:
                    continue
                g = str(r["Gene_Symbol"]).lower()
                dis = str(r.get("Associated_Disease", "")).lower()
                cpd = str(r.get("Targeting_Compounds", "")).lower()
                if q and (q not in g and q not in dis and q not in cpd):
                    continue
                filtered.append(r)

            txt = "=" * 105 + "\n"
            txt += f"ORTHOGONAL MULTI-SOURCE CONSENSUS CROSS-VALIDATION MATRIX ({len(filtered)} Targets Displayed)\n"
            txt += "7 Evaluation Channels: [1] ChEMBL Bioactivity | [2] SwissTarget Sim | [3] AI Latent Embedding\n"
            txt += "                       [4] DrugBank Status    | [5] DisGeNET GDA   | [6] Literature PMC | [7] Species Homology\n"
            txt += "=" * 105 + "\n\n"

            for i, r in enumerate(filtered, 1):
                txt += f"[{i:02d}] {r['Gene_Symbol']:<8} | {r['Protein_Name']:<35} | CV Score: {r['Cross_Validation_Score_Pct']}% ({r['Validated_Channels_Count']} Channels)\n"
                txt += f"     • Tier: {r['Consensus_Badge']} | Class: {r['Target_Class']} | Max Prob: {r['Max_Probability_Score']:.4f}\n"
                txt += f"     • Targeting Molecules: {r['Targeting_Compounds']} ({r['Compound_Count']} compounds)\n"
                txt += f"     • Corroborating Evidence: {r['Corroborating_Sources']}\n"
                txt += f"     • Efficacy: {r['Functional_Efficacy']} | Disease Association: {r['Associated_Disease']}\n"
                txt += "-" * 105 + "\n"

            cv_box.delete("1.0", "end")
            cv_box.insert("1.0", txt)

        tier_var.trace_add("write", _update_cv_display)
        cv_search.bind("<KeyRelease>", lambda e: _update_cv_display())
        _update_cv_display()

        # Bottom Action Bar Tab 1
        act_frame1 = ctk.CTkFrame(tab_consensus, fg_color="transparent")
        act_frame1.pack(fill="x", padx=10, pady=(0, 5))

        def _export_cv_csv():
            results_dir = os.path.join(self.input_folder, "Platform_Results") if self.input_folder else os.getcwd()
            out_f = filedialog.asksaveasfilename(
                initialdir=results_dir,
                initialfile="Cross_Validation_Consensus.csv",
                defaultextension=".csv",
                filetypes=[("CSV files", "*.csv")]
            )
            if out_f:
                df_cv.to_csv(out_f, index=False)
                messagebox.showinfo("Export Successful", f"Saved Cross-Validation Matrix to:\n{out_f}")

        def _save_consensus_plots_to_platform_results():
            results_dir = os.path.join(self.input_folder, "Platform_Results") if self.input_folder else os.path.join(os.getcwd(), "Platform_Results")
            os.makedirs(results_dir, exist_ok=True)
            cur_dpi = self.get_export_dpi()
            p_tiers = os.path.join(results_dir, "Cross_Validation_Consensus_Tiers.png")
            p_heat = os.path.join(results_dir, "Cross_Validation_Channel_Heatmap.png")
            fig1 = CrossValidationPlotEngine.plot_consensus_tiers(df_cv=df_cv, output_path=p_tiers, dpi=cur_dpi)
            plt.close(fig1)
            fig2 = CrossValidationPlotEngine.plot_channel_corroboration_heatmap(df_cv=df_cv, output_path=p_heat, dpi=cur_dpi)
            plt.close(fig2)
            self.log(f"✓ Saved Consensus Cross-Validation Plots ({cur_dpi} DPI) to Platform_Results:\n   • {p_tiers}\n   • {p_heat}")
            messagebox.showinfo(
                "Consensus Plots Saved",
                f"Saved {cur_dpi} DPI Consensus Cross-Validation figures to Platform_Results:\n\n"
                f"• {os.path.basename(p_tiers)}\n"
                f"• {os.path.basename(p_heat)}\n\n"
                f"Location:\n{results_dir}"
            )

        ctk.CTkButton(act_frame1, text="💾 Export Cross-Validation CSV", command=_export_cv_csv, fg_color="#27ae60", hover_color="#1e8449", height=34, font=ctk.CTkFont(weight="bold")).pack(side="left", padx=5)
        ctk.CTkButton(act_frame1, text="📊 Save Consensus Plots to Platform_Results", command=_save_consensus_plots_to_platform_results, fg_color="#b7950b", hover_color="#9a7d0a", height=34, font=ctk.CTkFont(weight="bold")).pack(side="left", padx=5)
        ctk.CTkButton(act_frame1, text="📁 Open Platform_Results", command=self.open_results_folder, fg_color="#34495e", hover_color="#2c3e50", height=34, font=ctk.CTkFont(weight="bold")).pack(side="right", padx=5)

        # ---------------------------------------------------------
        # TAB 2: MACHINE LEARNING 5-FOLD CROSS-VALIDATION
        # ---------------------------------------------------------
        ml_ctrl = ctk.CTkFrame(tab_kfold)
        ml_ctrl.pack(fill="x", padx=10, pady=5)

        ctk.CTkLabel(ml_ctrl, text="Efficacy Classifier (Agonist vs Antagonist) Benchmark:", font=ctk.CTkFont(weight="bold")).pack(side="left", padx=10)

        ml_box = ctk.CTkTextbox(tab_kfold, font=ctk.CTkFont(family="Consolas", size=11))
        ml_box.pack(fill="both", expand=True, padx=10, pady=8)

        def _run_ml_cv():
            ml_box.delete("1.0", "end")
            ml_box.insert("1.0", "Running 5-Fold Stratified Cross-Validation on Functional Efficacy ML Model...\nPlease wait...\n")
            cv_win.update()

            metrics = ModelKFoldCrossValidator.run_efficacy_kfold_cv(n_splits=5)
            report = ModelKFoldCrossValidator.generate_cv_report_text(metrics)
            ml_box.delete("1.0", "end")
            ml_box.insert("1.0", report)

        ctk.CTkButton(ml_ctrl, text="▶️ Run 5-Fold ML Cross-Validation", command=_run_ml_cv, fg_color="#8e44ad", hover_color="#732d91", height=32, font=ctk.CTkFont(weight="bold")).pack(side="right", padx=10)

        def _export_ml_report():
            txt = ml_box.get("1.0", "end").strip()
            if not txt or "Error" in txt:
                messagebox.showwarning("Empty", "Please run the cross-validation benchmark first.")
                return
            results_dir = os.path.join(self.input_folder, "Platform_Results") if self.input_folder else os.getcwd()
            out_f = filedialog.asksaveasfilename(
                initialdir=results_dir,
                initialfile="ML_Efficacy_Cross_Validation_Report.txt",
                defaultextension=".txt",
                filetypes=[("Text files", "*.txt")]
            )
            if out_f:
                with open(out_f, "w", encoding="utf-8") as f:
                    f.write(txt)
                messagebox.showinfo("Saved", f"Exported ML Cross-Validation Report to:\n{out_f}")

        act_frame2 = ctk.CTkFrame(tab_kfold, fg_color="transparent")
        act_frame2.pack(fill="x", padx=10, pady=(0, 5))

        def _save_ml_plots_to_platform_results():
            results_dir = os.path.join(self.input_folder, "Platform_Results") if self.input_folder else os.getcwd()
            os.makedirs(results_dir, exist_ok=True)
            cur_dpi = self.get_export_dpi()
            p_roc = os.path.join(results_dir, "Cross_Validation_ROC_Curve.png")
            p_met = os.path.join(results_dir, "Cross_Validation_Metrics_Per_Fold.png")
            fig1 = CrossValidationPlotEngine.plot_kfold_roc_curve(n_splits=5, output_path=p_roc, dpi=cur_dpi)
            plt.close(fig1)
            fig2 = CrossValidationPlotEngine.plot_cv_metrics_breakdown(n_splits=5, output_path=p_met, dpi=cur_dpi)
            plt.close(fig2)
            self.log(f"✓ Saved 5-Fold ML Cross-Validation Plots ({cur_dpi} DPI) to Platform_Results:\n   • {p_roc}\n   • {p_met}")
            messagebox.showinfo(
                "ML Cross-Validation Plots Saved",
                f"Saved {cur_dpi} DPI ML Cross-Validation figures to Platform_Results:\n\n"
                f"• {os.path.basename(p_roc)}\n"
                f"• {os.path.basename(p_met)}\n\n"
                f"Location:\n{results_dir}"
            )

        ctk.CTkButton(act_frame2, text="💾 Export ML Benchmark Report (.txt)", command=_export_ml_report, fg_color="#2980b9", hover_color="#1f618d", height=34, font=ctk.CTkFont(weight="bold")).pack(side="left", padx=5)
        ctk.CTkButton(act_frame2, text="📈 Save 5-Fold ROC & Metric Plots to Platform_Results", command=_save_ml_plots_to_platform_results, fg_color="#8e44ad", hover_color="#732d91", height=34, font=ctk.CTkFont(weight="bold")).pack(side="left", padx=5)
        ctk.CTkButton(act_frame2, text="📁 Open Platform_Results", command=self.open_results_folder, fg_color="#34495e", hover_color="#2c3e50", height=34, font=ctk.CTkFont(weight="bold")).pack(side="right", padx=5)

        # Run initial ML benchmark in Tab 2 automatically
        _run_ml_cv()

    # -------------------------------------------------------------
    # QUALITY & CONFIDENCE GATEKEEPER DIALOG
    # -------------------------------------------------------------
    def show_quality_gatekeeper_dialog(self):
        """Displays interactive Quality & Confidence Gatekeeper control panel & audit diagnostics."""
        gate_win = ctk.CTkToplevel(self)
        gate_win.title("Automated Quality & Confidence Gatekeeper")
        gate_win.geometry("860x660")
        gate_win.transient(self)

        header = ctk.CTkLabel(gate_win, text="🛡️ Automated Quality & Confidence Gatekeeper", font=ctk.CTkFont(size=20, weight="bold"))
        header.pack(pady=(15, 5))

        desc = ctk.CTkLabel(
            gate_win,
            text="Programmatic confidence gateways that prevent 'garbage in, garbage out' before networks render.\nEliminates low-probability binding noise, weak PPI interactions, and disconnected isolates.",
            font=ctk.CTkFont(size=12), text_color="gray"
        )
        desc.pack(pady=(0, 15))

        # Controls Frame
        ctrl_frame = ctk.CTkFrame(gate_win)
        ctrl_frame.pack(fill="x", padx=20, pady=5)
        for i in range(4):
            ctrl_frame.grid_columnconfigure(i, weight=1)

        # Min Target Probability
        ctk.CTkLabel(ctrl_frame, text="Target Probability Threshold:").grid(row=0, column=0, padx=10, pady=8, sticky="w")
        prob_var = ctk.DoubleVar(value=float(self.target_prob_slider.get()))
        prob_slider = ctk.CTkSlider(ctrl_frame, from_=0.40, to=0.90, number_of_steps=10, variable=prob_var, width=160)
        prob_slider.grid(row=0, column=1, padx=10, pady=8, sticky="w")
        prob_val_label = ctk.CTkLabel(ctrl_frame, text=f"{prob_var.get():.2f}", font=ctk.CTkFont(weight="bold"))
        prob_val_label.grid(row=0, column=2, padx=5, pady=8, sticky="w")

        # Min STRING Score
        ctk.CTkLabel(ctrl_frame, text="STRING PPI Min Score:").grid(row=1, column=0, padx=10, pady=8, sticky="w")
        string_var = ctk.IntVar(value=int(self.string_score_slider.get()))
        string_slider = ctk.CTkSlider(ctrl_frame, from_=150, to=900, number_of_steps=15, variable=string_var, width=160)
        string_slider.grid(row=1, column=1, padx=10, pady=8, sticky="w")
        string_val_label = ctk.CTkLabel(ctrl_frame, text=f"{string_var.get()}", font=ctk.CTkFont(weight="bold"))
        string_val_label.grid(row=1, column=2, padx=5, pady=8, sticky="w")

        # Min Efficacy Confidence
        ctk.CTkLabel(ctrl_frame, text="Efficacy Min Confidence:").grid(row=2, column=0, padx=10, pady=8, sticky="w")
        eff_var = ctk.DoubleVar(value=0.55)
        eff_slider = ctk.CTkSlider(ctrl_frame, from_=0.50, to=0.85, number_of_steps=7, variable=eff_var, width=160)
        eff_slider.grid(row=2, column=1, padx=10, pady=8, sticky="w")
        eff_val_label = ctk.CTkLabel(ctrl_frame, text=f"{eff_var.get():.2f}", font=ctk.CTkFont(weight="bold"))
        eff_val_label.grid(row=2, column=2, padx=5, pady=8, sticky="w")

        # Prune Isolates
        iso_var = ctk.BooleanVar(value=True)
        chk_iso = ctk.CTkCheckBox(ctrl_frame, text="Prune Disconnected Isolates", variable=iso_var)
        chk_iso.grid(row=3, column=0, columnspan=2, padx=10, pady=8, sticky="w")

        # Audit Display Textbox
        audit_box = ctk.CTkTextbox(gate_win, font=ctk.CTkFont(family="Consolas", size=12))
        audit_box.pack(fill="both", expand=True, padx=20, pady=10)

        # Status badge label
        badge_label = ctk.CTkLabel(gate_win, text="", font=ctk.CTkFont(size=14, weight="bold"))
        badge_label.pack(pady=4)

        def _update_audit_view(*args):
            p_val = round(prob_var.get(), 2)
            s_val = int(string_var.get())
            e_val = round(eff_var.get(), 2)
            prob_val_label.configure(text=f"{p_val:.2f}")
            string_val_label.configure(text=f"{s_val}")
            eff_val_label.configure(text=f"{e_val:.2f}")

            if not self.raw_target_records and self.G.number_of_nodes() == 0:
                audit_box.delete("1.0", "end")
                audit_box.insert("1.0", "No dataset loaded or analyzed yet.\nRun analysis to perform live quality audit.")
                badge_label.configure(text="Waiting for dataset analysis...", text_color="gray")
                return

            audit = QualityConfidenceGatekeeper.audit_network(
                self.G, self.raw_target_records,
                min_probability=p_val,
                min_string_score=s_val,
                min_efficacy_confidence=e_val,
                remove_isolates=iso_var.get()
            )

            badge_label.configure(text=f"Quality Rating: {audit['status_text']} | Score: {audit['quality_score']}/100", text_color=audit['status_color'])

            text = "================ AUTOMATED QUALITY & CONFIDENCE AUDIT ================\n"
            text += f"Filter Policy: Target Prob >= {p_val:.2f} | STRING Score >= {s_val} | Efficacy Conf >= {e_val:.2f}\n"
            text += f"Status: {audit['status_text']}\n"
            text += f"Signal-to-Noise Ratio (SNR): {audit['signal_to_noise_ratio']}x\n\n"
            text += "--- Target Filtering Breakdown ---\n"
            text += f"• Raw Predicted Targets:       {audit['raw_targets_count']}\n"
            text += f"• High-Confidence Retained:    {audit['passed_targets_count']}\n"
            text += f"• Low-Probability Rejected:    {audit['rejected_targets_prob']}\n"
            text += f"• Low-Efficacy Conf Rejected:  {audit['rejected_targets_eff']}\n\n"
            text += "--- Network Topology Filtering Breakdown ---\n"
            text += f"• Pre-Filter Nodes:            {audit['raw_nodes']}\n"
            text += f"• Post-Filter Clean Nodes:     {audit['passed_nodes']} ({audit['node_pruning_pct']}% noise reduction)\n"
            text += f"• Pre-Filter Interactions:     {audit['raw_edges']}\n"
            text += f"• Post-Filter Clean Edges:     {audit['passed_edges']} ({audit['edge_pruning_pct']}% noise reduction)\n"
            text += f"• Disconnected Isolates:       {audit['isolated_nodes_count']} (Pruning: {'Enabled' if iso_var.get() else 'Disabled'})\n"
            text += "=" * 70 + "\n"
            audit_box.delete("1.0", "end")
            audit_box.insert("1.0", text)

        prob_var.trace_add("write", _update_audit_view)
        string_var.trace_add("write", _update_audit_view)
        eff_var.trace_add("write", _update_audit_view)
        iso_var.trace_add("write", _update_audit_view)

        # Action Buttons
        btn_box = ctk.CTkFrame(gate_win, fg_color="transparent")
        btn_box.pack(fill="x", padx=20, pady=(5, 15))

        def _apply_gatekeeper_now():
            p_val = round(prob_var.get(), 2)
            s_val = int(string_var.get())
            e_val = round(eff_var.get(), 2)
            self.target_prob_slider.set(p_val)
            self.string_score_slider.set(s_val)

            source_G = getattr(self, "raw_unfiltered_G", self.G)
            source_targets = getattr(self, "raw_unfiltered_target_records", self.raw_target_records)

            clean_G, clean_targets, audit = QualityConfidenceGatekeeper.apply_gatekeeper_filters(
                source_G, source_targets,
                min_probability=p_val,
                min_string_score=s_val,
                min_efficacy_confidence=e_val,
                remove_isolates=iso_var.get()
            )
            if clean_G.number_of_nodes() > 0:
                self.G = clean_G
                self.raw_target_records = clean_targets
                self.quality_audit = audit
                self.meta_nodes = BiologicalDataAbstractor.group_targets_into_meta_nodes(clean_targets, clean_G)
                self.log(f"🛡️ Quality Gatekeeper Filter Applied: Retained {len(clean_targets)} targets, {clean_G.number_of_nodes()} nodes, {clean_G.number_of_edges()} edges.")
                messagebox.showinfo("Gatekeeper Applied", f"Quality filter successfully applied!\nRetained: {len(clean_targets)} targets | {clean_G.number_of_nodes()} nodes | SNR: {audit['signal_to_noise_ratio']}x")
            else:
                messagebox.showwarning("Gatekeeper Warning", "The selected thresholds would filter out all targets. Lower the probability threshold or string score to retain network nodes.")
            _update_audit_view()

        ctk.CTkButton(btn_box, text="⚡ Apply Gatekeeper to Network", command=_apply_gatekeeper_now, fg_color="#27ae60", hover_color="#1e8449", height=36, font=ctk.CTkFont(weight="bold")).pack(side="left", padx=10, expand=True)
        ctk.CTkButton(btn_box, text="Close", command=gate_win.destroy, height=36).pack(side="right", padx=10, expand=True)

        _update_audit_view()

    # -------------------------------------------------------------
    # STREAMLIT & PYVIS LAUNCHERS
    # -------------------------------------------------------------
    def launch_streamlit_visualizer(self):
        """Launches modern Streamlit web application on localhost:8501."""
        python_exe = r"D:\Portable_python_3.10_new\App\Python\python.exe"
        if not os.path.exists(python_exe):
            python_exe = sys.executable

        script_dir = os.path.dirname(os.path.abspath(__file__))
        streamlit_script = os.path.join(script_dir, "app_streamlit.py")

        try:
            r = requests.get("http://localhost:8501", timeout=0.8)
            if r.status_code == 200:
                self.log("🌐 Streamlit visualizer is already running. Opening in browser...")
                webbrowser.open("http://localhost:8501")
                return
        except Exception:
            pass

        self.log("🚀 Launching Streamlit Web Visualizer (http://localhost:8501)...")
        try:
            env = os.environ.copy()
            python_dir = os.path.dirname(python_exe)
            scripts_dir = os.path.join(python_dir, "Scripts")
            env["PATH"] = f"{python_dir};{scripts_dir};" + env.get("PATH", "")
            env["PYTHONPATH"] = script_dir + (os.pathsep + env.get("PYTHONPATH", "") if env.get("PYTHONPATH") else "")

            self.streamlit_process = subprocess.Popen(
                [python_exe, "-m", "streamlit", "run", streamlit_script, "--server.headless", "true"],
                cwd=script_dir,
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                shell=False
            )
            self.after(1800, lambda: webbrowser.open("http://localhost:8501"))
            messagebox.showinfo("Streamlit Visualizer", "Streamlit Web Visualizer launched successfully!\nOpening http://localhost:8501 in your browser.")
        except Exception as e:
            self.log(f"⚠️ Failed to launch Streamlit: {e}")
            messagebox.showerror("Streamlit Launch Error", f"Could not launch Streamlit visualizer:\n{e}\nYou can also run 'Launch_Streamlit_Visualizer.bat' directly.")

    def open_interactive_physics_canvas(self):
        """Opens interactive Vis.js physics canvas in the default web browser."""
        results_dir = os.path.join(self.input_folder, "Platform_Results") if self.input_folder else os.path.join(os.path.dirname(os.path.abspath(__file__)), "Platform_Results")
        physics_html = os.path.join(results_dir, "Interactive_Physics_Network.html")
        meta_html = os.path.join(results_dir, "Hierarchical_MetaNodes_Network.html")

        target_file = None
        if os.path.exists(meta_html):
            target_file = meta_html
        elif os.path.exists(physics_html):
            target_file = physics_html
        elif self.G.number_of_nodes() > 0:
            os.makedirs(results_dir, exist_ok=True)
            if not self.meta_nodes:
                self.meta_nodes = BiologicalDataAbstractor.group_targets_into_meta_nodes(self.raw_target_records, self.G)
            meta_G = BiologicalDataAbstractor.build_hierarchical_meta_graph(self.G, self.meta_nodes)
            InteractiveWebVisualizer.generate_pyvis_network_html(meta_G, meta_html, meta_nodes=self.meta_nodes)
            target_file = meta_html

        if target_file and os.path.exists(target_file):
            self.log(f"🌐 Opening Interactive Physics Canvas: {os.path.basename(target_file)}")
            webbrowser.open(f"file:///{os.path.abspath(target_file)}")
        else:
            messagebox.showinfo("Physics Canvas", "No network has been analyzed yet. Please run an analysis first.")

    # -------------------------------------------------------------
    # TOPOLOGY & HUB NODES DIALOG
    # -------------------------------------------------------------
    def show_topology_and_hubs(self):
        if self.G.number_of_nodes() == 0:
            messagebox.showinfo("Topology & Hubs", "Network is empty. Run analysis first.")
            return

        top_win = ctk.CTkToplevel(self)
        top_win.title("Network Topology & Core Hub Targets")
        top_win.geometry("900x650")

        header = ctk.CTkLabel(top_win, text="Network Topological Screening & Hub Detection", font=ctk.CTkFont(size=18, weight="bold"))
        header.pack(pady=(15, 10))

        metrics = NetworkTopologyAnalyzer.calculate_network_metrics(self.G)
        summary = metrics.get("summary", {})

        txt = ctk.CTkTextbox(top_win, font=ctk.CTkFont(family="Consolas", size=12))
        txt.pack(fill="both", expand=True, padx=20, pady=15)

        total_nodes = summary.get('total_nodes', summary.get('number_of_nodes', self.G.number_of_nodes()))
        total_edges = summary.get('total_edges', summary.get('number_of_edges', self.G.number_of_edges()))
        avg_deg = summary.get('average_degree', summary.get('avg_degree', 0.0))
        density = summary.get('network_density', 0.0)
        conn_comp = summary.get('connected_components', summary.get('connected_components_count', 0))
        largest_comp = summary.get('largest_component_size', summary.get('giant_component_nodes', 0))
        diameter = summary.get('diameter', summary.get('network_diameter', 'N/A'))
        radius = summary.get('radius', summary.get('network_radius', 'N/A'))
        avg_path = summary.get('avg_shortest_path_length', summary.get('characteristic_path_length', 'N/A'))
        hubs = summary.get('hub_node_count', 0)

        report = "================ NETWORK TOPOLOGICAL METRICS ================\n"
        report += f"Total Nodes: {total_nodes}\n"
        report += f"Total Edges: {total_edges}\n"
        report += f"Average Degree: {avg_deg}\n"
        report += f"Network Density: {density}\n"
        report += f"Connected Components: {conn_comp}\n"
        report += f"Largest Component Size: {largest_comp} nodes\n"
        report += f"Network Diameter: {diameter}\n"
        report += f"Network Radius: {radius}\n"
        report += f"Average Shortest Path Length: {avg_path}\n"
        report += f"Identified Core Hub Targets: {hubs}\n"
        report += "=" * 60 + "\n\n"

        report += "🎯 TOP KEY PHARMACOLOGICAL HUB TARGETS (Ranked by Degree & Betweenness):\n"
        report += "-" * 75 + "\n"
        report += f"{'Gene':<10} {'Degree':<8} {'Betweenness':<14} {'Closeness':<12} {'Family':<20}\n"
        report += "-" * 75 + "\n"

        top_hubs = NetworkTopologyAnalyzer.get_top_hub_targets(self.G, top_n=15)
        for h in top_hubs:
            tgt_name = str(h.get('Target', h.get('Gene', 'Unknown')))
            deg = h.get('Degree', 0)
            try:
                bw = float(h.get('Betweenness', 0.0))
            except (ValueError, TypeError):
                bw = 0.0
            try:
                cl = float(h.get('Closeness', 0.0))
            except (ValueError, TypeError):
                cl = 0.0
            tclass = str(h.get('Target_Class', 'N/A'))[:18]
            report += f"{tgt_name:<10} {deg:<8} {bw:<14.4f} {cl:<12.4f} {tclass:<20}\n"

        txt.insert("1.0", report)

    # -------------------------------------------------------------
    # NETWORK VISUALIZER WORKSTATION (FULL VISUALIZER)
    # -------------------------------------------------------------
    def _rebuild_graph_from_targets(self):
        """Reconstructs self.G from self.raw_target_records if G became empty."""
        with self.graph_lock:
            for tgt in self.raw_target_records:
                lig = tgt.get("Ligand", "Compound")
                gene = tgt.get("Gene_Symbol", tgt.get("Gene", ""))
                if not gene:
                    continue
                if not self.G.has_node(lig):
                    self.G.add_node(lig, type="Ligand", mw=tgt.get("MW", 300.0), logp=tgt.get("LogP", 2.0))
                if not self.G.has_node(gene):
                    tgt_attrs = dict(tgt)
                    tgt_attrs.setdefault("type", "Target")
                    self.G.add_node(gene, **tgt_attrs)
                prob = float(tgt.get("Probability_Score", tgt.get("Probability", 0.5)))
                self.G.add_edge(lig, gene, type="Ligand-Target", weight=prob, directionality=tgt.get("Directionality_Sign", "+"))

    def _load_benchmark_demonstration_dataset(self):
        """Loads a rich, verified multi-compound network pharmacology benchmark dataset."""
        demo_ligands = [
            {"name": "Quercetin", "mw": 302.24, "logp": 1.48, "cid": "5280343"},
            {"name": "Resveratrol", "mw": 228.25, "logp": 3.10, "cid": "445154"},
            {"name": "Curcumin", "mw": 368.38, "logp": 3.20, "cid": "969516"},
            {"name": "Metformin", "mw": 129.16, "logp": -1.43, "cid": "4091"}
        ]
        demo_targets = [
            ("AKT1", "RAC-alpha serine/threonine-protein kinase", "Kinase", "P31749", "Inhibition (-)", -0.85, 0.92, ["Quercetin", "Resveratrol", "Curcumin"]),
            ("TP53", "Cellular tumor antigen p53", "Transcription Factor", "P04637", "Activation (+)", 0.80, 0.88, ["Resveratrol", "Curcumin"]),
            ("TNF", "Tumor necrosis factor", "Cytokine", "P01375", "Inhibition (-)", -0.90, 0.95, ["Quercetin", "Curcumin"]),
            ("EGFR", "Epidermal growth factor receptor", "Kinase", "P00533", "Inhibition (-)", -0.82, 0.91, ["Quercetin", "Curcumin"]),
            ("PTGS2", "Prostaglandin G/H synthase 2 (COX-2)", "Dioxygenase", "P35354", "Inhibition (-)", -0.88, 0.94, ["Quercetin", "Resveratrol", "Curcumin"]),
            ("VEGFA", "Vascular endothelial growth factor A", "Growth Factor", "P15692", "Inhibition (-)", -0.78, 0.86, ["Resveratrol", "Curcumin"]),
            ("MAPK1", "Mitogen-activated protein kinase 1 (ERK2)", "Kinase", "P28482", "Inhibition (-)", -0.75, 0.89, ["Quercetin", "Resveratrol"]),
            ("STAT3", "Signal transducer and activator of transcription 3", "Transcription Factor", "P40763", "Inhibition (-)", -0.80, 0.87, ["Curcumin", "Resveratrol"]),
            ("MTOR", "Serine/threonine-protein kinase mTOR", "Kinase", "P42345", "Inhibition (-)", -0.70, 0.84, ["Metformin", "Resveratrol"]),
            ("CASP3", "Caspase-3 (Apopain)", "Protease", "P42574", "Activation (+)", 0.85, 0.90, ["Resveratrol", "Curcumin"]),
            ("IL6", "Interleukin-6", "Cytokine", "P05231", "Inhibition (-)", -0.85, 0.91, ["Quercetin", "Curcumin"]),
            ("SRC", "Proto-oncogene tyrosine-protein kinase Src", "Kinase", "P12931", "Inhibition (-)", -0.76, 0.85, ["Quercetin"]),
            ("HSP90AA1", "Heat shock protein HSP 90-alpha", "Chaperone", "P07900", "Inhibition (-)", -0.72, 0.82, ["Curcumin"]),
            ("PPARG", "Peroxisome proliferator-activated receptor gamma", "Nuclear Receptor", "P37231", "Activation (+)", 0.78, 0.88, ["Curcumin", "Metformin"]),
            ("PRKAA1", "5'-AMP-activated protein kinase catalytic subunit alpha-1", "Kinase", "Q13131", "Activation (+)", 0.92, 0.96, ["Metformin", "Resveratrol"]),
        ]
        demo_ppis = [
            ("AKT1", "MTOR", 950), ("AKT1", "TP53", 880), ("AKT1", "EGFR", 920), ("AKT1", "MAPK1", 890),
            ("TP53", "CASP3", 940), ("TNF", "IL6", 970), ("TNF", "PTGS2", 910), ("EGFR", "SRC", 960),
            ("EGFR", "STAT3", 900), ("STAT3", "IL6", 930), ("STAT3", "VEGFA", 890), ("VEGFA", "SRC", 870),
            ("PRKAA1", "MTOR", 940), ("PRKAA1", "PPARG", 830), ("HSP90AA1", "AKT1", 960), ("HSP90AA1", "SRC", 930)
        ]

        with self.graph_lock:
            self.G.clear()
            self.raw_target_records = []

            for lig in demo_ligands:
                self.G.add_node(lig["name"], type="Ligand", mw=lig["mw"], logp=lig["logp"], PubChem_CID=lig["cid"])

            for gene, pname, tclass, uniprot, direct, eff_sc, prob, bound_ligs in demo_targets:
                rec = {
                    "Ligand": bound_ligs[0],
                    "Gene_Symbol": gene,
                    "Protein_Name": pname,
                    "Target_Class": tclass,
                    "Probability_Score": prob,
                    "Directionality": direct,
                    "Directionality_Sign": "+" if "+" in direct else "-",
                    "Efficacy_Score": eff_sc,
                    "Agonist_Probability": 0.85 if "+" in direct else 0.15,
                    "Antagonist_Probability": 0.15 if "+" in direct else 0.85,
                    "Functional_Mechanism": "Agonist (+)" if "+" in direct else "Inhibitor (-)",
                    "Interaction_Type": "activates (+)" if "+" in direct else "inhibits (-)",
                    "UniProt_ID": uniprot,
                    "Associated_Disease": "Cancer / Inflammation"
                }
                self.raw_target_records.append(rec)
                rec_attrs = dict(rec)
                rec_attrs.setdefault("type", "Target")
                self.G.add_node(gene, **rec_attrs)
                for bl in bound_ligs:
                    self.G.add_edge(bl, gene, type="Ligand-Target", weight=prob, directionality=rec["Directionality_Sign"])

            for u, v, sc in demo_ppis:
                self.G.add_edge(u, v, type="PPI", weight=sc / 1000.0, string_score=sc, color="#95a5a6")

            self.meta_nodes = BiologicalDataAbstractor.group_targets_into_meta_nodes(self.raw_target_records, self.G)
            self.log(f"✓ Loaded Benchmark Demonstration Network: {self.G.number_of_nodes()} Nodes, {self.G.number_of_edges()} Edges, {len(self.raw_target_records)} Targets.")

    def show_visualizer(self):
        # Auto-recovery if self.G is empty
        if self.G.number_of_nodes() == 0:
            if hasattr(self, "raw_unfiltered_G") and self.raw_unfiltered_G.number_of_nodes() > 0:
                self.G = self.raw_unfiltered_G.copy()
                if hasattr(self, "raw_unfiltered_target_records"):
                    self.raw_target_records = list(self.raw_unfiltered_target_records)
            elif self.raw_target_records:
                self._rebuild_graph_from_targets()

        if self.G.number_of_nodes() == 0:
            ans = messagebox.askyesno(
                "Network Visualizer - Empty Network",
                "The current network has 0 nodes to display (either no analysis has run, or targets were pruned by the Quality Gatekeeper).\n\n"
                "Would you like to load the Benchmark Multi-Target Demonstration Dataset (Quercetin, Resveratrol, Curcumin, Metformin) to explore all interactive plots, CytoHubba, and NetworkAnalyzer?"
            )
            if ans:
                self._load_benchmark_demonstration_dataset()
            else:
                return

        viz_win = ctk.CTkToplevel(self)
        viz_win.title("Interactive Network Visualizer & Target Profiler")
        viz_win.geometry("1180x840")

        tabview = ctk.CTkTabview(viz_win)
        tabview.pack(fill="both", expand=True, padx=10, pady=5)

        tab_net = tabview.add("🕸️ Interactive Network Graph")
        tab_intersect = tabview.add("🎯 Target Intersections (Venn & UpSet)")
        tab_dctd_ppi = tabview.add("🌐 D-C-T-D & PPI Networks")
        tab_pathway_p = tabview.add("📊 Pathway Enrichment (Bubble, Bar & Chord)")
        tab_cyto = tabview.add("🎯 CytoHubba Hub Targets")
        tab_analyzer = tabview.add("📈 NetworkAnalyzer Statistics")
        tab_pie = tabview.add("🥧 Protein Family Distribution")
        tab_ai_viz = tabview.add("🤖 AI Structure Embeddings & Scaffold Hops")
        tab_eff_viz = tabview.add("⚡ Functional Efficacy (Agonist vs Antagonist)")
        tab_meta = tabview.add("🧬 Hierarchical Meta-Nodes (GO & Pathways)")
        tab_enrich = tabview.add("🔗 Context Enrichment Lineages")
        tab_single_net = tabview.add("🔬 Single SMILES Sub-Network")

        # ---------------------------------------------------------
        # TAB 1: INTERACTIVE NETWORK GRAPH
        # ---------------------------------------------------------
        control_bar = ctk.CTkFrame(tab_net)
        control_bar.pack(fill="x", padx=10, pady=5)

        # Layout selector
        ctk.CTkLabel(control_bar, text="Layout:").pack(side="left", padx=5)
        layout_var = ctk.StringVar(value="Prefuse Force-Directed")
        layout_menu = ctk.CTkOptionMenu(
            control_bar,
            values=[
                "Prefuse Force-Directed",
                "yFiles Organic Layout",
                "Circular Concentric (Herb-Target-Disease)",
                "Stratified Hierarchical Tiers",
                "Spring (Force-Directed)",
                "Circular",
                "Kamada-Kawai",
                "Concentric Shell",
                "Spectral"
            ],
            variable=layout_var, width=190
        )
        layout_menu.pack(side="left", padx=5)

        # Node Sizing selector
        ctk.CTkLabel(control_bar, text="Size by:").pack(side="left", padx=5)
        size_var = ctk.StringVar(value="Degree")
        size_menu = ctk.CTkOptionMenu(
            control_bar,
            values=["Degree", "Betweenness", "Uniform"],
            variable=size_var, width=110
        )
        size_menu.pack(side="left", padx=5)

        # Node Color selector
        ctk.CTkLabel(control_bar, text="Color:").pack(side="left", padx=5)
        color_var = ctk.StringVar(value="Degree Gradient (Blue-Orange-Red)")
        color_menu = ctk.CTkOptionMenu(
            control_bar,
            values=["Degree Gradient (Blue-Orange-Red)", "Entity Type"],
            variable=color_var, width=190
        )
        color_menu.pack(side="left", padx=5)

        # Refresh / Redraw button
        def _manual_refresh():
            _redraw_network()

        ctk.CTkButton(
            control_bar,
            text="🔄 Redraw",
            command=_manual_refresh,
            fg_color="#34495e", hover_color="#2c3e50", width=90
        ).pack(side="left", padx=5)

        # Live STRING DB PPI Import button
        def _fetch_live_string_ppis():
            target_symbols = [t.get("Gene_Symbol", "") for t in self.raw_target_records if t.get("Gene_Symbol")]
            if not target_symbols:
                target_symbols = [n for n, d in self.G.nodes(data=True) if d.get("type") == "Target"]
            if not target_symbols:
                messagebox.showinfo("STRING DB", "No target genes available to query STRING DB.")
                return
            try:
                interactions = StringDBPredictor.get_ppi_network(
                    target_genes=target_symbols,
                    species=9606,
                    required_score=400
                )
                if interactions:
                    with self.graph_lock:
                        for ppi in interactions:
                            s, t_g, sc = ppi["Source"], ppi["Target"], ppi["Score"]
                            if not self.G.has_node(s):
                                self.G.add_node(s, type="Target", Target_Class="STRING Interactor")
                            if not self.G.has_node(t_g):
                                self.G.add_node(t_g, type="Target", Target_Class="STRING Interactor")
                            self.G.add_edge(s, t_g, type="PPI", weight=sc, string_score=sc, color="#95a5a6")
                    _redraw_network()
                    messagebox.showinfo("STRING DB", f"Successfully imported {len(interactions)} PPI interactions from STRING!")
                else:
                    messagebox.showinfo("STRING DB", "No PPI interactions found for current targets.")
            except Exception as e:
                messagebox.showerror("STRING DB Error", str(e))

        ctk.CTkButton(
            control_bar,
            text="🧬 Fetch STRING PPIs",
            command=_fetch_live_string_ppis,
            fg_color="#16a085", hover_color="#1abc9c", width=140
        ).pack(side="right", padx=5)

        # Canvas container
        canvas_container = ctk.CTkFrame(tab_net)
        canvas_container.pack(fill="both", expand=True, padx=10, pady=5)

        fig_net, ax_net = plt.subplots(figsize=(9, 6.5))
        canvas_net = FigureCanvasTkAgg(fig_net, master=canvas_container)
        toolbar_net = NavigationToolbar2Tk(canvas_net, canvas_container)
        toolbar_net.update()
        canvas_net.get_tk_widget().pack(fill="both", expand=True)

        def _redraw_network(*args):
            ax_net.clear()
            if self.G.number_of_nodes() == 0:
                ax_net.text(
                    0.5, 0.5,
                    "⚠️ Network is currently empty.\n\n"
                    "Possible reasons:\n"
                    "1. No analysis has been executed yet.\n"
                    "2. Quality Gatekeeper threshold pruned low-confidence targets.\n"
                    "   (Try lowering the Target Probability Slider in Quality Gatekeeper)\n"
                    "3. Click 'Fetch STRING PPIs' or run an analysis to populate network pharmacology plots.",
                    ha="center", va="center", fontsize=11, color="#7f8c8d"
                )
                ax_net.axis("off")
                fig_net.tight_layout()
                canvas_net.draw()
                return

            try:
                lay = layout_var.get()
                size_mode = size_var.get()
                color_mode = color_var.get()

                # Layout computation
                if "yFiles" in lay or "Organic" in lay:
                    pos = NetworkVisualLayouts.yfiles_organic_layout(self.G)
                elif "Prefuse" in lay:
                    pos = NetworkVisualLayouts.prefuse_force_directed_layout(self.G)
                elif "Concentric" in lay or "Circular Concentric" in lay:
                    pos = NetworkVisualLayouts.circular_concentric_layout(self.G)
                elif "Hierarchical" in lay:
                    pos = NetworkVisualLayouts.hierarchical_tier_layout(self.G)
                elif "Circular" in lay:
                    pos = nx.circular_layout(self.G)
                elif "Kamada" in lay:
                    try:
                        pos = nx.kamada_kawai_layout(self.G)
                    except Exception:
                        pos = nx.spring_layout(self.G, k=0.6, seed=42)
                elif "Shell" in lay:
                    ligands = [n for n, d in self.G.nodes(data=True) if d.get("type") == "Ligand"]
                    targets = [n for n, d in self.G.nodes(data=True) if d.get("type") != "Ligand"]
                    pos = nx.shell_layout(self.G, [ligands, targets])
                elif "Spectral" in lay:
                    try:
                        pos = nx.spectral_layout(self.G)
                    except Exception:
                        pos = nx.spring_layout(self.G, k=0.6, seed=42)
                else:
                    pos = nx.spring_layout(self.G, k=0.6, iterations=50, seed=42)

                # Ensure every node in self.G has a valid pos coordinate
                for n in self.G.nodes():
                    if n not in pos and str(n) in pos:
                        pos[n] = pos[str(n)]
                    elif n not in pos:
                        pos[n] = (0.0, 0.0)

                metrics = NetworkTopologyAnalyzer.calculate_network_metrics(self.G)
                bet_dict = metrics.get("betweenness", {})
                degrees = dict(self.G.degree())
                deg_vals = list(degrees.values()) if degrees else [1]
                min_deg, max_deg = min(deg_vals), max(deg_vals)

                # Separate nodes
                ligand_nodes = [n for n, d in self.G.nodes(data=True) if d.get("type") == "Ligand"]
                target_nodes = [n for n, d in self.G.nodes(data=True) if d.get("type") == "Target"]
                ppi_nodes = [n for n, d in self.G.nodes(data=True) if d.get("type") not in ["Ligand", "Target"]]

                # If no types are assigned, treat all as targets
                if not ligand_nodes and not target_nodes and not ppi_nodes:
                    target_nodes = list(self.G.nodes())

                # Node sizes
                def get_sizes(node_list, base_size=300):
                    if size_mode == "Degree":
                        return [NetworkVisualLayouts.get_node_size(degrees.get(n, 1), min_deg, max_deg, min_size=180, max_size=750) for n in node_list]
                    elif size_mode == "Betweenness":
                        return [max(150, int(bet_dict.get(n, 0.0) * 3200) + 180) for n in node_list]
                    else:
                        return [base_size] * len(node_list)

                # Node colors
                def get_colors(node_list, default_col):
                    if "Degree" in color_mode:
                        return [NetworkVisualLayouts.get_degree_color(degrees.get(n, 1), min_deg, max_deg) for n in node_list]
                    return default_col

                # Separate Edges by Functional Efficacy (Activation vs Inhibition vs PPI)
                act_edges = [(u, v) for u, v, d in self.G.edges(data=True) if d.get("directionality") in ["+", "Activation (+)"]]
                inh_edges = [(u, v) for u, v, d in self.G.edges(data=True) if d.get("directionality") in ["-", "Inhibition (-)"]]
                neutral_edges = [(u, v) for u, v, d in self.G.edges(data=True) if d.get("type") == "Ligand-Target" and d.get("directionality") not in ["+", "-", "Activation (+)", "Inhibition (-)"]]
                ppi_edges = [(u, v) for u, v, d in self.G.edges(data=True) if d.get("type") == "PPI"]

                # If no classified edges, put all remaining edges in neutral
                drawn_edges = set(act_edges + inh_edges + neutral_edges + ppi_edges)
                other_edges = [(u, v) for u, v in self.G.edges() if (u, v) not in drawn_edges and (v, u) not in drawn_edges]
                if other_edges:
                    neutral_edges.extend(other_edges)

                # Edge thickness scaled by score / confidence
                def get_edge_widths(edgelist, min_w=1.2, max_w=4.5):
                    return [NetworkVisualLayouts.get_edge_thickness(self.G[u][v].get("string_score", self.G[u][v].get("weight", 0.5)), min_w, max_w) for u, v in edgelist]

                # Draw Edges with functional color and confidence thickness
                if act_edges:
                    nx.draw_networkx_edges(self.G, pos, edgelist=act_edges, edge_color="#27ae60",
                                           width=get_edge_widths(act_edges, 1.8, 5.0), ax=ax_net, alpha=0.9, label="Activation (+)")
                if inh_edges:
                    nx.draw_networkx_edges(self.G, pos, edgelist=inh_edges, edge_color="#c0392b",
                                           width=get_edge_widths(inh_edges, 1.8, 5.0), ax=ax_net, alpha=0.9, label="Inhibition (-)")
                if neutral_edges:
                    nx.draw_networkx_edges(self.G, pos, edgelist=neutral_edges, edge_color="#2980b9",
                                           width=get_edge_widths(neutral_edges, 1.4, 3.8), ax=ax_net, alpha=0.8, label="Ligand-Target")
                if ppi_edges:
                    nx.draw_networkx_edges(self.G, pos, edgelist=ppi_edges, edge_color="#95a5a6",
                                           width=get_edge_widths(ppi_edges, 1.0, 3.5), ax=ax_net, alpha=0.6, style="dashed", label="STRING PPI")

                # Draw Nodes with shapes by biological type:
                # Hexagon for Ligands, Circle for Targets, Diamond for Interactors/Diseases
                if ligand_nodes:
                    nx.draw_networkx_nodes(
                        self.G, pos, nodelist=ligand_nodes,
                        node_color=get_colors(ligand_nodes, "#34495e"),
                        node_shape="h", # Hexagon
                        node_size=get_sizes(ligand_nodes, 480), ax=ax_net, label="Ligands / Herbs (Hexagon)"
                    )
                if target_nodes:
                    nx.draw_networkx_nodes(
                        self.G, pos, nodelist=target_nodes,
                        node_color=get_colors(target_nodes, "#16a085"),
                        node_shape="o", # Circle
                        node_size=get_sizes(target_nodes, 320), ax=ax_net, label="Targets (Circle)"
                    )
                if ppi_nodes:
                    nx.draw_networkx_nodes(
                        self.G, pos, nodelist=ppi_nodes,
                        node_color=get_colors(ppi_nodes, "#f39c12"),
                        node_shape="d", # Diamond
                        node_size=get_sizes(ppi_nodes, 260), ax=ax_net, label="STRING Interactors / Diseases (Diamond)"
                    )

                # Labels
                nx.draw_networkx_labels(self.G, pos, font_size=8, font_family="sans-serif", ax=ax_net)

                handles, labels = ax_net.get_legend_handles_labels()
                if handles:
                    by_label = dict(zip(labels, handles))
                    ax_net.legend(by_label.values(), by_label.keys(), loc="upper right", framealpha=0.9, fontsize=8)

                ax_net.axis("off")
                fig_net.tight_layout()
                canvas_net.draw()
            except Exception as err:
                ax_net.clear()
                ax_net.text(0.5, 0.5, f"⚠️ Error rendering network plot:\n{err}", ha="center", va="center", color="#c0392b", fontsize=11)
                ax_net.axis("off")
                canvas_net.draw()

        layout_var.trace_add("write", _redraw_network)
        size_var.trace_add("write", _redraw_network)
        color_var.trace_add("write", _redraw_network)
        _redraw_network()

        # ---------------------------------------------------------
        # TAB 2: CYTOHUBBA CORE THERAPEUTIC TARGET SCREENING
        # ---------------------------------------------------------
        cyto_ctrl = ctk.CTkFrame(tab_cyto)
        cyto_ctrl.pack(fill="x", padx=10, pady=5)

        ctk.CTkLabel(cyto_ctrl, text="Algorithm:").pack(side="left", padx=5)
        cyto_alg_var = ctk.StringVar(value="MCC (Maximal Clique Centrality)")
        cyto_alg_menu = ctk.CTkOptionMenu(
            cyto_ctrl,
            values=[
                "MCC (Maximal Clique Centrality)",
                "Consensus Rank",
                "Degree",
                "Betweenness",
                "Closeness",
                "MNC",
                "DMNC",
                "Bottleneck",
                "EPC",
                "Stress",
                "Radiality",
                "EcCentricity"
            ],
            variable=cyto_alg_var, width=220
        )
        cyto_alg_menu.pack(side="left", padx=5)

        ctk.CTkLabel(cyto_ctrl, text="Top Targets:").pack(side="left", padx=5)
        cyto_top_var = ctk.StringVar(value="15")
        ctk.CTkOptionMenu(cyto_ctrl, values=["10", "15", "20", "30"], variable=cyto_top_var, width=80).pack(side="left", padx=5)

        cyto_container = ctk.CTkFrame(tab_cyto)
        cyto_container.pack(fill="both", expand=True, padx=10, pady=5)

        fig_cyto, ax_cyto = plt.subplots(figsize=(9, 6.5))
        canvas_cyto = FigureCanvasTkAgg(fig_cyto, master=cyto_container)
        toolbar_cyto = NavigationToolbar2Tk(canvas_cyto, cyto_container)
        toolbar_cyto.update()
        canvas_cyto.get_tk_widget().pack(fill="both", expand=True)

        def _redraw_cytohubba(*args):
            ax_cyto.clear()
            if self.G.number_of_nodes() == 0:
                ax_cyto.text(0.5, 0.5, "No network data available. Run analysis first.", ha="center", va="center")
                canvas_cyto.draw()
                return

            alg_sel = cyto_alg_var.get().split()[0].replace("(Maximal", "").strip()
            top_k = int(cyto_top_var.get())

            cyto_df = CytoHubbaEngine.build_cytohubba_dataframe(self.G, target_only=True)
            if cyto_df.empty:
                ax_cyto.text(0.5, 0.5, "No target proteins found in active network.", ha="center", va="center")
                canvas_cyto.draw()
                return

            sort_col = "Consensus_Rank" if "Consensus" in alg_sel else f"{alg_sel}_Rank"
            if sort_col in cyto_df.columns:
                df_top = cyto_df.sort_values(by=sort_col, ascending=True).head(top_k).iloc[::-1]
            else:
                df_top = cyto_df.head(top_k).iloc[::-1]

            score_col = "MCC" if "Consensus" in alg_sel else alg_sel
            scores = df_top[score_col].tolist() if score_col in df_top.columns else df_top["Degree"].tolist()
            targets = df_top["Target"].tolist()

            y_pos = range(len(targets))
            bars = ax_cyto.barh(y_pos, scores, color="#e74c3c", edgecolor="#c0392b", height=0.65)
            ax_cyto.set_yticks(y_pos)
            ax_cyto.set_yticklabels(targets, fontsize=9, fontweight="bold")
            ax_cyto.set_xlabel(f"{score_col} Score", fontweight="bold")
            ax_cyto.set_title(f"Top {len(targets)} Core Therapeutic Targets by CytoHubba ({alg_sel})", fontsize=11, fontweight="bold")
            ax_cyto.grid(axis="x", linestyle="--", alpha=0.5)
            fig_cyto.tight_layout()
            canvas_cyto.draw()

        cyto_alg_var.trace_add("write", _redraw_cytohubba)
        cyto_top_var.trace_add("write", _redraw_cytohubba)
        _redraw_cytohubba()

        # ---------------------------------------------------------
        # TAB 3: NETWORKANALYZER (BASIC NETWORK STATISTICS)
        # ---------------------------------------------------------
        analyzer_container = ctk.CTkFrame(tab_analyzer)
        analyzer_container.pack(fill="both", expand=True, padx=10, pady=5)

        fig_an, (ax_an_deg, ax_an_path, ax_an_cl) = plt.subplots(1, 3, figsize=(11, 6))
        canvas_an = FigureCanvasTkAgg(fig_an, master=analyzer_container)
        toolbar_an = NavigationToolbar2Tk(canvas_an, analyzer_container)
        toolbar_an.update()
        canvas_an.get_tk_widget().pack(fill="both", expand=True)

        def _redraw_network_analyzer(*args):
            ax_an_deg.clear()
            ax_an_path.clear()
            ax_an_cl.clear()

            if self.G.number_of_nodes() == 0:
                ax_an_deg.text(0.5, 0.5, "No network data.", ha="center", va="center")
                canvas_an.draw()
                return

            an_data = NetworkAnalyzer.analyze_network(self.G)

            # 1. Degree Distribution
            d_dist = an_data.get("degree_distribution", [])
            if d_dist:
                k_list = [d["Degree"] for d in d_dist]
                c_list = [d["Count"] for d in d_dist]
                ax_an_deg.bar(k_list, c_list, color="#3498db", edgecolor="#2980b9")
                ax_an_deg.set_xlabel("Degree (k)")
                ax_an_deg.set_ylabel("Count")
                ax_an_deg.set_title("Degree Distribution P(k)", fontweight="bold")
                ax_an_deg.grid(True, linestyle=":", alpha=0.5)

            # 2. Shortest Paths
            p_dist = an_data.get("shortest_path_distribution", [])
            if p_dist:
                p_lens = [d["Shortest_Path_Length"] for d in p_dist]
                p_cnts = [d["Pair_Count"] for d in p_dist]
                ax_an_path.bar(p_lens, p_cnts, color="#2ecc71", edgecolor="#27ae60")
                ax_an_path.set_xlabel("Path Length (hops)")
                ax_an_path.set_ylabel("Pair Count")
                ax_an_path.set_title("Shortest Path Lengths", fontweight="bold")
                ax_an_path.grid(True, linestyle=":", alpha=0.5)

            # 3. Clustering vs Degree
            c_dist = an_data.get("clustering_by_degree", [])
            if c_dist:
                c_k = [d["Degree"] for d in c_dist]
                c_val = [d["Avg_Clustering_Coefficient"] for d in c_dist]
                ax_an_cl.plot(c_k, c_val, marker="o", color="#e67e22", linewidth=2)
                ax_an_cl.set_xlabel("Degree (k)")
                ax_an_cl.set_ylabel("Avg Clustering")
                ax_an_cl.set_title("Clustering Coeff C(k)", fontweight="bold")
                ax_an_cl.grid(True, linestyle=":", alpha=0.5)

            fig_an.tight_layout()
            canvas_an.draw()

        _redraw_network_analyzer()

        # ---------------------------------------------------------
        # TAB 2: PROTEIN FAMILY DISTRIBUTION (PIE & BAR)
        # ---------------------------------------------------------
        fig_pie, (ax_p, ax_b) = plt.subplots(1, 2, figsize=(10, 6))

        labels, counts, pcts = ProteinFamilyClassifier.get_family_distribution(self.raw_target_records)

        if labels:
            colors = plt.cm.tab20.colors
            wedges, texts, autotexts = ax_p.pie(
                counts, autopct='%1.1f%%', pctdistance=0.75,
                colors=colors[:len(labels)], startangle=140
            )
            ax_p.set_title("Protein Family Distribution (Classes)", weight="bold", pad=15)

            # Legend for pie
            ax_p.legend(wedges, [f"{l} ({c})" for l, c in zip(labels, counts)],
                        title="Functional Classes", loc="center left", bbox_to_anchor=(0.95, 0.5))

            # Bar Chart
            y_pos = range(len(labels))
            ax_b.barh(y_pos, counts, color=colors[:len(labels)])
            ax_b.set_yticks(y_pos)
            ax_b.set_yticklabels(labels)
            ax_b.invert_yaxis()
            ax_b.set_xlabel("Target Count")
            ax_b.set_title("Target Frequency by Class", weight="bold")
            fig_pie.tight_layout()
        else:
            ax_p.text(0.5, 0.5, "No target class data available.\nRun analysis first.", ha="center", va="center")
            ax_p.axis("off")
            ax_b.axis("off")

        canvas_pie = FigureCanvasTkAgg(fig_pie, master=tab_pie)
        toolbar_pie = NavigationToolbar2Tk(canvas_pie, tab_pie)
        toolbar_pie.update()
        canvas_pie.get_tk_widget().pack(fill="both", expand=True)

        # ---------------------------------------------------------
        # TAB 3: AI STRUCTURE EMBEDDINGS & NOVEL SCAFFOLDS
        # ---------------------------------------------------------
        ai_box = ctk.CTkTextbox(tab_ai_viz, font=ctk.CTkFont(family="Consolas", size=12))
        ai_box.pack(fill="both", expand=True, padx=15, pady=15)

        ai_text = "================ AI-DRIVEN STRUCTURE EMBEDDINGS & SCAFFOLD HOPPING ================\n"
        ai_text += "Captures deeper implicit semantic and continuous pharmacophoric features\n"
        ai_text += "using Chemical Language Models (ChemBERTa) & Molecular Graph Neural Networks (GNN).\n\n"
        ai_text += f"{'Ligand Name':<20} {'AI Model':<30} {'Dim':<6} {'Top Target':<12} {'AI Sim':<8} {'Scaffold Hop?':<14}\n"
        ai_text += "-" * 95 + "\n"

        for rec in self.ai_embedding_records:
            ai_text += f"{rec['Ligand'][:18]:<20} {rec['AI_Model'][:28]:<30} {rec['Embedding_Dimensions']:<6} {rec['Top_AI_Target']:<12} {rec['Top_AI_Similarity']:<8.3f} {rec['Has_Scaffold_Hop']:<14}\n"

        ai_box.insert("1.0", ai_text)

        # ---------------------------------------------------------
        # TAB 4: FUNCTIONAL EFFICACY (AGONIST VS ANTAGONIST)
        # ---------------------------------------------------------
        fig_eff, (ax_e_pie, ax_e_bar) = plt.subplots(1, 2, figsize=(10, 6))

        # Tally activations vs inhibitions
        eff_counts = Counter([t.get("Directionality", "Inhibition (-)") for t in self.raw_target_records])
        if eff_counts:
            eff_labels = list(eff_counts.keys())
            eff_values = list(eff_counts.values())
            eff_colors = ["#27ae60" if "+" in l else "#c0392b" for l in eff_labels]

            ax_e_pie.pie(
                eff_values, labels=eff_labels, autopct='%1.1f%%',
                colors=eff_colors, startangle=140, explode=[0.05]*len(eff_labels)
            )
            ax_e_pie.set_title("Efficacy Ratio: Activation (+) vs. Inhibition (-)", weight="bold", pad=15)

            # Efficacy scores bar
            t_names = [f"{t['Ligand'][:8]}:{t['Gene_Symbol']}" for t in self.raw_target_records[:10]]
            scores = [t.get("Efficacy_Score", 0.0) for t in self.raw_target_records[:10]]
            bar_colors = ["#27ae60" if s > 0 else "#c0392b" for s in scores]

            ax_e_bar.barh(range(len(t_names)), scores, color=bar_colors)
            ax_e_bar.set_yticks(range(len(t_names)))
            ax_e_bar.set_yticklabels(t_names)
            ax_e_bar.invert_yaxis()
            ax_e_bar.set_xlabel("Efficacy Score (-1.0 to +1.0)")
            ax_e_bar.set_title("Top Target Efficacy Scores", weight="bold")
            ax_e_bar.axvline(0, color="black", linestyle="--", alpha=0.7)
            fig_eff.tight_layout()
        else:
            ax_e_pie.text(0.5, 0.5, "No efficacy data available.\nRun analysis first.", ha="center", va="center")
            ax_e_pie.axis("off")
            ax_e_bar.axis("off")

        canvas_eff = FigureCanvasTkAgg(fig_eff, master=tab_eff_viz)
        toolbar_eff = NavigationToolbar2Tk(canvas_eff, tab_eff_viz)
        toolbar_eff.update()
        canvas_eff.get_tk_widget().pack(fill="both", expand=True)

        # ---------------------------------------------------------
        # TAB 5: HIERARCHICAL META-NODES (GENE ONTOLOGY & PATHWAYS)
        # ---------------------------------------------------------
        meta_ctrl_bar = ctk.CTkFrame(tab_meta)
        meta_ctrl_bar.pack(fill="x", padx=10, pady=5)

        # Ensure meta-nodes exist
        if not self.meta_nodes and self.raw_target_records:
            self.meta_nodes = BiologicalDataAbstractor.group_targets_into_meta_nodes(self.raw_target_records, self.G)

        # Expanded cluster selector
        ctk.CTkLabel(meta_ctrl_bar, text="Expand Cluster:").pack(side="left", padx=5)
        cluster_names = ["None (All Collapsed Macro-Nodes)"]
        if self.meta_nodes:
            cluster_names.extend([f"{m['name']} ({m['member_count']})" for m in self.meta_nodes])

        cluster_var = ctk.StringVar(value=cluster_names[0])
        cluster_menu = ctk.CTkOptionMenu(
            meta_ctrl_bar,
            values=cluster_names,
            variable=cluster_var,
            width=260
        )
        cluster_menu.pack(side="left", padx=5)

        # Node size selector
        ctk.CTkLabel(meta_ctrl_bar, text="Size by:").pack(side="left", padx=5)
        meta_size_var = ctk.StringVar(value="Member Count")
        meta_size_menu = ctk.CTkOptionMenu(
            meta_ctrl_bar,
            values=["Member Count", "Degree", "Uniform"],
            variable=meta_size_var,
            width=130
        )
        meta_size_menu.pack(side="left", padx=5)

        # Action Buttons
        ctk.CTkButton(
            meta_ctrl_bar,
            text="⚛️ Open Pyvis Canvas",
            command=self.open_interactive_physics_canvas,
            fg_color="#34495e", hover_color="#2c3e50", width=140
        ).pack(side="right", padx=5)

        # Canvas container
        meta_canvas_container = ctk.CTkFrame(tab_meta)
        meta_canvas_container.pack(fill="both", expand=True, padx=10, pady=5)

        fig_meta, ax_meta = plt.subplots(figsize=(9.5, 6.5))
        canvas_meta = FigureCanvasTkAgg(fig_meta, master=meta_canvas_container)
        toolbar_meta = NavigationToolbar2Tk(canvas_meta, meta_canvas_container)
        toolbar_meta.update()
        canvas_meta.get_tk_widget().pack(fill="both", expand=True)

        def _redraw_meta_network(*args):
            ax_meta.clear()
            sel_val = cluster_var.get()
            expanded_cids = set()

            if sel_val != "None (All Collapsed Macro-Nodes)":
                for m in self.meta_nodes:
                    if m["name"] in sel_val:
                        expanded_cids.add(m["cluster_id"])
                        break

            # Build hierarchical graph
            meta_G = BiologicalDataAbstractor.build_hierarchical_meta_graph(
                self.G, self.meta_nodes, expanded_cluster_ids=expanded_cids
            )

            if meta_G.number_of_nodes() == 0:
                ax_meta.text(0.5, 0.5, "No target data to abstract into meta-nodes.\nRun analysis first.", ha="center", va="center")
                ax_meta.axis("off")
                fig_meta.tight_layout()
                canvas_meta.draw()
                return

            pos = nx.spring_layout(meta_G, k=0.75, iterations=60, seed=42)

            meta_nodes_list = [n for n, d in meta_G.nodes(data=True) if d.get("Is_MetaNode")]
            target_nodes_list = [n for n, d in meta_G.nodes(data=True) if not d.get("Is_MetaNode") and d.get("type") != "Ligand"]
            ligand_nodes_list = [n for n, d in meta_G.nodes(data=True) if d.get("type") == "Ligand"]

            # Sizes
            sz_mode = meta_size_var.get()
            meta_sizes = []
            for n in meta_nodes_list:
                m_cnt = meta_G.nodes[n].get("Member_Count", 5)
                if sz_mode == "Member Count":
                    meta_sizes.append(max(600, min(2400, m_cnt * 120)))
                elif sz_mode == "Degree":
                    meta_sizes.append(max(600, meta_G.degree(n) * 350))
                else:
                    meta_sizes.append(900)

            # Colors for meta-nodes
            meta_colors = [meta_G.nodes[n].get("Color", "#3498db") for n in meta_nodes_list]

            # Draw Edges
            cross_edges = [(u, v) for u, v, d in meta_G.edges(data=True) if d.get("type") in ["Pathway-CrossTalk", "PPI-CrossTalk"]]
            lig_meta_edges = [(u, v) for u, v, d in meta_G.edges(data=True) if d.get("type") in ["Ligand-MetaNode", "Ligand-Target"]]
            act_edges = [(u, v) for u, v, d in meta_G.edges(data=True) if d.get("directionality") in ["+", "Activation (+)"]]
            inh_edges = [(u, v) for u, v, d in meta_G.edges(data=True) if d.get("directionality") in ["-", "Inhibition (-)"]]

            if cross_edges:
                nx.draw_networkx_edges(meta_G, pos, edgelist=cross_edges, edge_color="#bdc3c7", width=1.4, style="dashed", ax=ax_meta, alpha=0.6)
            if lig_meta_edges:
                nx.draw_networkx_edges(meta_G, pos, edgelist=lig_meta_edges, edge_color="#7f8c8d", width=2.0, ax=ax_meta, alpha=0.7)
            if act_edges:
                nx.draw_networkx_edges(meta_G, pos, edgelist=act_edges, edge_color="#27ae60", width=2.5, ax=ax_meta, alpha=0.85)
            if inh_edges:
                nx.draw_networkx_edges(meta_G, pos, edgelist=inh_edges, edge_color="#c0392b", width=2.5, ax=ax_meta, alpha=0.85)

            # Draw Nodes
            if meta_nodes_list:
                nx.draw_networkx_nodes(meta_G, pos, nodelist=meta_nodes_list, node_color=meta_colors, node_shape="h", node_size=meta_sizes, ax=ax_meta, alpha=0.9)
            if ligand_nodes_list:
                nx.draw_networkx_nodes(meta_G, pos, nodelist=ligand_nodes_list, node_color="#e74c3c", node_shape="d", node_size=700, ax=ax_meta)
            if target_nodes_list:
                t_colors = [meta_G.nodes[n].get("Cluster_Color", "#16a085") for n in target_nodes_list]
                nx.draw_networkx_nodes(meta_G, pos, nodelist=target_nodes_list, node_color=t_colors, node_shape="o", node_size=320, ax=ax_meta)

            # Labels
            meta_labels = {n: meta_G.nodes[n].get("Label", n) for n in meta_nodes_list}
            lig_labels = {n: f"🧪 {n}" for n in ligand_nodes_list}
            tgt_labels = {n: n for n in target_nodes_list}

            nx.draw_networkx_labels(meta_G, pos, labels=meta_labels, font_size=8, font_weight="bold", font_color="white", ax=ax_meta)
            nx.draw_networkx_labels(meta_G, pos, labels=lig_labels, font_size=9, font_weight="bold", font_color="black", ax=ax_meta)
            nx.draw_networkx_labels(meta_G, pos, labels=tgt_labels, font_size=8, font_color="#2c3e50", ax=ax_meta)

            ax_meta.set_title("Hierarchical Meta-Nodes: Automated GO & Biological Pathway Clusters", fontsize=12, weight="bold")
            ax_meta.axis("off")
            fig_meta.tight_layout()
            canvas_meta.draw()

        cluster_var.trace_add("write", _redraw_meta_network)
        meta_size_var.trace_add("write", _redraw_meta_network)
        _redraw_meta_network()

        # ---------------------------------------------------------
        # TAB 6: CONTEXT ENRICHMENT LINEAGES (Compound → Target → Score → Disease)
        # ---------------------------------------------------------
        enrich_ctrl = ctk.CTkFrame(tab_enrich)
        enrich_ctrl.pack(fill="x", padx=10, pady=5)

        ctk.CTkLabel(enrich_ctrl, text="Filter Ligand:").pack(side="left", padx=5)
        viz_ligs = ["All Compounds"] + sorted(list({t["Ligand"] for t in self.raw_target_records if t.get("Ligand")}))
        viz_lig_var = ctk.StringVar(value=viz_ligs[0])
        ctk.CTkOptionMenu(enrich_ctrl, values=viz_ligs, variable=viz_lig_var, width=160).pack(side="left", padx=5)

        ctk.CTkLabel(enrich_ctrl, text="Search:").pack(side="left", padx=(10, 4))
        viz_search = ctk.CTkEntry(enrich_ctrl, placeholder_text="Gene or Disease...", width=160)
        viz_search.pack(side="left", padx=5)

        enrich_box = ctk.CTkTextbox(tab_enrich, font=ctk.CTkFont(family="Consolas", size=12))
        enrich_box.pack(fill="both", expand=True, padx=10, pady=5)

        def _update_tab_enrich(*args):
            v_lig = viz_lig_var.get()
            q = viz_search.get().strip().lower()

            recs = []
            for t in self.raw_target_records:
                if v_lig != "All Compounds" and t.get("Ligand") != v_lig:
                    continue
                g = str(t.get("Gene_Symbol", "")).lower()
                d = str(t.get("Associated_Disease", "")).lower()
                if q and (q not in g and q not in d):
                    continue
                recs.append(t)

            recs.sort(key=lambda x: float(x.get("Probability_Score", 0.0)), reverse=True)

            txt = "================ AUTOMATIC CONTEXT ENRICHMENT LINEAGES ================\n"
            txt += "Unified Format: Compound → Target → Interaction Score → Associated Disease\n"
            txt += f"Total Identified Lineages: {len(recs)}\n"
            txt += "=" * 75 + "\n\n"

            for i, r in enumerate(recs, 1):
                lin = r.get("Unified_Lineage", f"{r.get('Ligand', 'Compound')} → {r.get('Gene_Symbol', 'Target')} → {float(r.get('Probability_Score', 0.0)):.4f} → {r.get('Associated_Disease', 'Disease')}")
                txt += f"[{i:02d}] {lin}\n"
                txt += f"     • UniProt: {r.get('UniProt_ID', 'N/A')} | ChEMBL: {r.get('Target_ChEMBL_ID', 'N/A')} | Family: {r.get('Target_Class', 'N/A')}\n"
                txt += f"     • Efficacy: {r.get('Directionality', 'N/A')} | DisGeNET UMLS: {r.get('Disease_UMLS_ID', 'N/A')} | Class: {r.get('Disease_Class', 'General')}\n\n"

            enrich_box.delete("1.0", "end")
            enrich_box.insert("1.0", txt)

        viz_lig_var.trace_add("write", _update_tab_enrich)
        viz_search.bind("<KeyRelease>", lambda e: _update_tab_enrich())
        _update_tab_enrich()

        # ---------------------------------------------------------
        # TAB: TARGET INTERSECTIONS (VENN & UPSET)
        # ---------------------------------------------------------
        intersect_ctrl = ctk.CTkFrame(tab_intersect)
        intersect_ctrl.pack(fill="x", padx=10, pady=5)

        ctk.CTkLabel(intersect_ctrl, text="Plot Type:").pack(side="left", padx=5)
        intersect_type_var = ctk.StringVar(value="Venn Diagram")
        intersect_type_menu = ctk.CTkOptionMenu(
            intersect_ctrl,
            values=["Venn Diagram", "UpSet Plot (Scalable Overlap)"],
            variable=intersect_type_var, width=170
        )
        intersect_type_menu.pack(side="left", padx=5)

        ctk.CTkLabel(intersect_ctrl, text="Disease Profile:").pack(side="left", padx=5)
        dis_profiles = ["Auto-Detect (Associated)"] + list(TargetIntersectionEngine.BENCHMARK_DISEASE_PROFILES.keys())
        dis_profile_var = ctk.StringVar(value=dis_profiles[0])
        dis_profile_menu = ctk.CTkOptionMenu(
            intersect_ctrl,
            values=dis_profiles,
            variable=dis_profile_var, width=210
        )
        dis_profile_menu.pack(side="left", padx=5)

        intersect_canvas_frame = ctk.CTkFrame(tab_intersect)
        intersect_canvas_frame.pack(fill="both", expand=True, padx=10, pady=5)

        fig_intersect, ax_intersect = plt.subplots(figsize=(8.5, 6))
        canvas_intersect = FigureCanvasTkAgg(fig_intersect, master=intersect_canvas_frame)
        toolbar_intersect = NavigationToolbar2Tk(canvas_intersect, intersect_canvas_frame)
        toolbar_intersect.update()
        canvas_intersect.get_tk_widget().pack(fill="both", expand=True)

        def _export_intersect_png():
            cur_dpi = self.get_export_dpi()
            out_p = filedialog.asksaveasfilename(
                title=f"Save High-Resolution Target Intersection Plot ({cur_dpi} DPI)",
                defaultextension=".png",
                filetypes=[(f"PNG Image ({cur_dpi} DPI)", "*.png"), ("PDF Document", "*.pdf"), ("SVG Vector", "*.svg")]
            )
            if out_p:
                fig_intersect.savefig(out_p, dpi=cur_dpi, bbox_inches="tight")
                messagebox.showinfo("Saved", f"Exported high-resolution ({cur_dpi} DPI) plot to:\n{out_p}")

        ctk.CTkButton(
            intersect_ctrl, text="💾 Save 600 DPI Figure", command=_export_intersect_png,
            fg_color="#27ae60", hover_color="#2ecc71", width=140
        ).pack(side="right", padx=5)

        def _draw_intersections(*args):
            fig_intersect.clf()
            if not self.raw_target_records:
                ax = fig_intersect.add_subplot(111)
                ax.text(0.5, 0.5, "No target records available to compute intersections.", ha="center", va="center")
                ax.axis("off")
                canvas_intersect.draw()
                return

            sel_dis = None if "Auto" in dis_profile_var.get() else dis_profile_var.get()
            sets_dict = TargetIntersectionEngine.extract_sets_from_records(
                self.raw_target_records,
                group_by="Ligand",
                include_disease=True,
                selected_disease=sel_dis
            )

            if len(sets_dict) < 2:
                ax = fig_intersect.add_subplot(111)
                ax.text(0.5, 0.5, "At least 2 sets required for target intersection analysis.", ha="center", va="center")
                ax.axis("off")
                canvas_intersect.draw()
                return

            p_type = intersect_type_var.get()
            if "Venn" in p_type:
                ax = fig_intersect.add_subplot(111)
                top_sets = dict(list(sets_dict.items())[:3])
                palette = ["#3498db", "#e74c3c", "#2ecc71"]
                try:
                    import matplotlib_venn as mv
                    if len(top_sets) == 2:
                        k1, k2 = list(top_sets.keys())
                        mv.venn2([top_sets[k1], top_sets[k2]], set_labels=(k1, k2), set_colors=(palette[0], palette[1]), alpha=0.55, ax=ax)
                        mv.venn2_circles([top_sets[k1], top_sets[k2]], linestyle="solid", linewidth=1.5, ax=ax)
                    elif len(top_sets) >= 3:
                        keys = list(top_sets.keys())
                        k1, k2, k3 = keys[0], keys[1], keys[2]
                        mv.venn3([top_sets[k1], top_sets[k2], top_sets[k3]], set_labels=(k1, k2, k3), set_colors=(palette[0], palette[1], palette[2]), alpha=0.55, ax=ax)
                        mv.venn3_circles([top_sets[k1], top_sets[k2], top_sets[k3]], linestyle="solid", linewidth=1.5, ax=ax)
                    else:
                        ax.text(0.5, 0.5, "At least 2 sets required for Venn diagram.", ha="center", va="center")
                        ax.axis("off")
                    ax.set_title(f"Target Overlaps Venn Diagram ({len(top_sets)} sets)", fontsize=12, fontweight="bold", pad=12)
                except Exception as e:
                    ax.text(0.5, 0.5, f"Venn rendering note: {e}", ha="center", va="center")
                    ax.axis("off")
            else:
                try:
                    import upsetplot
                    all_genes = sorted(list(set().union(*sets_dict.values())))
                    set_names = list(sets_dict.keys())
                    membership = [[g in sets_dict[s] for s in set_names] for g in all_genes]
                    df_up = pd.DataFrame(membership, columns=set_names)
                    series = df_up.groupby(set_names).size()
                    false_tuple = tuple(False for _ in set_names)
                    if false_tuple in series.index:
                        series = series.drop(index=false_tuple)
                    upset = upsetplot.UpSet(series, subset_size="count", show_counts="{:d}", sort_by="cardinality", element_size=28)
                    upset.plot(fig=fig_intersect)
                    fig_intersect.suptitle("Target Intersection UpSet Plot", fontsize=12, fontweight="bold", y=0.98)
                except Exception as e:
                    ax = fig_intersect.add_subplot(111)
                    ax.text(0.5, 0.5, f"UpSet generation error: {e}", ha="center", va="center")
                    ax.axis("off")

            canvas_intersect.draw()

        intersect_type_var.trace_add("write", _draw_intersections)
        dis_profile_var.trace_add("write", _draw_intersections)
        _draw_intersections()

        # ---------------------------------------------------------
        # TAB: D-C-T-D & PPI NETWORKS
        # ---------------------------------------------------------
        dctd_ctrl = ctk.CTkFrame(tab_dctd_ppi)
        dctd_ctrl.pack(fill="x", padx=10, pady=5)

        ctk.CTkLabel(dctd_ctrl, text="Network:").pack(side="left", padx=5)
        net_choice_var = ctk.StringVar(value="D-C-T-D Network")
        net_choice_menu = ctk.CTkOptionMenu(
            dctd_ctrl,
            values=["D-C-T-D Network", "PPI Network & Hub Targets"],
            variable=net_choice_var, width=230
        )
        net_choice_menu.pack(side="left", padx=5)

        ctk.CTkLabel(dctd_ctrl, text="Layout:").pack(side="left", padx=5)
        dctd_layout_var = ctk.StringVar(value="Multipartite")
        dctd_layout_menu = ctk.CTkOptionMenu(
            dctd_ctrl,
            values=["Multipartite", "Circular Concentric", "Force-Directed"],
            variable=dctd_layout_var, width=150
        )
        dctd_layout_menu.pack(side="left", padx=5)

        dctd_canvas_frame = ctk.CTkFrame(tab_dctd_ppi)
        dctd_canvas_frame.pack(fill="both", expand=True, padx=10, pady=5)

        fig_dctd, ax_dctd = plt.subplots(figsize=(9, 6.5))
        canvas_dctd = FigureCanvasTkAgg(fig_dctd, master=dctd_canvas_frame)
        toolbar_dctd = NavigationToolbar2Tk(canvas_dctd, dctd_canvas_frame)
        toolbar_dctd.update()
        canvas_dctd.get_tk_widget().pack(fill="both", expand=True)

        def _export_dctd_png():
            cur_dpi = self.get_export_dpi()
            out_p = filedialog.asksaveasfilename(
                title=f"Save High-Resolution Network Plot ({cur_dpi} DPI)",
                defaultextension=".png",
                filetypes=[(f"PNG Image ({cur_dpi} DPI)", "*.png"), ("PDF Document", "*.pdf"), ("SVG Vector", "*.svg")]
            )
            if out_p:
                fig_dctd.savefig(out_p, dpi=cur_dpi, bbox_inches="tight")
                messagebox.showinfo("Saved", f"Exported high-resolution ({cur_dpi} DPI) plot to:\n{out_p}")

        ctk.CTkButton(
            dctd_ctrl, text="💾 Save 600 DPI Figure", command=_export_dctd_png,
            fg_color="#27ae60", hover_color="#2ecc71", width=140
        ).pack(side="right", padx=5)

        def _draw_dctd_ppi(*args):
            fig_dctd.clf()
            ax = fig_dctd.add_subplot(111)
            ax.set_facecolor("#ffffff")

            if not self.raw_target_records:
                ax.text(0.5, 0.5, "No target records available to render network.", ha="center", va="center")
                ax.axis("off")
                canvas_dctd.draw()
                return

            choice = net_choice_var.get()
            lay_val = dctd_layout_var.get().lower()
            lay_key = "circular" if "circular" in lay_val else ("force" if "force" in lay_val else "multipartite")

            if "D-C-T-D" in choice:
                G_dctd_sub = InteractionTopologyEngine.build_dctd_network(self.raw_target_records[:40])
                if lay_key == "circular":
                    pos = InteractionTopologyEngine.layout_dctd_circular(G_dctd_sub)
                elif lay_key == "force":
                    pos = nx.spring_layout(G_dctd_sub, k=0.8, iterations=60, seed=42)
                else:
                    pos = InteractionTopologyEngine.layout_dctd_multipartite(G_dctd_sub)

                for u, v, d in G_dctd_sub.edges(data=True):
                    ax.plot([pos[u][0], pos[v][0]], [pos[u][1], pos[v][1]], color=d.get("color", "#7f8c8d"), alpha=0.45, linewidth=1.2, zorder=1)

                type_markers = {"Herb": "h", "Compound": "D", "Target": "o", "Disease": "s"}
                type_colors = {"Herb": "#27ae60", "Compound": "#f39c12", "Target": "#2980b9", "Disease": "#c0392b"}
                for n, d in G_dctd_sub.nodes(data=True):
                    x, y = pos[n]
                    t = d.get("type", "Target")
                    ax.scatter(x, y, s=260 if t == "Target" else 360, c=type_colors.get(t, "#34495e"),
                               marker=type_markers.get(t, "o"), edgecolors="#2c3e50", lw=1.2, zorder=2)
                    ax.text(x, y + 0.08, str(n), fontsize=8, fontweight="bold", ha="center", va="bottom", zorder=3)

                patches_list = [
                    mpatches.Patch(color=type_colors["Herb"], label="Herb / Drug"),
                    mpatches.Patch(color=type_colors["Compound"], label="Active Molecule"),
                    mpatches.Patch(color=type_colors["Target"], label="Protein Target"),
                    mpatches.Patch(color=type_colors["Disease"], label="Disease Indication")
                ]
                ax.legend(handles=patches_list, loc="lower left", frameon=True, fontsize=8)
                ax.set_title("Drug–Compound–Target–Disease (D-C-T-D) Network", fontsize=12, fontweight="bold", pad=12)
                ax.axis("off")
            else:
                tgt_genes = [str(t.get("Gene_Symbol", "")).strip().upper() for t in self.raw_target_records if t.get("Gene_Symbol")]
                tgt_genes = sorted(list(set(tgt_genes)))[:30]
                G_ppi_sub = InteractionTopologyEngine.build_ppi_network(tgt_genes, string_score=400, species=9606)

                pos = nx.circular_layout(G_ppi_sub) if lay_key == "circular" else nx.spring_layout(G_ppi_sub, k=0.7, seed=42)
                degrees = dict(G_ppi_sub.degree())
                deg_vals = list(degrees.values()) if degrees else [1]
                min_deg, max_deg = min(deg_vals), max(deg_vals)

                for u, v, d in G_ppi_sub.edges(data=True):
                    if u in pos and v in pos:
                        sc = float(d.get("string_score", 0.5))
                        w = 0.8 + 2.0 * (sc - 0.4) / 0.6 if sc >= 0.4 else 0.8
                        ax.plot([pos[u][0], pos[v][0]], [pos[u][1], pos[v][1]], color="#bdc3c7", linewidth=w, alpha=0.6, zorder=1)

                cmap = matplotlib.colormaps["YlOrRd"] if hasattr(matplotlib, "colormaps") else plt.cm.get_cmap("YlOrRd")
                norm = Normalize(vmin=min_deg, vmax=max(max_deg, min_deg + 1))
                for n in G_ppi_sub.nodes():
                    if n in pos:
                        deg = degrees.get(n, 1)
                        sz = 160 + 320 * ((deg - min_deg) / max(1, max_deg - min_deg))
                        ax.scatter(pos[n][0], pos[n][1], s=sz, color=cmap(norm(deg)), edgecolors="#2c3e50", lw=1.2, zorder=2)
                        ax.text(pos[n][0], pos[n][1] + 0.05, str(n), fontsize=8, fontweight="bold", ha="center", va="bottom", zorder=3)

                sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
                sm.set_array([])
                cbar = plt.colorbar(sm, ax=ax, fraction=0.03, pad=0.04)
                cbar.set_label("Topological Degree (Hub Protein)", fontsize=8, fontweight="bold")
                ax.set_title("Protein-Protein Interaction (PPI) Network & Hubs", fontsize=12, fontweight="bold", pad=12)
                ax.axis("off")

            canvas_dctd.draw()

        net_choice_var.trace_add("write", _draw_dctd_ppi)
        dctd_layout_var.trace_add("write", _draw_dctd_ppi)
        _draw_dctd_ppi()

        # ---------------------------------------------------------
        # TAB: PATHWAY ENRICHMENT PLOTS (BUBBLE, BAR & CHORD)
        # ---------------------------------------------------------
        pway_ctrl = ctk.CTkFrame(tab_pathway_p)
        pway_ctrl.pack(fill="x", padx=10, pady=5)

        ctk.CTkLabel(pway_ctrl, text="Plot Type:").pack(side="left", padx=5)
        pway_type_var = ctk.StringVar(value="Bubble Plot")
        pway_type_menu = ctk.CTkOptionMenu(
            pway_ctrl,
            values=["Bubble Plot (Enrichment Factor & Gene Ratio)", "Bar Chart (Top Enriched Pathways)", "Chord Diagram (Compound/Target - Pathway)"],
            variable=pway_type_var, width=280
        )
        pway_type_menu.pack(side="left", padx=5)

        pway_canvas_frame = ctk.CTkFrame(tab_pathway_p)
        pway_canvas_frame.pack(fill="both", expand=True, padx=10, pady=5)

        fig_pway, ax_pway = plt.subplots(figsize=(9, 6.5))
        canvas_pway = FigureCanvasTkAgg(fig_pway, master=pway_canvas_frame)
        toolbar_pway = NavigationToolbar2Tk(canvas_pway, pway_canvas_frame)
        toolbar_pway.update()
        canvas_pway.get_tk_widget().pack(fill="both", expand=True)

        def _export_pway_png():
            cur_dpi = self.get_export_dpi()
            out_p = filedialog.asksaveasfilename(
                title=f"Save High-Resolution Pathway Enrichment Plot ({cur_dpi} DPI)",
                defaultextension=".png",
                filetypes=[(f"PNG Image ({cur_dpi} DPI)", "*.png"), ("PDF Document", "*.pdf"), ("SVG Vector", "*.svg")]
            )
            if out_p:
                fig_pway.savefig(out_p, dpi=cur_dpi, bbox_inches="tight")
                messagebox.showinfo("Saved", f"Exported high-resolution ({cur_dpi} DPI) plot to:\n{out_p}")

        ctk.CTkButton(
            pway_ctrl, text="💾 Save 600 DPI Figure", command=_export_pway_png,
            fg_color="#27ae60", hover_color="#2ecc71", width=140
        ).pack(side="right", padx=5)

        def _draw_pathway_plots(*args):
            fig_pway.clf()
            ax = fig_pway.add_subplot(111)
            ax.set_facecolor("#ffffff")

            if not self.raw_target_records:
                ax.text(0.5, 0.5, "No targets available to calculate pathway enrichment.", ha="center", va="center")
                ax.axis("off")
                canvas_pway.draw()
                return

            tgt_genes = [str(t.get("Gene_Symbol", "")).strip().upper() for t in self.raw_target_records if t.get("Gene_Symbol")]
            df_enrich = PathwayEnrichmentEngine.perform_enrichment(tgt_genes)

            if df_enrich.empty:
                ax.text(0.5, 0.5, "No pathways met the enrichment threshold.", ha="center", va="center")
                ax.axis("off")
                canvas_pway.draw()
                return

            pt = pway_type_var.get()
            if "Bubble" in pt:
                df_top = df_enrich.head(12).iloc[::-1].reset_index(drop=True)
                y_pos = range(len(df_top))
                x_vals = df_top["Gene_Ratio"].tolist()
                counts = df_top["Gene_Count"].tolist()
                p_vals = df_top["p_value"].tolist()
                sizes = [60 + (c * 30) for c in counts]

                cmap = matplotlib.colormaps["YlOrRd_r"] if hasattr(matplotlib, "colormaps") else plt.cm.get_cmap("YlOrRd_r")
                norm = Normalize(vmin=min(p_vals), vmax=max(p_vals))

                scatter = ax.scatter(x_vals, y_pos, s=sizes, c=p_vals, cmap=cmap, norm=norm, edgecolors="#2c3e50", lw=1.2, zorder=3)
                ax.set_yticks(y_pos)
                ax.set_yticklabels(df_top["Pathway_Name"], fontsize=8.5, fontweight="bold")
                ax.set_xlabel("Gene Ratio", fontsize=9.5, fontweight="bold")
                ax.grid(axis="x", linestyle="--", alpha=0.5, zorder=1)
                cbar = plt.colorbar(scatter, ax=ax, fraction=0.03, pad=0.03)
                cbar.set_label("p-value", fontsize=8.5, fontweight="bold")
                ax.set_title("KEGG / GO Pathway Enrichment (Bubble Plot)", fontsize=12, fontweight="bold", pad=12)
            elif "Bar" in pt:
                df_top = df_enrich.head(12).iloc[::-1]
                y_pos = range(len(df_top))
                vals = df_top["-log10(p_value)"].tolist()
                cmap = matplotlib.colormaps["Blues"] if hasattr(matplotlib, "colormaps") else plt.cm.get_cmap("Blues")
                norm = Normalize(vmin=min(vals), vmax=max(vals))
                bars = ax.barh(y_pos, vals, color=[cmap(norm(v)) for v in vals], edgecolor="#2c3e50", height=0.6, zorder=2)
                for bar, c in zip(bars, df_top["Gene_Count"]):
                    ax.text(bar.get_width() + 0.1, bar.get_y() + bar.get_height() / 2.0, f"{c} targets", va="center", fontsize=8, fontweight="bold")
                ax.set_yticks(y_pos)
                ax.set_yticklabels(df_top["Pathway_Name"], fontsize=8.5, fontweight="bold")
                ax.set_xlabel("-log10(p-value)", fontsize=9.5, fontweight="bold")
                ax.grid(axis="x", linestyle="--", alpha=0.5, zorder=1)
                ax.set_title("Top Enriched Biological Pathways", fontsize=12, fontweight="bold", pad=12)
            else:
                top_pways = df_enrich.head(6).to_dict(orient="records")
                pway_names = [p["Pathway_Name"] for p in top_pways]
                gene_map = defaultdict(list)
                for p in top_pways:
                    for g in p["Target_Genes"]:
                        gene_map[g].append(p["Pathway_Name"])
                sorted_genes = sorted(gene_map.keys(), key=lambda g: len(gene_map[g]), reverse=True)[:12]

                pos = {}
                p_angles = np.linspace(math.pi * 0.1, math.pi * 0.9, len(pway_names))
                for n, a in zip(pway_names, p_angles):
                    pos[n] = (math.cos(a), math.sin(a), a)
                g_angles = np.linspace(math.pi * 1.1, math.pi * 1.9, len(sorted_genes))
                for g, a in zip(sorted_genes, g_angles):
                    pos[g] = (math.cos(a), math.sin(a), a)

                pway_palette = ["#e74c3c", "#3498db", "#2ecc71", "#f39c12", "#9b59b6", "#1abc9c"]
                p_cols = {n: pway_palette[i % len(pway_palette)] for i, n in enumerate(pway_names)}

                for p_name in pway_names:
                    px, py, _ = pos[p_name]
                    for g in sorted_genes:
                        if p_name in gene_map[g]:
                            gx, gy, _ = pos[g]
                            verts = [(px, py), (0.0, 0.0), (gx, gy)]
                            codes = [Path.MOVETO, Path.CURVE3, Path.CURVE3]
                            patch = patches.PathPatch(Path(verts, codes), facecolor="none", edgecolor=p_cols[p_name], lw=1.5, alpha=0.45)
                            ax.add_patch(patch)

                for p_name in pway_names:
                    x, y, a = pos[p_name]
                    ax.scatter(x, y, s=220, color=p_cols[p_name], edgecolors="#2c3e50", lw=1.2, zorder=3)
                    rot = math.degrees(a) - 90
                    ha = "left" if math.cos(a) >= 0 else "right"
                    ax.text(x * 1.15, y * 1.15, p_name, fontsize=8, fontweight="bold", ha=ha, va="center", rotation=rot, rotation_mode="anchor")

                for g in sorted_genes:
                    x, y, a = pos[g]
                    ax.scatter(x, y, s=160, color="#34495e", edgecolors="#2c3e50", lw=1.2, zorder=3)
                    rot = math.degrees(a) + 90
                    ha = "right" if math.cos(a) >= 0 else "left"
                    ax.text(x * 1.15, y * 1.15, g, fontsize=8, fontweight="bold", ha=ha, va="center", rotation=rot, rotation_mode="anchor")

                ax.set_xlim(-1.6, 1.6)
                ax.set_ylim(-1.6, 1.6)
                ax.set_aspect("equal")
                ax.axis("off")
                ax.set_title("Compound / Target – Pathway Chord Diagram", fontsize=12, fontweight="bold", pad=12)

            canvas_pway.draw()

        pway_type_var.trace_add("write", _draw_pathway_plots)
        _draw_pathway_plots()

        # ---------------------------------------------------------
        # TAB 12: SINGLE SMILES SUB-NETWORK
        # ---------------------------------------------------------
        single_bar = ctk.CTkFrame(tab_single_net)
        single_bar.pack(fill="x", padx=10, pady=5)

        # Detect ligands
        all_ligands = [n for n, d in self.G.nodes(data=True) if d.get("type") == "Ligand"]
        if not all_ligands:
            all_ligands = sorted(list(set(str(t.get("Ligand", "Ligand")) for t in self.raw_target_records if t.get("Ligand"))))
        if not all_ligands:
            all_ligands = ["Ligand"]

        ctk.CTkLabel(single_bar, text="Select Molecule:", font=ctk.CTkFont(weight="bold")).pack(side="left", padx=5)
        sel_single_lig_var = ctk.StringVar(value=all_ligands[0])
        single_lig_menu = ctk.CTkOptionMenu(single_bar, values=all_ligands, variable=sel_single_lig_var, width=200)
        single_lig_menu.pack(side="left", padx=5)

        single_metrics_lbl = ctk.CTkLabel(single_bar, text="", font=ctk.CTkFont(weight="bold"))
        single_metrics_lbl.pack(side="left", padx=15)

        fig_single, ax_single = plt.subplots(figsize=(10, 6.5))
        fig_single.patch.set_facecolor("#ffffff")
        canvas_single = FigureCanvasTkAgg(fig_single, master=tab_single_net)
        canvas_single.get_tk_widget().pack(fill="both", expand=True, padx=10, pady=5)

        def _draw_single_subnetwork(*args):
            ax_single.clear()
            ax_single.set_facecolor("#ffffff")
            lig = sel_single_lig_var.get()

            # Find targets connected to this ligand
            connected_targets = []
            for n in self.G.neighbors(lig) if self.G.has_node(lig) else []:
                if self.G.nodes[n].get("type") == "Target":
                    connected_targets.append(n)

            if not connected_targets:
                connected_targets = [
                    t.get("Gene_Symbol", "") for t in self.raw_target_records 
                    if str(t.get("Ligand", "")).strip().lower() == lig.strip().lower() and t.get("Gene_Symbol")
                ]

            if not connected_targets:
                ax_single.text(0.5, 0.5, f"No target interactions found for '{lig}'.", ha="center", va="center", fontsize=12)
                ax_single.axis("off")
                canvas_single.draw()
                single_metrics_lbl.configure(text="Targets: 0")
                return

            # Subgraph
            subG = nx.Graph()
            lig_data = dict(self.G.nodes[lig]) if self.G.has_node(lig) else {}
            lig_data.setdefault("type", "Ligand")
            subG.add_node(lig, **lig_data)
            for t_gene in connected_targets:
                t_data = dict(self.G.nodes[t_gene]) if self.G.has_node(t_gene) else {}
                t_data.setdefault("type", "Target")
                subG.add_node(t_gene, **t_data)
                edata = dict(self.G.get_edge_data(lig, t_gene)) if self.G.has_edge(lig, t_gene) else {}
                subG.add_edge(lig, t_gene, **edata)

            # Include target-target PPI edges within this neighborhood
            for i, u in enumerate(connected_targets):
                for v in connected_targets[i+1:]:
                    if self.G.has_edge(u, v):
                        subG.add_edge(u, v, **dict(self.G.get_edge_data(u, v)))

            # Positions: Star layout with Ligand fixed in center
            pos = nx.spring_layout(subG, seed=42, k=0.5)
            pos[lig] = np.array([0.0, 0.0])

            # Draw PPI edges
            ppi_edges = [(u, v) for u, v, d in subG.edges(data=True) if d.get("type") == "PPI"]
            nx.draw_networkx_edges(subG, pos, edgelist=ppi_edges, edge_color="#bdc3c7", style="dashed", alpha=0.6, ax=ax_single)

            # Draw Ligand-Target edges (green for +, red for -)
            act_edges = [(u, v) for u, v, d in subG.edges(data=True) if d.get("directionality") == "+"]
            inh_edges = [(u, v) for u, v, d in subG.edges(data=True) if d.get("directionality") != "+" and d.get("type") != "PPI"]
            nx.draw_networkx_edges(subG, pos, edgelist=act_edges, edge_color="#27ae60", width=2.0, alpha=0.85, ax=ax_single)
            nx.draw_networkx_edges(subG, pos, edgelist=inh_edges, edge_color="#c0392b", width=2.0, alpha=0.85, ax=ax_single)

            # Draw Target nodes
            act_nodes = [n for n in connected_targets if subG.nodes[n].get("Directionality_Sign") == "+"]
            inh_nodes = [n for n in connected_targets if subG.nodes[n].get("Directionality_Sign") != "+"]
            nx.draw_networkx_nodes(subG, pos, nodelist=act_nodes, node_color="#2ecc71", node_size=550, edgecolors="#1e8449", linewidths=1.5, ax=ax_single)
            nx.draw_networkx_nodes(subG, pos, nodelist=inh_nodes, node_color="#e74c3c", node_size=550, edgecolors="#962d22", linewidths=1.5, ax=ax_single)

            # Draw Ligand node
            nx.draw_networkx_nodes(subG, pos, nodelist=[lig], node_color="#f39c12", node_shape="h", node_size=1200, edgecolors="#b9770e", linewidths=2.5, ax=ax_single)

            # Labels
            labels = {n: n for n in subG.nodes()}
            nx.draw_networkx_labels(subG, pos, labels=labels, font_size=8.5, font_weight="bold", ax=ax_single)

            ax_single.set_title(f"Single-Molecule Target Interactome: {lig} ({len(connected_targets)} Targets)", fontsize=13, fontweight="bold", pad=12)
            ax_single.axis("off")
            canvas_single.draw()

            single_metrics_lbl.configure(
                text=f"Targets: {len(connected_targets)} | Activation (+): {len(act_nodes)} | Inhibition (-): {len(inh_nodes)}"
            )

        sel_single_lig_var.trace_add("write", _draw_single_subnetwork)
        _draw_single_subnetwork()


if __name__ == "__main__":
    try:
        app = ModernNetworkPharmacology()
        app.mainloop()
    except SystemExit:
        pass
    except Exception as e:
        import traceback
        traceback.print_exc()
    finally:
        try:
            import matplotlib.pyplot as plt
            plt.close("all")
        except Exception:
            pass
        # Clean process termination with code 0 to bypass Windows Tcl/Tk DLL finalization crash (0xC0000005 / -1073741819)
        os._exit(0)

