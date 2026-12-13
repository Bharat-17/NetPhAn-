"""
========================================================================================
NetPhAn: Network Pharmacology Predictor (PyScripter Desktop GUI Edition)
========================================================================================
A full-featured, high-performance Graphical User Interface (GUI) designed specifically
to run seamlessly inside PyScripter IDE on Windows without crashing, freezing, or
conflicting with PyScripter's Python engine.

Features:
1. Native Tkinter/TTK UI with modern styling (No heavy third-party GUI library conflicts).
2. Clean IDE lifecycle management:
   - Graceful window closure (root.destroy() without sys.exit() engine termination).
   - Safe interactive re-execution support.
   - Thread-safe background worker execution (GUI never freezes during long API queries).
3. Chemical Structure Preview:
   - Live 2D chemical structure rendering via RDKit & PIL.
   - Instant SMILES validation and physicochemical descriptor calculation.
   - Preset library of validated benchmark compounds (Aspirin, Quercetin, Curcumin, etc.).
4. Comprehensive Reverse Screening & Target Prediction:
   - Multi-Species Support: Homo sapiens, Mus musculus, Rattus norvegicus.
   - Functional Efficacy Directionality: Agonist (+) vs Antagonist (-).
   - Fast Local Chemogenomics Knowledgebase + optional Online ChEMBL / SwissTarget.
   - Live STRING DB Protein-Protein Interaction (PPI) network expansion.
5. In-Silico ADMET & Lipinski Rule of 5:
   - Molecular Weight, LogP, TPSA, HBD, HBA, Rotatable Bonds, Lipinski Compliance Verdict.
6. Interactive Visualizations embedded in Tkinter:
   - Embedded Matplotlib interactome network viewer (Spring, Circular, Kamada-Kawai).
   - Node coloring mapped to Functional Directionality (Green=Act, Red=Inh) or Target Class.
   - Target Family distribution bar chart & Directionality donut chart.
   - One-click launch for 3D physics-driven web visualizer (Vis.js / Pyvis HTML).
7. Quality & Confidence Gatekeeper Audit:
   - Signal-to-Noise Ratio (SNR), Hub target ranking, and confidence metrics.
8. Data Export Suite:
   - Multi-sheet Excel workbook (.xlsx), CSV tables, and interactive HTML network graphs.

Authors: Dr. Rahul D. Jawarkar & Bharat Gopalrao Somkuwar
Platform: NetPhAn AI Network Pharmacology Predictor
========================================================================================
"""

import os
import sys
import time
import queue
import threading
import webbrowser
import warnings
from datetime import datetime
from typing import Dict, List, Optional, Tuple, Any

# -----------------------------------------------------------------------------
# 1. ENVIRONMENT & PATH INITIALIZATION FOR PYSCRIPTER
# -----------------------------------------------------------------------------
# PyScripter may run from different working directories; resolve root reliably.
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if os.path.exists(os.path.join(SCRIPT_DIR, "network_pharma")):
    PROJECT_ROOT = SCRIPT_DIR
elif os.path.exists(os.path.join(os.path.dirname(SCRIPT_DIR), "network_pharma")):
    PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
else:
    PROJECT_ROOT = SCRIPT_DIR

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

try:
    os.chdir(PROJECT_ROOT)
except Exception:
    pass

# Ensure UTF-8 console output for Windows terminal / PyScripter
if sys.stdout and hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

# Suppress harmless warnings in PyScripter interactive output
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# -----------------------------------------------------------------------------
# 2. GUI & SCIENTIFIC LIBRARIES
# -----------------------------------------------------------------------------
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from tkinter.scrolledtext import ScrolledText

# Matplotlib setup for Tkinter embedding
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

import pandas as pd
import numpy as np
import networkx as nx

# RDKit and PIL
from rdkit import Chem
from rdkit.Chem import Descriptors, Lipinski, Draw
from PIL import Image, ImageTk

# NetPhAn Core Modules
try:
    from network_pharma.pipeline import NetworkPharmacologyPipeline
    from target_prediction_engine import (
        ADMETCalculator,
        SimilarityPrincipleEngine,
        ProteinFamilyClassifier,
        ProbabilityRanker,
        robust_mol_from_smiles,
        build_safe_report_filename,
        to_os_safe_path
    )
    from efficacy_classifier import EfficacyClassifierEngine
    from quality_gatekeeper import QualityConfidenceGatekeeper
    from biological_data_abstractor import BiologicalDataAbstractor
    from interactive_web_visualizer import InteractiveWebVisualizer
    from context_enrichment import DisGeNETClient, ContextEnrichmentEngine
    from string_db_api import StringDBPredictor
except ImportError as e:
    messagebox.showerror(
        "Import Error",
        f"Could not load NetPhAn core modules:\n{e}\n\n"
        f"Please verify that this script is in the NetPhAn project folder:\n{PROJECT_ROOT}"
    )
    raise

# -----------------------------------------------------------------------------
# 3. PRESET BENCHMARK COMPOUNDS
# -----------------------------------------------------------------------------
PRESET_COMPOUNDS = {
    "Aspirin (COX-1/2 Inhibitor)": (
        "Aspirin", "CC(=O)Oc1ccccc1C(=O)O", "Anti-inflammatory & Analgesic / COX inhibitor"
    ),
    "Quercetin (Multi-Kinase Modulator)": (
        "Quercetin", "O=C1C(O)=C(c2ccc(O)c(O)c2)Oc2cc(O)cc(O)c12", "Flavonoid antioxidant / Multi-kinase modulator"
    ),
    "Curcumin (Anti-Inflammatory)": (
        "Curcumin", "O=C(/C=C/c1ccc(O)c(OC)c1)CC(=O)/C=C/c1ccc(O)c(OC)c1", "Polyphenol / Anti-cancer & Anti-inflammatory"
    ),
    "Resveratrol (Sirtuin Activator)": (
        "Resveratrol", "Oc1ccc(/C=C/c2cc(O)cc(O)c2)cc1", "Sirtuin activator / Cardioprotective polyphenol"
    ),
    "Metformin (AMPK Activator)": (
        "Metformin", "CN(C)C(=N)NC(=N)N", "Antidiabetic biguanide / AMPK pathway activator"
    ),
    "Salbutamol (Beta-2 Agonist)": (
        "Salbutamol", "CC(C)(C)NCC(c1ccc(c(c1)CO)O)O", "Selective beta-2 adrenergic agonist / Bronchodilator"
    ),
    "Kaempferol (Flavonoid Antioxidant)": (
        "Kaempferol", "O=C1C(O)=C(c2ccc(O)cc2)Oc2cc(O)cc(O)c12", "Polyphenolic flavonol / Anti-oxidant"
    ),
    "Berberine (AMPK Modulator)": (
        "Berberine", "COc1ccc2c3c1OC(=O)c1ccccc1-c1nc4ccccc4n1-3", "Alkaloid / Lipid regulator & Antimicrobial"
    ),
    "Ibuprofen (NSAID)": (
        "Ibuprofen", "CC(C)Cc1ccc(cc1)C(C)C(=O)O", "Non-steroidal anti-inflammatory / COX inhibitor"
    ),
    "Acetaminophen (Analgesic)": (
        "Acetaminophen", "CC(=O)Nc1ccc(O)cc1", "Analgesic & Antipyretic / Central COX-3 modulator"
    ),
    "Atorvastatin (HMG-CoA Inhibitor)": (
        "Atorvastatin", "CC(C)c1c(C(=O)Nc2ccccc2)c(-c2ccccc2)c(-c2ccc(F)cc2)n1CC[C@@H](O)C[C@@H](O)CC(=O)O", "Statin / HMG-CoA reductase inhibitor"
    ),
    "Custom Molecule (User Input)": (
        "CustomCompound", "", "Custom user-provided SMILES string"
    )
}

# -----------------------------------------------------------------------------
# 4. MAIN APPLICATION CLASS
# -----------------------------------------------------------------------------
class NetPhAnPyScripterGUI:
    """
    Tkinter/TTK GUI Application optimized for PyScripter execution.
    """

    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("NetPhAn: Network Pharmacology Predictor — PyScripter Edition")
        self.root.geometry("1340x860")
        self.root.minsize(1050, 700)

        # PyScripter window close handler
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)

        # Threading state
        self.is_running = False
        self.worker_thread: Optional[threading.Thread] = None
        self.log_queue = queue.Queue()

        # Data results state
        self.current_pipeline_result = None
        self.current_targets_df: pd.DataFrame = pd.DataFrame()
        self.current_props: dict = {}
        self.current_graph: Optional[nx.Graph] = None
        self.current_meta_nodes: list = []
        self.current_audit: dict = {}
        self.current_html_path: Optional[str] = None
        self.current_excel_path: Optional[str] = None

        # RDKit image reference (prevent garbage collection in Tk)
        self.mol_preview_photo: Optional[ImageTk.PhotoImage] = None

        # Matplotlib figures
        self.fig_network: Optional[Figure] = None
        self.canvas_network: Optional[FigureCanvasTkAgg] = None
        self.fig_charts: Optional[Figure] = None
        self.canvas_charts: Optional[FigureCanvasTkAgg] = None

        # Apply clean styling
        self._setup_styles()

        # Build UI layout
        self._build_header()
        self._build_top_toolbar()
        self._build_main_panels()
        self._build_status_bar()

        # Start periodic log queue consumer
        self._poll_log_queue()

        # Initialize with default preset
        self._on_preset_selected(None)

    # -------------------------------------------------------------------------
    # STYLING & PALETTE
    # -------------------------------------------------------------------------
    def _setup_styles(self):
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except Exception:
            pass

        # Color Palette
        self.COLOR_BG = "#f4f6f9"
        self.COLOR_CARD = "#ffffff"
        self.COLOR_PRIMARY = "#1e3d59"       # Deep Navy
        self.COLOR_SECONDARY = "#17b978"     # Emerald Green
        self.COLOR_ACCENT = "#2980b9"        # Sapphire Blue
        self.COLOR_TEXT = "#2c3e50"
        self.COLOR_MUTED = "#7f8c8d"
        self.COLOR_ACT = "#27ae60"           # Green for Activation (+)
        self.COLOR_INH = "#c0392b"           # Red for Inhibition (-)

        self.root.configure(bg=self.COLOR_BG)

        style.configure("TFrame", background=self.COLOR_BG)
        style.configure("Card.TFrame", background=self.COLOR_CARD, relief="ridge", borderwidth=1)
        style.configure("Header.TFrame", background=self.COLOR_PRIMARY)

        style.configure("TLabel", background=self.COLOR_BG, foreground=self.COLOR_TEXT, font=("Segoe UI", 9))
        style.configure("Card.TLabel", background=self.COLOR_CARD, foreground=self.COLOR_TEXT, font=("Segoe UI", 9))
        style.configure("CardTitle.TLabel", background=self.COLOR_CARD, foreground=self.COLOR_PRIMARY, font=("Segoe UI", 10, "bold"))
        style.configure("HeaderTitle.TLabel", background=self.COLOR_PRIMARY, foreground="#ffffff", font=("Segoe UI", 13, "bold"))
        style.configure("HeaderSub.TLabel", background=self.COLOR_PRIMARY, foreground="#dcdde1", font=("Segoe UI", 9))

        style.configure("Primary.TButton", font=("Segoe UI", 9, "bold"), foreground="#ffffff", background=self.COLOR_ACCENT)
        style.map("Primary.TButton", background=[("active", "#1f618d"), ("disabled", "#bdc3c7")])

        style.configure("Success.TButton", font=("Segoe UI", 9, "bold"), foreground="#ffffff", background=self.COLOR_ACT)
        style.map("Success.TButton", background=[("active", "#1e8449"), ("disabled", "#bdc3c7")])

        style.configure("Action.TButton", font=("Segoe UI", 9), foreground=self.COLOR_TEXT)

        style.configure("Treeview", font=("Segoe UI", 9), rowheight=24)
        style.configure("Treeview.Heading", font=("Segoe UI", 9, "bold"))

    # -------------------------------------------------------------------------
    # HEADER SECTION
    # -------------------------------------------------------------------------
    def _build_header(self):
        header_frame = ttk.Frame(self.root, style="Header.TFrame", padding=(15, 8))
        header_frame.pack(fill=tk.X, side=tk.TOP)

        title_lbl = ttk.Label(
            header_frame,
            text="🧬 NetPhAn: Network Pharmacology Predictor — PyScripter Edition",
            style="HeaderTitle.TLabel"
        )
        title_lbl.pack(anchor=tk.W)

        sub_lbl = ttk.Label(
            header_frame,
            text="AI-Driven Reverse Screening  |  Agonist vs Antagonist Directionality  |  STRING PPI Networks  |  ADMET Lipinski Profiling",
            style="HeaderSub.TLabel"
        )
        sub_lbl.pack(anchor=tk.W, pady=(2, 0))

    # -------------------------------------------------------------------------
    # TOP ACTION TOOLBAR
    # -------------------------------------------------------------------------
    def _build_top_toolbar(self):
        tb = ttk.Frame(self.root, padding=(10, 6))
        tb.pack(fill=tk.X, side=tk.TOP)

        self.btn_run = ttk.Button(tb, text="▶ Run Analysis", style="Success.TButton", command=self.on_run_analysis)
        self.btn_run.pack(side=tk.LEFT, padx=(0, 6))

        self.btn_admet = ttk.Button(tb, text="🧪 Quick ADMET", style="Action.TButton", command=self.on_quick_admet)
        self.btn_admet.pack(side=tk.LEFT, padx=3)

        self.btn_web_view = ttk.Button(tb, text="🌐 3D Physics Web Visualizer", style="Action.TButton", command=self.on_open_web_viewer)
        self.btn_web_view.pack(side=tk.LEFT, padx=3)

        self.btn_excel = ttk.Button(tb, text="📊 Export Multi-Sheet Excel", style="Action.TButton", command=self.on_export_excel)
        self.btn_excel.pack(side=tk.LEFT, padx=3)

        self.btn_csv = ttk.Button(tb, text="📁 Export CSVs", style="Action.TButton", command=self.on_export_csv)
        self.btn_csv.pack(side=tk.LEFT, padx=3)

        self.btn_stop = ttk.Button(tb, text="⏹ Stop", style="Action.TButton", state=tk.DISABLED, command=self.on_stop_worker)
        self.btn_stop.pack(side=tk.LEFT, padx=3)

        # Right-aligned utility buttons
        btn_results_dir = ttk.Button(tb, text="📂 Open Output Folder", style="Action.TButton", command=self.on_open_output_folder)
        btn_results_dir.pack(side=tk.RIGHT, padx=3)

        btn_clear = ttk.Button(tb, text="🧹 Clear Results", style="Action.TButton", command=self.on_clear_results)
        btn_clear.pack(side=tk.RIGHT, padx=3)

    # -------------------------------------------------------------------------
    # MAIN WORKSPACE PANELS
    # -------------------------------------------------------------------------
    def _build_main_panels(self):
        main_paned = ttk.PanedWindow(self.root, orient=tk.HORIZONTAL)
        main_paned.pack(fill=tk.BOTH, expand=True, padx=8, pady=4)

        # LEFT PANEL: Inputs & Parameters
        left_container = ttk.Frame(main_paned, width=390)
        left_paned_frame = self._build_left_panel(left_container)
        main_paned.add(left_container, weight=0)

        # RIGHT PANEL: Results Notebook
        right_container = ttk.Frame(main_paned)
        self._build_right_notebook(right_container)
        main_paned.add(right_container, weight=1)

    # -------------------------------------------------------------------------
    # LEFT PANEL: INPUTS & SETTINGS
    # -------------------------------------------------------------------------
    def _build_left_panel(self, parent: ttk.Frame):
        # Notebook for Single vs Batch
        input_nb = ttk.Notebook(parent)
        input_nb.pack(fill=tk.BOTH, expand=True)

        tab_single = ttk.Frame(input_nb, padding=8)
        tab_batch = ttk.Frame(input_nb, padding=8)

        input_nb.add(tab_single, text="🔬 Single Compound")
        input_nb.add(tab_batch, text="📁 Batch File")

        # --- TAB SINGLE ---
        lbl_preset = ttk.Label(tab_single, text="Preset Benchmark Compounds:", font=("Segoe UI", 9, "bold"))
        lbl_preset.pack(anchor=tk.W, pady=(2, 2))

        self.combo_presets = ttk.Combobox(tab_single, values=list(PRESET_COMPOUNDS.keys()), state="readonly")
        self.combo_presets.current(0)
        self.combo_presets.pack(fill=tk.X, pady=(0, 6))
        self.combo_presets.bind("<<ComboboxSelected>>", self._on_preset_selected)

        lbl_name = ttk.Label(tab_single, text="Ligand Name:")
        lbl_name.pack(anchor=tk.W)
        self.var_ligand_name = tk.StringVar(value="Aspirin")
        entry_name = ttk.Entry(tab_single, textvariable=self.var_ligand_name)
        entry_name.pack(fill=tk.X, pady=(0, 6))

        lbl_smi = ttk.Label(tab_single, text="SMILES String:")
        lbl_smi.pack(anchor=tk.W)
        self.var_smiles = tk.StringVar(value="CC(=O)Oc1ccccc1C(=O)O")
        entry_smi = ttk.Entry(tab_single, textvariable=self.var_smiles)
        entry_smi.pack(fill=tk.X, pady=(0, 4))
        self.var_smiles.trace_add("write", lambda *args: self._on_smiles_change())

        # Validation status label
        self.lbl_smi_status = ttk.Label(tab_single, text="✓ Valid RDKit SMILES", foreground=self.COLOR_ACT, font=("Segoe UI", 8, "italic"))
        self.lbl_smi_status.pack(anchor=tk.W, pady=(0, 4))

        # 2D Structure Preview Card
        lbl_preview_title = ttk.Label(tab_single, text="2D Chemical Structure:", font=("Segoe UI", 9, "bold"))
        lbl_preview_title.pack(anchor=tk.W, pady=(4, 2))

        self.card_struct = ttk.Frame(tab_single, style="Card.TFrame", padding=4)
        self.card_struct.pack(fill=tk.X, pady=(0, 8))
        self.lbl_struct_img = ttk.Label(self.card_struct, background="#ffffff", anchor="center")
        self.lbl_struct_img.pack(fill=tk.BOTH, expand=True)

        # --- PARAMETERS & SETTINGS (Shared in single tab) ---
        card_params = ttk.LabelFrame(tab_single, text=" Analysis Parameters ", padding=8)
        card_params.pack(fill=tk.X, pady=(4, 6))

        # Organism
        row_org = ttk.Frame(card_params)
        row_org.pack(fill=tk.X, pady=2)
        ttk.Label(row_org, text="Organism:").pack(side=tk.LEFT)
        self.var_species = tk.StringVar(value="Homo sapiens (Human)")
        self.combo_species = ttk.Combobox(
            row_org,
            textvariable=self.var_species,
            values=["Homo sapiens (Human)", "Mus musculus (Mouse)", "Rattus norvegicus (Rat)"],
            state="readonly",
            width=22
        )
        self.combo_species.pack(side=tk.RIGHT)

        # Min Probability
        row_prob = ttk.Frame(card_params)
        row_prob.pack(fill=tk.X, pady=2)
        ttk.Label(row_prob, text="Min Probability:").pack(side=tk.LEFT)
        self.var_min_prob = tk.DoubleVar(value=0.60)
        self.lbl_prob_val = ttk.Label(row_prob, text="0.60", width=4)
        self.lbl_prob_val.pack(side=tk.RIGHT)
        scale_prob = ttk.Scale(
            row_prob, from_=0.40, to=0.95, variable=self.var_min_prob,
            command=lambda v: self.lbl_prob_val.configure(text=f"{float(v):.2f}")
        )
        scale_prob.pack(side=tk.RIGHT, fill=tk.X, expand=True, padx=4)

        # STRING PPI Score
        row_ppi = ttk.Frame(card_params)
        row_ppi.pack(fill=tk.X, pady=2)
        ttk.Label(row_ppi, text="STRING PPI Min:").pack(side=tk.LEFT)
        self.var_min_string = tk.IntVar(value=700)
        self.lbl_string_val = ttk.Label(row_ppi, text="700", width=4)
        self.lbl_string_val.pack(side=tk.RIGHT)
        scale_string = ttk.Scale(
            row_ppi, from_=400, to=900, variable=self.var_min_string,
            command=lambda v: self.lbl_string_val.configure(text=f"{int(float(v))}")
        )
        scale_string.pack(side=tk.RIGHT, fill=tk.X, expand=True, padx=4)

        # AI Model Selection
        row_ai = ttk.Frame(card_params)
        row_ai.pack(fill=tk.X, pady=2)
        ttk.Label(row_ai, text="AI Embeddings:").pack(side=tk.LEFT)
        self.var_ai_model = tk.StringVar(value="None / Fast")
        self.combo_ai = ttk.Combobox(
            row_ai,
            textvariable=self.var_ai_model,
            values=["None / Fast", "ChemBERTa (384-D Transformer)", "MolecularGNN (256-D Graph)"],
            state="readonly",
            width=22
        )
        self.combo_ai.pack(side=tk.RIGHT)

        # Toggles
        self.var_enable_efficacy = tk.BooleanVar(value=True)
        chk_eff = ttk.Checkbutton(card_params, text="Functional Directionality (Agonist [+] / Antagonist [-])", variable=self.var_enable_efficacy)
        chk_eff.pack(anchor=tk.W, pady=2)

        self.var_enable_string = tk.BooleanVar(value=True)
        chk_str = ttk.Checkbutton(card_params, text="STRING PPI Network Expansion", variable=self.var_enable_string)
        chk_str.pack(anchor=tk.W, pady=2)

        self.var_enable_gatekeeper = tk.BooleanVar(value=True)
        chk_gate = ttk.Checkbutton(card_params, text="Quality Gatekeeper Noise Elimination", variable=self.var_enable_gatekeeper)
        chk_gate.pack(anchor=tk.W, pady=2)

        self.var_enable_chembl = tk.BooleanVar(value=False)
        chk_chembl = ttk.Checkbutton(card_params, text="Online ChEMBL API Bioactivity (Slower)", variable=self.var_enable_chembl)
        chk_chembl.pack(anchor=tk.W, pady=2)

        # --- TAB BATCH ---
        lbl_batch_info = ttk.Label(tab_batch, text="Batch Analysis of Compounds:", font=("Segoe UI", 9, "bold"))
        lbl_batch_info.pack(anchor=tk.W, pady=(2, 4))

        lbl_desc = ttk.Label(
            tab_batch,
            text="Load an Excel (.xlsx), CSV (.csv), or SDF (.sdf) file containing compound names and SMILES.",
            wraplength=340
        )
        lbl_desc.pack(anchor=tk.W, pady=(0, 6))

        row_bfile = ttk.Frame(tab_batch)
        row_bfile.pack(fill=tk.X, pady=4)
        self.var_batch_path = tk.StringVar(value="")
        entry_bfile = ttk.Entry(row_bfile, textvariable=self.var_batch_path)
        entry_bfile.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
        btn_browse = ttk.Button(row_bfile, text="Browse...", width=9, command=self.on_browse_batch_file)
        btn_browse.pack(side=tk.RIGHT)

        self.lbl_batch_summary = ttk.Label(tab_batch, text="No file loaded.", foreground=self.COLOR_MUTED)
        self.lbl_batch_summary.pack(anchor=tk.W, pady=4)

        btn_run_batch = ttk.Button(tab_batch, text="▶ Run Batch Pipeline", style="Primary.TButton", command=self.on_run_batch)
        btn_run_batch.pack(fill=tk.X, pady=(6, 4))

        # Initial structure render
        self._update_structure_preview(self.var_smiles.get())

    # -------------------------------------------------------------------------
    # RIGHT PANEL: RESULTS NOTEBOOK
    # -------------------------------------------------------------------------
    def _build_right_notebook(self, parent: ttk.Frame):
        self.nb_results = ttk.Notebook(parent)
        self.nb_results.pack(fill=tk.BOTH, expand=True)

        # Tabs
        self.tab_targets = ttk.Frame(self.nb_results, padding=6)
        self.tab_admet = ttk.Frame(self.nb_results, padding=6)
        self.tab_network = ttk.Frame(self.nb_results, padding=6)
        self.tab_charts = ttk.Frame(self.nb_results, padding=6)
        self.tab_audit = ttk.Frame(self.nb_results, padding=6)
        self.tab_logs = ttk.Frame(self.nb_results, padding=6)

        self.nb_results.add(self.tab_targets, text="🎯 Predicted Targets")
        self.nb_results.add(self.tab_admet, text="💊 ADMET & Lipinski")
        self.nb_results.add(self.tab_network, text="🕸️ Interactive Network")
        self.nb_results.add(self.tab_charts, text="📊 Classes & Directionality")
        self.nb_results.add(self.tab_audit, text="🛡️ Gatekeeper Audit")
        self.nb_results.add(self.tab_logs, text="📜 Execution Log")

        self._build_tab_targets()
        self._build_tab_admet()
        self._build_tab_network()
        self._build_tab_charts()
        self._build_tab_audit()
        self._build_tab_logs()

    # -------------------------------------------------------------------------
    # TAB 1: PREDICTED TARGETS
    # -------------------------------------------------------------------------
    def _build_tab_targets(self):
        # Top summary and filter bar
        top_bar = ttk.Frame(self.tab_targets)
        top_bar.pack(fill=tk.X, pady=(0, 6))

        self.lbl_target_summary = ttk.Label(
            top_bar,
            text="Targets Found: 0  |  Activators (+): 0  |  Inhibitors (-): 0",
            font=("Segoe UI", 9, "bold")
        )
        self.lbl_target_summary.pack(side=tk.LEFT)

        # Search box
        ttk.Label(top_bar, text="Filter / Search:").pack(side=tk.RIGHT, padx=(8, 4))
        self.var_target_search = tk.StringVar()
        entry_search = ttk.Entry(top_bar, textvariable=self.var_target_search, width=18)
        entry_search.pack(side=tk.RIGHT)
        self.var_target_search.trace_add("write", lambda *args: self._filter_targets_tree())

        # Treeview
        tree_frame = ttk.Frame(self.tab_targets)
        tree_frame.pack(fill=tk.BOTH, expand=True)

        columns = (
            "Rank", "Ligand", "Gene_Symbol", "Protein_Name",
            "Target_Class", "Probability_Score", "Directionality",
            "Efficacy_Score", "Associated_Disease"
        )
        self.tree_targets = ttk.Treeview(tree_frame, columns=columns, show="headings", selectmode="browse")

        col_widths = {
            "Rank": 45,
            "Ligand": 100,
            "Gene_Symbol": 90,
            "Protein_Name": 210,
            "Target_Class": 130,
            "Probability_Score": 85,
            "Directionality": 110,
            "Efficacy_Score": 85,
            "Associated_Disease": 180
        }

        for col in columns:
            self.tree_targets.heading(col, text=col.replace("_", " "), command=lambda c=col: self._sort_targets_column(c, False))
            self.tree_targets.column(col, width=col_widths.get(col, 100), anchor=tk.W)

        # Scrollbars
        vsb = ttk.Scrollbar(tree_frame, orient=tk.VERTICAL, command=self.tree_targets.yview)
        hsb = ttk.Scrollbar(tree_frame, orient=tk.HORIZONTAL, command=self.tree_targets.xview)
        self.tree_targets.configure(yscrollcommand=vsb.set, xscrollcommand=hsb.set)

        self.tree_targets.grid(row=0, column=0, sticky="nsew")
        vsb.grid(row=0, column=1, sticky="ns")
        hsb.grid(row=1, column=0, sticky="ew")

        tree_frame.grid_rowconfigure(0, weight=1)
        tree_frame.grid_columnconfigure(0, weight=1)

        # Color tags
        self.tree_targets.tag_configure("act", foreground=self.COLOR_ACT)
        self.tree_targets.tag_configure("inh", foreground=self.COLOR_INH)

        # Double click to view details
        self.tree_targets.bind("<Double-1>", self._on_target_double_click)

    # -------------------------------------------------------------------------
    # TAB 2: ADMET & LIPINSKI
    # -------------------------------------------------------------------------
    def _build_tab_admet(self):
        banner_frame = ttk.Frame(self.tab_admet, style="Card.TFrame", padding=10)
        banner_frame.pack(fill=tk.X, pady=(0, 10))

        self.lbl_admet_verdict = ttk.Label(
            banner_frame,
            text="Lipinski Rule of 5: Not yet analyzed",
            font=("Segoe UI", 11, "bold"),
            foreground=self.COLOR_PRIMARY
        )
        self.lbl_admet_verdict.pack(anchor=tk.W)

        self.lbl_admet_details = ttk.Label(
            banner_frame,
            text="Run analysis or click 'Quick ADMET' to evaluate druglikeness.",
            foreground=self.COLOR_MUTED
        )
        self.lbl_admet_details.pack(anchor=tk.W, pady=(2, 0))

        # Properties Table
        table_frame = ttk.Frame(self.tab_admet)
        table_frame.pack(fill=tk.BOTH, expand=True)

        cols = ("Descriptor", "Value", "Lipinski_Threshold", "Status")
        self.tree_admet = ttk.Treeview(table_frame, columns=cols, show="headings", height=12)

        self.tree_admet.heading("Descriptor", text="Molecular Descriptor")
        self.tree_admet.heading("Value", text="Calculated Value")
        self.tree_admet.heading("Lipinski_Threshold", text="Lipinski Rule of 5 Limit")
        self.tree_admet.heading("Status", text="Compliance")

        self.tree_admet.column("Descriptor", width=240, anchor=tk.W)
        self.tree_admet.column("Value", width=140, anchor=tk.CENTER)
        self.tree_admet.column("Lipinski_Threshold", width=180, anchor=tk.CENTER)
        self.tree_admet.column("Status", width=140, anchor=tk.CENTER)

        self.tree_admet.tag_configure("pass", foreground=self.COLOR_ACT)
        self.tree_admet.tag_configure("fail", foreground=self.COLOR_INH)

        self.tree_admet.pack(fill=tk.BOTH, expand=True)

    # -------------------------------------------------------------------------
    # TAB 3: INTERACTIVE NETWORK
    # -------------------------------------------------------------------------
    def _build_tab_network(self):
        ctrl_frame = ttk.Frame(self.tab_network)
        ctrl_frame.pack(fill=tk.X, pady=(0, 6))

        ttk.Label(ctrl_frame, text="Layout:").pack(side=tk.LEFT, padx=(0, 4))
        self.var_layout = tk.StringVar(value="Spring (Force-Directed)")
        combo_layout = ttk.Combobox(
            ctrl_frame,
            textvariable=self.var_layout,
            values=["Spring (Force-Directed)", "Circular", "Kamada-Kawai", "Shell", "Spectral"],
            state="readonly",
            width=22
        )
        combo_layout.pack(side=tk.LEFT, padx=(0, 10))
        combo_layout.bind("<<ComboboxSelected>>", lambda e: self._draw_network_graph())

        ttk.Label(ctrl_frame, text="Color Nodes By:").pack(side=tk.LEFT, padx=(0, 4))
        self.var_node_color = tk.StringVar(value="Directionality (+ / -)")
        combo_color = ttk.Combobox(
            ctrl_frame,
            textvariable=self.var_node_color,
            values=["Directionality (+ / -)", "Target Class", "Degree Centrality"],
            state="readonly",
            width=20
        )
        combo_color.pack(side=tk.LEFT, padx=(0, 10))
        combo_color.bind("<<ComboboxSelected>>", lambda e: self._draw_network_graph())

        self.var_show_ppi = tk.BooleanVar(value=True)
        chk_ppi = ttk.Checkbutton(ctrl_frame, text="Show PPI Edges", variable=self.var_show_ppi, command=self._draw_network_graph)
        chk_ppi.pack(side=tk.LEFT, padx=(0, 10))

        btn_redraw = ttk.Button(ctrl_frame, text="🔄 Redraw", style="Action.TButton", command=self._draw_network_graph)
        btn_redraw.pack(side=tk.LEFT, padx=(0, 6))

        btn_open_html = ttk.Button(ctrl_frame, text="🌐 Open 3D HTML", style="Primary.TButton", command=self.on_open_web_viewer)
        btn_open_html.pack(side=tk.RIGHT)

        # Matplotlib Canvas Container
        self.net_canvas_container = ttk.Frame(self.tab_network)
        self.net_canvas_container.pack(fill=tk.BOTH, expand=True)

        self.fig_network = Figure(figsize=(8, 6), dpi=96, facecolor="#ffffff")
        self.ax_network = self.fig_network.add_subplot(111)
        self.ax_network.axis("off")
        self.ax_network.text(0.5, 0.5, "No network data generated yet.\nRun an analysis to visualize interactome.", ha="center", va="center", color="#7f8c8d", fontsize=11)

        self.canvas_network = FigureCanvasTkAgg(self.fig_network, master=self.net_canvas_container)
        self.canvas_network.draw()
        self.canvas_network.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        # Toolbar
        self.toolbar_net = NavigationToolbar2Tk(self.canvas_network, self.net_canvas_container)
        self.toolbar_net.update()

    # -------------------------------------------------------------------------
    # TAB 4: CHARTS & DISTRIBUTIONS
    # -------------------------------------------------------------------------
    def _build_tab_charts(self):
        self.charts_container = ttk.Frame(self.tab_charts)
        self.charts_container.pack(fill=tk.BOTH, expand=True)

        self.fig_charts = Figure(figsize=(9, 5), dpi=96, facecolor="#ffffff")
        self.ax_classes = self.fig_charts.add_subplot(121)
        self.ax_direction = self.fig_charts.add_subplot(122)

        self.fig_charts.tight_layout(pad=3.0)
        self.canvas_charts = FigureCanvasTkAgg(self.fig_charts, master=self.charts_container)
        self.canvas_charts.draw()
        self.canvas_charts.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        self._draw_placeholder_charts()

    # -------------------------------------------------------------------------
    # TAB 5: GATEKEEPER & AUDIT
    # -------------------------------------------------------------------------
    def _build_tab_audit(self):
        card_gate = ttk.Frame(self.tab_audit, style="Card.TFrame", padding=12)
        card_gate.pack(fill=tk.X, pady=(0, 10))

        self.lbl_gate_status = ttk.Label(
            card_gate,
            text="Gatekeeper Audit: Awaiting Analysis",
            font=("Segoe UI", 11, "bold"),
            foreground=self.COLOR_PRIMARY
        )
        self.lbl_gate_status.pack(anchor=tk.W)

        self.lbl_gate_metrics = ttk.Label(
            card_gate,
            text="Quality Score: N/A  |  Signal-to-Noise Ratio (SNR): N/A  |  Isolates Removed: N/A",
            foreground=self.COLOR_MUTED
        )
        self.lbl_gate_metrics.pack(anchor=tk.W, pady=(4, 0))

        # Hub targets section
        lbl_hubs_title = ttk.Label(self.tab_audit, text="Key Hub Targets (Top Centrality):", font=("Segoe UI", 10, "bold"))
        lbl_hubs_title.pack(anchor=tk.W, pady=(6, 4))

        hub_frame = ttk.Frame(self.tab_audit)
        hub_frame.pack(fill=tk.BOTH, expand=True)

        h_cols = ("Rank", "Gene_Symbol", "Protein_Name", "Degree", "Betweenness", "Closeness", "Pharmacological_Role")
        self.tree_hubs = ttk.Treeview(hub_frame, columns=h_cols, show="headings", height=8)

        for col in h_cols:
            self.tree_hubs.heading(col, text=col.replace("_", " "))
            self.tree_hubs.column(col, width=120, anchor=tk.W)
        self.tree_hubs.column("Rank", width=50, anchor=tk.CENTER)
        self.tree_hubs.column("Degree", width=70, anchor=tk.CENTER)
        self.tree_hubs.column("Betweenness", width=95, anchor=tk.CENTER)
        self.tree_hubs.column("Closeness", width=85, anchor=tk.CENTER)

        self.tree_hubs.pack(fill=tk.BOTH, expand=True)

    # -------------------------------------------------------------------------
    # TAB 6: EXECUTION LOGS
    # -------------------------------------------------------------------------
    def _build_tab_logs(self):
        top_log_bar = ttk.Frame(self.tab_logs)
        top_log_bar.pack(fill=tk.X, pady=(0, 6))

        btn_copy_log = ttk.Button(top_log_bar, text="📋 Copy Log", style="Action.TButton", command=self.on_copy_log)
        btn_copy_log.pack(side=tk.LEFT, padx=(0, 6))

        btn_clear_log = ttk.Button(top_log_bar, text="🧹 Clear Log", style="Action.TButton", command=self.on_clear_log)
        btn_clear_log.pack(side=tk.LEFT)

        self.txt_log = ScrolledText(self.tab_logs, wrap=tk.WORD, font=("Consolas", 9), bg="#1e1e1e", fg="#d4d4d4")
        self.txt_log.pack(fill=tk.BOTH, expand=True)

        # Log color tags
        self.txt_log.tag_config("info", foreground="#9cdcfe")
        self.txt_log.tag_config("success", foreground="#4ec9b0")
        self.txt_log.tag_config("warn", foreground="#ce9178")
        self.txt_log.tag_config("error", foreground="#f44747")
        self.txt_log.tag_config("timestamp", foreground="#6a9955")

        self.log("NetPhAn PyScripter GUI initialized successfully.", "info")
        self.log(f"Project directory: {PROJECT_ROOT}", "info")

    # -------------------------------------------------------------------------
    # BOTTOM STATUS BAR
    # -------------------------------------------------------------------------
    def _build_status_bar(self):
        status_frame = ttk.Frame(self.root, padding=(10, 4), style="Card.TFrame")
        status_frame.pack(fill=tk.X, side=tk.BOTTOM)

        self.lbl_status = ttk.Label(status_frame, text="Ready", style="Card.TLabel")
        self.lbl_status.pack(side=tk.LEFT)

        self.prog_bar = ttk.Progressbar(status_frame, orient=tk.HORIZONTAL, mode="determinate", length=220)
        self.prog_bar.pack(side=tk.RIGHT, padx=(6, 0))

    # -------------------------------------------------------------------------
    # LOGGING & QUEUE SYSTEM
    # -------------------------------------------------------------------------
    def log(self, message: str, level: str = "info"):
        """Thread-safe logging method."""
        timestamp = datetime.now().strftime("%H:%M:%S")
        self.log_queue.put((timestamp, message, level))

    def _poll_log_queue(self):
        try:
            while not self.log_queue.empty():
                timestamp, msg, level = self.log_queue.get_nowait()
                self.txt_log.insert(tk.END, f"[{timestamp}] ", "timestamp")
                self.txt_log.insert(tk.END, f"{msg}\n", level)
                self.txt_log.see(tk.END)
        except Exception:
            pass
        self.root.after(100, self._poll_log_queue)

    def on_copy_log(self):
        text = self.txt_log.get("1.0", tk.END)
        self.root.clipboard_clear()
        self.root.clipboard_append(text)
        messagebox.showinfo("Copied", "Log content copied to clipboard.")

    def on_clear_log(self):
        self.txt_log.delete("1.0", tk.END)

    # -------------------------------------------------------------------------
    # EVENT HANDLERS & PRESETS
    # -------------------------------------------------------------------------
    def _on_preset_selected(self, event):
        preset_key = self.combo_presets.get()
        if preset_key in PRESET_COMPOUNDS:
            name, smiles, desc = PRESET_COMPOUNDS[preset_key]
            if smiles:
                self.var_ligand_name.set(name)
                self.var_smiles.set(smiles)
                self.log(f"Selected Preset: {name} ({desc})", "info")

    def _on_smiles_change(self):
        smiles = self.var_smiles.get().strip()
        self._update_structure_preview(smiles)

    def _update_structure_preview(self, smiles: str):
        if not smiles:
            self.lbl_smi_status.configure(text="⚠ Empty SMILES", foreground=self.COLOR_MUTED)
            self.lbl_struct_img.configure(image="", text="[Enter a valid SMILES string]")
            return

        try:
            mol = robust_mol_from_smiles(smiles)
            if mol:
                self.lbl_smi_status.configure(text="✓ Valid RDKit SMILES", foreground=self.COLOR_ACT)
                img = Draw.MolToImage(mol, size=(300, 160), kekulize=True)
                self.mol_preview_photo = ImageTk.PhotoImage(img)
                self.lbl_struct_img.configure(image=self.mol_preview_photo, text="")
            else:
                self.lbl_smi_status.configure(text="✗ Invalid SMILES Syntax", foreground=self.COLOR_INH)
                self.lbl_struct_img.configure(image="", text="[Invalid Chemical Structure]")
        except Exception:
            self.lbl_smi_status.configure(text="✗ Parsing Error", foreground=self.COLOR_INH)
            self.lbl_struct_img.configure(image="", text="[Preview Unavailable]")

    # -------------------------------------------------------------------------
    # QUICK ADMET / LIPINSKI
    # -------------------------------------------------------------------------
    def on_quick_admet(self):
        smiles = self.var_smiles.get().strip()
        name = self.var_ligand_name.get().strip() or "Compound"

        if not smiles:
            messagebox.showwarning("Input Required", "Please enter a valid SMILES string.")
            return

        mol = robust_mol_from_smiles(smiles)
        if not mol:
            messagebox.showerror("Invalid SMILES", "The provided SMILES string is invalid.")
            return

        try:
            canonical_smi = Chem.MolToSmiles(mol, isomericSmiles=True)
        except Exception:
            canonical_smi = smiles

        self.log(f"Calculating Physicochemical & ADMET for: {name}...", "info")
        props = self._calc_admet_properties(mol, canonical_smi, name)
        self.current_props = props
        self._display_admet_properties(props)
        self.nb_results.select(self.tab_admet)
        self.log(f"ADMET calculation complete. Lipinski Pass: {props['Lipinski_Compliant']}", "success")

    def _calc_admet_properties(self, mol: Chem.Mol, smiles: str, name: str) -> dict:
        mw = round(Descriptors.MolWt(mol), 2)
        logp = round(Descriptors.MolLogP(mol), 2)
        tpsa = round(Descriptors.TPSA(mol), 2)
        hbd = Lipinski.NumHDonors(mol)
        hba = Lipinski.NumHAcceptors(mol)
        rotb = Lipinski.NumRotatableBonds(mol)
        aromatic_rings = Lipinski.NumAromaticRings(mol)
        formal_charge = Chem.GetFormalCharge(mol)
        formula = Chem.rdMolDescriptors.CalcMolFormula(mol)

        violations = 0
        if mw > 500: violations += 1
        if logp > 5: violations += 1
        if hbd > 5: violations += 1
        if hba > 10: violations += 1
        lipinski_pass = (violations <= 1)

        return {
            "Ligand_Name": name,
            "SMILES": smiles,
            "Formula": formula,
            "Molecular_Weight": mw,
            "LogP": logp,
            "TPSA": tpsa,
            "H_Bond_Donors": hbd,
            "H_Bond_Acceptors": hba,
            "Rotatable_Bonds": rotb,
            "Aromatic_Rings": aromatic_rings,
            "Formal_Charge": formal_charge,
            "Lipinski_Violations": violations,
            "Lipinski_Compliant": "Yes (Pass)" if lipinski_pass else "No (Fail)"
        }

    def _display_admet_properties(self, props: dict):
        is_pass = "Yes" in props.get("Lipinski_Compliant", "")
        status_color = self.COLOR_ACT if is_pass else self.COLOR_INH
        verdict_text = f"Lipinski Rule of 5: {'PASS (Drug-Like)' if is_pass else 'VIOLATION (Poor Oral Bioavailability)'}"
        self.lbl_admet_verdict.configure(text=verdict_text, foreground=status_color)

        detail_text = (
            f"Molecule: {props.get('Ligand_Name')} ({props.get('Formula')}) | "
            f"Violations: {props.get('Lipinski_Violations')} | "
            f"MW: {props.get('Molecular_Weight')} g/mol | LogP: {props.get('LogP')}"
        )
        self.lbl_admet_details.configure(text=detail_text)

        # Clear and populate table
        for item in self.tree_admet.get_children():
            self.tree_admet.delete(item)

        rows = [
            ("Molecular Formula", props.get("Formula"), "N/A", "INFO"),
            ("Molecular Weight (MW)", f"{props.get('Molecular_Weight')} g/mol", "≤ 500 Da", "PASS" if props.get('Molecular_Weight', 0) <= 500 else "FAIL"),
            ("Octanol-Water Partition (LogP)", str(props.get("LogP")), "≤ 5.0", "PASS" if props.get('LogP', 0) <= 5.0 else "FAIL"),
            ("Topological Polar Surface Area (TPSA)", f"{props.get('TPSA')} Å²", "≤ 140 Å²", "PASS" if props.get('TPSA', 0) <= 140 else "FAIL"),
            ("Hydrogen Bond Donors (HBD)", str(props.get("H_Bond_Donors")), "≤ 5", "PASS" if props.get('H_Bond_Donors', 0) <= 5 else "FAIL"),
            ("Hydrogen Bond Acceptors (HBA)", str(props.get("H_Bond_Acceptors")), "≤ 10", "PASS" if props.get('H_Bond_Acceptors', 0) <= 10 else "FAIL"),
            ("Rotatable Bonds", str(props.get("Rotatable_Bonds")), "≤ 10", "PASS" if props.get('Rotatable_Bonds', 0) <= 10 else "FAIL"),
            ("Aromatic Rings", str(props.get("Aromatic_Rings")), "Preferably 1–4", "PASS"),
            ("Formal Net Charge", str(props.get("Formal_Charge")), "0 to ±1", "PASS"),
            ("Total Lipinski Violations", str(props.get("Lipinski_Violations")), "≤ 1 allowed", "PASS" if is_pass else "FAIL"),
        ]

        for desc, val, lim, stat in rows:
            tag = "pass" if stat == "PASS" else ("fail" if stat == "FAIL" else "")
            self.tree_admet.insert("", tk.END, values=(desc, val, lim, stat), tags=(tag,))

    # -------------------------------------------------------------------------
    # PIPELINE EXECUTION (BACKGROUND THREAD)
    # -------------------------------------------------------------------------
    def on_run_analysis(self):
        """Starts single compound analysis on a worker thread."""
        if self.is_running:
            messagebox.showinfo("Busy", "An analysis is already currently running.")
            return

        smiles = self.var_smiles.get().strip()
        name = self.var_ligand_name.get().strip() or "Compound"

        if not smiles:
            messagebox.showwarning("Input Required", "Please enter or select a SMILES string.")
            return

        mol = robust_mol_from_smiles(smiles)
        if not mol:
            messagebox.showerror("Invalid SMILES", "The SMILES provided cannot be parsed by RDKit.")
            return

        try:
            canonical_smi = Chem.MolToSmiles(mol, isomericSmiles=True)
        except Exception:
            canonical_smi = smiles

        # Prepare parameters
        params = {
            "mode": "single",
            "smiles": canonical_smi,
            "ligand_name": name,
            "species": self.var_species.get(),
            "min_prob": self.var_min_prob.get(),
            "min_string": self.var_min_string.get(),
            "ai_model": self.var_ai_model.get(),
            "enable_efficacy": self.var_enable_efficacy.get(),
            "enable_string": self.var_enable_string.get(),
            "enable_gatekeeper": self.var_enable_gatekeeper.get(),
            "enable_chembl": self.var_enable_chembl.get()
        }

        self._start_worker(params)

    def on_browse_batch_file(self):
        path = filedialog.askopenfilename(
            title="Select Batch Chemical File",
            filetypes=[("Supported Files", "*.xlsx *.csv *.sdf"), ("Excel Files", "*.xlsx"), ("CSV Files", "*.csv"), ("SDF Files", "*.sdf")]
        )
        if path:
            self.var_batch_path.set(path)
            try:
                if path.endswith(".xlsx"):
                    df = pd.read_excel(path)
                elif path.endswith(".csv"):
                    df = pd.read_csv(path)
                else:
                    df = None
                if df is not None:
                    self.lbl_batch_summary.configure(text=f"Loaded: {os.path.basename(path)} ({len(df)} compounds)")
                    self.log(f"Batch file loaded: {path} with {len(df)} rows.", "info")
                else:
                    self.lbl_batch_summary.configure(text=f"Loaded: {os.path.basename(path)}")
            except Exception as e:
                self.lbl_batch_summary.configure(text=f"Error reading file: {e}")

    def on_run_batch(self):
        """Starts batch processing on a worker thread."""
        if self.is_running:
            messagebox.showinfo("Busy", "An analysis is already currently running.")
            return

        bpath = self.var_batch_path.get().strip()
        if not bpath or not os.path.exists(bpath):
            messagebox.showwarning("File Required", "Please select a valid batch file (.xlsx, .csv, or .sdf).")
            return

        params = {
            "mode": "batch",
            "file_path": bpath,
            "species": self.var_species.get(),
            "min_prob": self.var_min_prob.get(),
            "min_string": self.var_min_string.get(),
            "ai_model": self.var_ai_model.get(),
            "enable_efficacy": self.var_enable_efficacy.get(),
            "enable_string": self.var_enable_string.get(),
            "enable_gatekeeper": self.var_enable_gatekeeper.get(),
            "enable_chembl": self.var_enable_chembl.get()
        }

        self._start_worker(params)

    def _start_worker(self, params: dict):
        self.is_running = True
        self.btn_run.configure(state=tk.DISABLED)
        self.btn_stop.configure(state=tk.NORMAL)
        self.prog_bar.configure(mode="indeterminate")
        self.prog_bar.start(10)
        self.lbl_status.configure(text="Analysis in progress... please wait.")

        self.worker_thread = threading.Thread(target=self._worker_execute, args=(params,), daemon=True)
        self.worker_thread.start()

    def on_stop_worker(self):
        self.log("Stopping worker requested by user...", "warn")
        self.is_running = False
        self._finish_worker("Execution interrupted by user.")

    def _finish_worker(self, status_msg: str):
        self.is_running = False
        self.root.after(0, lambda: self._update_ui_finished(status_msg))

    def _update_ui_finished(self, status_msg: str):
        self.prog_bar.stop()
        self.prog_bar.configure(mode="determinate", value=100)
        self.btn_run.configure(state=tk.NORMAL)
        self.btn_stop.configure(state=tk.DISABLED)
        self.lbl_status.configure(text=status_msg)

    # -------------------------------------------------------------------------
    # BACKGROUND WORKER LOGIC
    # -------------------------------------------------------------------------
    def _worker_execute(self, params: dict):
        mode = params.get("mode", "single")
        species = params.get("species", "Homo sapiens (Human)")
        min_prob = params.get("min_prob", 0.60)
        min_string = params.get("min_string", 700)
        ai_model = params.get("ai_model", "None / Fast")
        enable_string = params.get("enable_string", True)
        enable_chembl = params.get("enable_chembl", False)

        out_dir = os.path.join(PROJECT_ROOT, "script_outputs")
        os.makedirs(out_dir, exist_ok=True)

        try:
            self.log("=" * 60, "info")
            self.log(f"▶ Initiating NetPhAn Pipeline [{mode.upper()} MODE]", "info")
            self.log(f"  Target Species: {species}", "info")
            self.log(f"  Min Probability Threshold: {min_prob:.2f}", "info")
            self.log(f"  STRING PPI Min Score: {min_string}", "info")
            self.log(f"  AI Embedding Engine: {ai_model}", "info")

            # Initialize Pipeline
            databases_config = {
                "pubchem": False,
                "chembl": enable_chembl,
                "swiss": False,
                "uniprot": False,
                "ncbi": False,
                "ensembl": False,
                "epmc": False,
                "string_db": enable_string,
                "disgenet": True,
                "drugbank": False
            }

            pipeline = NetworkPharmacologyPipeline(
                species=species,
                min_probability=min_prob,
                min_string_score=min_string,
                ai_model=ai_model,
                predict_efficacy=params.get("enable_efficacy", True),
                enable_quality_gatekeeper=params.get("enable_gatekeeper", True),
                databases=databases_config,
                verbose=False,
                logger=lambda msg: self.log(msg, "info")
            )

            if mode == "single":
                smiles = params["smiles"]
                name = params["ligand_name"]

                # ADMET calculation
                mol = robust_mol_from_smiles(smiles)
                try:
                    canonical_smi = Chem.MolToSmiles(mol, isomericSmiles=True)
                except Exception:
                    canonical_smi = smiles
                props = self._calc_admet_properties(mol, canonical_smi, name)
                self.current_props = props

                self.log(f"Screening targets for {name} ({canonical_smi})...", "info")
                t0 = time.time()
                result = pipeline.run(canonical_smi, ligand_name=name)
                elapsed = round(time.time() - t0, 2)
                self.log(f"Screening completed in {elapsed}s.", "success")

            else:
                bpath = params["file_path"]
                self.log(f"Running batch screening on: {bpath}...", "info")
                t0 = time.time()
                result = pipeline.run(bpath)
                elapsed = round(time.time() - t0, 2)
                self.log(f"Batch screening completed in {elapsed}s.", "success")
                props = {}

            # Save state
            self.current_pipeline_result = result
            self.current_targets_df = result.targets_df.copy()
            self.current_graph = result.to_networkx()
            self.current_meta_nodes = result.meta_nodes
            self.current_audit = result.quality_audit

            # Generate and export HTML visualization
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            raw_lig_name = params.get("ligand_name") or "Batch"
            html_fname = build_safe_report_filename(
                raw_lig_name, prefix="NetPhAn_Network_", suffix=f"_{timestamp}.html", parent_dir=out_dir
            )
            html_path = os.path.join(out_dir, html_fname)
            InteractiveWebVisualizer.generate_pyvis_network_html(
                self.current_graph,
                html_path,
                meta_nodes=self.current_meta_nodes,
                height="850px",
                layout_name="Prefuse Force-Directed (Spring Clustering)",
                physics_enabled=True
            )
            self.current_html_path = html_path
            self.log(f"Interactive 3D Network saved: {html_path}", "success")

            # Multi-sheet Excel
            excel_fname = build_safe_report_filename(
                raw_lig_name, prefix="NetPhAn_Results_", suffix=f"_{timestamp}.xlsx", parent_dir=out_dir
            )
            excel_path = os.path.join(out_dir, excel_fname)
            with pd.ExcelWriter(to_os_safe_path(excel_path), engine="openpyxl") as writer:
                if not result.targets_df.empty:
                    result.targets_df.to_excel(writer, sheet_name="Target_Predictions", index=False)
                if not result.efficacy_df.empty:
                    result.efficacy_df.to_excel(writer, sheet_name="Functional_Efficacy", index=False)
                if not result.admet_df.empty:
                    result.admet_df.to_excel(writer, sheet_name="ADMET_Druglikeness", index=False)
                if not result.topology_df.empty:
                    result.topology_df.to_excel(writer, sheet_name="Network_Topology", index=False)
                if not result.edges_df.empty:
                    result.edges_df.to_excel(writer, sheet_name="Network_Edges", index=False)
                if not result.audit_df.empty:
                    result.audit_df.to_excel(writer, sheet_name="Gatekeeper_Audit", index=False)
            self.current_excel_path = excel_path
            self.log(f"Excel report saved: {excel_path}", "success")

            # Also mirror all outputs to Platform_Results folder
            platform_dir = os.path.join(PROJECT_ROOT, "Platform_Results")
            os.makedirs(platform_dir, exist_ok=True)
            import shutil
            shutil.copy2(excel_path, os.path.join(platform_dir, "Network_Pharmacology_Results.xlsx"))
            shutil.copy2(html_path, os.path.join(platform_dir, "Interactive_Physics_Network.html"))
            if not result.targets_df.empty:
                result.targets_df.to_csv(os.path.join(platform_dir, "Target_Predictions_Ranked.csv"), index=False)
            if not result.edges_df.empty:
                result.edges_df.to_csv(os.path.join(platform_dir, "Network_Edges.csv"), index=False)
            if not result.admet_df.empty:
                result.admet_df.to_csv(os.path.join(platform_dir, "ADMET_Druglikeness.csv"), index=False)
            if not result.topology_df.empty:
                result.topology_df.to_csv(os.path.join(platform_dir, "Network_Topology_Metrics.csv"), index=False)
            self.log(f"All results mirrored to Platform_Results folder: {platform_dir}", "success")

            # Schedule UI update in main thread
            self.root.after(0, self._populate_all_results)
            self._finish_worker(f"Analysis completed successfully ({len(self.current_targets_df)} targets predicted).")

        except Exception as e:
            import traceback
            err_trace = traceback.format_exc()
            self.log(f"Error during analysis: {e}", "error")
            self.log(err_trace, "error")
            self._finish_worker(f"Error: {e}")

    # -------------------------------------------------------------------------
    # POPULATING RESULTS IN TKINTER GUI (MAIN THREAD)
    # -------------------------------------------------------------------------
    def _populate_all_results(self):
        """Dispatches data to all result tabs safely on the main thread."""
        targets_df = self.current_targets_df

        # 1. Targets Treeview
        self._populate_targets_tree(targets_df)

        # 2. ADMET
        if self.current_props:
            self._display_admet_properties(self.current_props)

        # 3. Network Graph
        self._draw_network_graph()

        # 4. Charts (Class & Directionality)
        self._draw_charts(targets_df)

        # 5. Gatekeeper & Hubs
        self._populate_audit_and_hubs()

        # Switch to Targets tab
        self.nb_results.select(self.tab_targets)

    def _populate_targets_tree(self, df: pd.DataFrame):
        for item in self.tree_targets.get_children():
            self.tree_targets.delete(item)

        if df.empty:
            self.lbl_target_summary.configure(text="Targets Found: 0  |  Activators (+): 0  |  Inhibitors (-): 0")
            return

        act_count = len(df[df.get("Directionality_Sign", "") == "+"]) if "Directionality_Sign" in df.columns else 0
        inh_count = len(df[df.get("Directionality_Sign", "") == "-"]) if "Directionality_Sign" in df.columns else 0
        self.lbl_target_summary.configure(
            text=f"Targets Found: {len(df)}  |  Activators (+): {act_count}  |  Inhibitors (-): {inh_count}"
        )

        for rank, (_, row) in enumerate(df.iterrows(), start=1):
            sign = str(row.get("Directionality_Sign", "-"))
            tag = "act" if sign == "+" else "inh"

            prob_val = row.get("Probability_Score", 0.0)
            try:
                prob_str = f"{float(prob_val):.4f}"
            except Exception:
                prob_str = str(prob_val)

            eff_val = row.get("Efficacy_Score", 0.0)
            try:
                eff_str = f"{float(eff_val):+.2f}"
            except Exception:
                eff_str = str(eff_val)

            vals = (
                rank,
                str(row.get("Ligand", self.var_ligand_name.get())),
                str(row.get("Gene_Symbol", "")),
                str(row.get("Protein_Name", "")),
                str(row.get("Target_Class", "Unclassified")),
                prob_str,
                str(row.get("Directionality", "Inhibition (-)")),
                eff_str,
                str(row.get("Associated_Disease", "Unspecified"))
            )
            self.tree_targets.insert("", tk.END, values=vals, tags=(tag,))

    def _filter_targets_tree(self):
        query = self.var_target_search.get().strip().lower()
        if self.current_targets_df.empty:
            return

        if not query:
            self._populate_targets_tree(self.current_targets_df)
            return

        df = self.current_targets_df
        mask = (
            df["Gene_Symbol"].astype(str).str.lower().str.contains(query, na=False) |
            df["Protein_Name"].astype(str).str.lower().str.contains(query, na=False) |
            df["Target_Class"].astype(str).str.lower().str.contains(query, na=False) |
            df["Directionality"].astype(str).str.lower().str.contains(query, na=False)
        )
        filtered = df[mask]
        self._populate_targets_tree(filtered)

    def _sort_targets_column(self, col: str, reverse: bool):
        if self.current_targets_df.empty:
            return
        try:
            if col in self.current_targets_df.columns:
                self.current_targets_df.sort_values(by=col, ascending=reverse, inplace=True)
                self._populate_targets_tree(self.current_targets_df)
                self.tree_targets.heading(col, command=lambda: self._sort_targets_column(col, not reverse))
        except Exception:
            pass

    def _on_target_double_click(self, event):
        item = self.tree_targets.selection()
        if not item:
            return
        vals = self.tree_targets.item(item[0], "values")
        if not vals:
            return

        gene = vals[2]
        pname = vals[3]
        tclass = vals[4]
        prob = vals[5]
        direction = vals[6]
        eff_score = vals[7]
        disease = vals[8]

        # Detailed target modal dialog
        dlg = tk.Toplevel(self.root)
        dlg.title(f"Target Details: {gene}")
        dlg.geometry("540x440")
        dlg.minsize(450, 350)
        dlg.transient(self.root)

        frame = ttk.Frame(dlg, padding=16)
        frame.pack(fill=tk.BOTH, expand=True)

        ttk.Label(frame, text=f"Target: {gene}", font=("Segoe UI", 12, "bold"), foreground=self.COLOR_PRIMARY).pack(anchor=tk.W)
        ttk.Label(frame, text=f"{pname}", font=("Segoe UI", 9, "italic"), foreground=self.COLOR_MUTED).pack(anchor=tk.W, pady=(0, 10))

        details = [
            ("Macromolecular Class:", tclass),
            ("Probability Score:", f"{prob}"),
            ("Functional Directionality:", direction),
            ("Efficacy Score:", f"{eff_score}"),
            ("Associated Disease:", disease),
        ]

        for k, v in details:
            row = ttk.Frame(frame)
            row.pack(fill=tk.X, pady=3)
            ttk.Label(row, text=k, font=("Segoe UI", 9, "bold"), width=22).pack(side=tk.LEFT)
            ttk.Label(row, text=str(v), font=("Segoe UI", 9)).pack(side=tk.LEFT)

        # Links frame
        links_box = ttk.LabelFrame(frame, text=" Database Quick Links ", padding=10)
        links_box.pack(fill=tk.X, pady=(15, 10))

        btn_row = ttk.Frame(links_box)
        btn_row.pack(fill=tk.X)

        ttk.Button(
            btn_row, text="UniProt",
            command=lambda: webbrowser.open(f"https://www.uniprot.org/uniprotkb?query={gene}")
        ).pack(side=tk.LEFT, padx=3)

        ttk.Button(
            btn_row, text="STRING DB",
            command=lambda: webbrowser.open(f"https://string-db.org/network/{gene}")
        ).pack(side=tk.LEFT, padx=3)

        ttk.Button(
            btn_row, text="NCBI Gene",
            command=lambda: webbrowser.open(f"https://www.ncbi.nlm.nih.gov/gene/?term={gene}")
        ).pack(side=tk.LEFT, padx=3)

        ttk.Button(
            btn_row, text="PubMed",
            command=lambda: webbrowser.open(f"https://pubmed.ncbi.nlm.nih.gov/?term={gene}+pharmacology")
        ).pack(side=tk.LEFT, padx=3)

        ttk.Button(frame, text="Close", command=dlg.destroy).pack(side=tk.BOTTOM, pady=(10, 0))

    # -------------------------------------------------------------------------
    # MATPLOTLIB NETWORK GRAPH EMBEDDING
    # -------------------------------------------------------------------------
    def _draw_network_graph(self):
        if not self.fig_network or not self.canvas_network:
            return

        self.ax_network.clear()
        self.ax_network.axis("off")

        G = self.current_graph
        if G is None or G.number_of_nodes() == 0:
            self.ax_network.text(
                0.5, 0.5, "No network data to display.",
                ha="center", va="center", color="#7f8c8d", fontsize=11
            )
            self.canvas_network.draw()
            return

        # Filter PPI if unchecked
        sub_G = G.copy()
        if not self.var_show_ppi.get():
            edges_to_remove = [(u, v) for u, v, d in sub_G.edges(data=True) if d.get("type") == "PPI"]
            sub_G.remove_edges_from(edges_to_remove)

        # Compute Layout
        layout_mode = self.var_layout.get()
        k_val = 1.0 / (np.sqrt(sub_G.number_of_nodes()) + 0.1)
        if "Spring" in layout_mode:
            pos = nx.spring_layout(sub_G, seed=42, k=k_val, iterations=50)
        elif "Circular" in layout_mode:
            pos = nx.circular_layout(sub_G)
        elif "Kamada" in layout_mode:
            try:
                pos = nx.kamada_kawai_layout(sub_G)
            except Exception:
                pos = nx.spring_layout(sub_G, seed=42)
        elif "Shell" in layout_mode:
            pos = nx.shell_layout(sub_G)
        elif "Spectral" in layout_mode:
            try:
                pos = nx.spectral_layout(sub_G)
            except Exception:
                pos = nx.spring_layout(sub_G, seed=42)
        else:
            pos = nx.spring_layout(sub_G, seed=42)

        # Separate Ligands and Targets
        ligands = [n for n, d in sub_G.nodes(data=True) if d.get("type") == "Ligand"]
        targets = [n for n, d in sub_G.nodes(data=True) if d.get("type") != "Ligand"]

        # Color mode
        color_mode = self.var_node_color.get()
        target_colors = []
        for t in targets:
            node_data = sub_G.nodes[t]
            if "Directionality" in color_mode:
                sign = node_data.get("Directionality_Sign", "-")
                target_colors.append(self.COLOR_ACT if sign == "+" else self.COLOR_INH)
            elif "Target Class" in color_mode:
                t_class = node_data.get("Target_Class", "Other")
                # Class color hash
                h = abs(hash(t_class)) % 10
                palette = ["#3498db", "#9b59b6", "#e67e22", "#1abc9c", "#34495e", "#f39c12", "#2ecc71", "#e74c3c", "#95a5a6", "#d35400"]
                target_colors.append(palette[h])
            elif "Degree" in color_mode:
                deg = sub_G.degree[t]
                target_colors.append("#e67e22" if deg > 4 else "#3498db")
            else:
                target_colors.append("#3498db")

        # Draw Edges
        ppi_edges = [(u, v) for u, v, d in sub_G.edges(data=True) if d.get("type") == "PPI"]
        lt_edges = [(u, v) for u, v, d in sub_G.edges(data=True) if d.get("type") != "PPI"]

        # PPI edges in dotted light gray
        if ppi_edges:
            nx.draw_networkx_edges(sub_G, pos, edgelist=ppi_edges, ax=self.ax_network, edge_color="#bdc3c7", style="dotted", alpha=0.6, width=1.0)

        # Ligand-Target edges
        lt_colors = []
        for u, v in lt_edges:
            e_data = sub_G.edges[u, v]
            sign = e_data.get("directionality", "-")
            lt_colors.append(self.COLOR_ACT if sign == "+" else self.COLOR_INH)

        if lt_edges:
            nx.draw_networkx_edges(sub_G, pos, edgelist=lt_edges, ax=self.ax_network, edge_color=lt_colors, width=1.8, alpha=0.85)

        # Draw Target Nodes
        if targets:
            nx.draw_networkx_nodes(
                sub_G, pos, nodelist=targets, ax=self.ax_network,
                node_color=target_colors, node_size=380, edgecolors="#ffffff", linewidths=1.2
            )

        # Draw Ligand Nodes
        if ligands:
            nx.draw_networkx_nodes(
                sub_G, pos, nodelist=ligands, ax=self.ax_network,
                node_color="#f39c12", node_shape="h", node_size=650, edgecolors="#2c3e50", linewidths=1.5
            )

        # Labels
        labels = {n: n for n in sub_G.nodes()}
        nx.draw_networkx_labels(sub_G, pos, labels=labels, ax=self.ax_network, font_size=8, font_family="sans-serif", font_weight="bold")

        stats_str = f"Nodes: {sub_G.number_of_nodes()} | Edges: {sub_G.number_of_edges()} (PPI: {len(ppi_edges)})"
        self.ax_network.set_title(f"Interactome Network Topology ({stats_str})", fontsize=10, pad=6, fontweight="bold", color=self.COLOR_PRIMARY)

        self.fig_network.tight_layout()
        self.canvas_network.draw()

    # -------------------------------------------------------------------------
    # MATPLOTLIB CHARTS EMBEDDING
    # -------------------------------------------------------------------------
    def _draw_placeholder_charts(self):
        self.ax_classes.clear()
        self.ax_direction.clear()
        self.ax_classes.axis("off")
        self.ax_direction.axis("off")

        self.ax_classes.text(0.5, 0.5, "Target Class breakdown will appear here.", ha="center", va="center", color="#7f8c8d")
        self.ax_direction.text(0.5, 0.5, "Agonist vs Antagonist breakdown will appear here.", ha="center", va="center", color="#7f8c8d")
        self.canvas_charts.draw()

    def _draw_charts(self, df: pd.DataFrame):
        if not self.fig_charts or not self.canvas_charts:
            return

        self.ax_classes.clear()
        self.ax_direction.clear()

        if df.empty or "Target_Class" not in df.columns:
            self._draw_placeholder_charts()
            return

        # 1. Target Classes Bar Chart
        class_counts = df["Target_Class"].value_counts().head(8)
        classes = class_counts.index.tolist()[::-1]
        counts = class_counts.values.tolist()[::-1]

        bars = self.ax_classes.barh(classes, counts, color="#2980b9", edgecolor="#1f618d", height=0.6)
        self.ax_classes.set_title("Top Target Macromolecular Classes", fontsize=10, fontweight="bold", color=self.COLOR_PRIMARY)
        self.ax_classes.set_xlabel("Number of Targets", fontsize=8)
        self.ax_classes.tick_params(axis="both", labelsize=8)

        for bar in bars:
            w = bar.get_width()
            self.ax_classes.text(w + 0.1, bar.get_y() + bar.get_height()/2, f"{int(w)}", va="center", ha="left", fontsize=8, color="#2c3e50")

        # 2. Directionality Donut Chart
        act_count = len(df[df.get("Directionality_Sign", "") == "+"]) if "Directionality_Sign" in df.columns else 0
        inh_count = len(df[df.get("Directionality_Sign", "") == "-"]) if "Directionality_Sign" in df.columns else 0

        if act_count + inh_count > 0:
            labels = [f"Activators (+)\n({act_count})", f"Inhibitors (-)\n({inh_count})"]
            sizes = [act_count, inh_count]
            colors = [self.COLOR_ACT, self.COLOR_INH]

            wedges, texts, autotexts = self.ax_direction.pie(
                sizes, labels=labels, autopct="%1.1f%%", startangle=90,
                colors=colors, textprops={"fontsize": 8},
                wedgeprops=dict(width=0.45, edgecolor="white", linewidth=2)
            )
            for at in autotexts:
                at.set_fontsize(8)
                at.set_color("white")
                at.set_weight("bold")
            self.ax_direction.set_title("Functional Directionality Distribution", fontsize=10, fontweight="bold", color=self.COLOR_PRIMARY)
        else:
            self.ax_direction.text(0.5, 0.5, "No directionality data available", ha="center", va="center", color="#7f8c8d")

        self.fig_charts.tight_layout(pad=2.5)
        self.canvas_charts.draw()

    # -------------------------------------------------------------------------
    # TAB 5: GATEKEEPER AUDIT & HUB TARGETS
    # -------------------------------------------------------------------------
    def _populate_audit_and_hubs(self):
        audit = self.current_audit
        status_text = audit.get("status_text", "Audit Completed")
        score = audit.get("quality_score", 0)
        snr = audit.get("signal_to_noise_ratio", 0.0)
        isolates = audit.get("isolates_removed", 0)

        self.lbl_gate_status.configure(text=f"Gatekeeper Audit: {status_text}")
        self.lbl_gate_metrics.configure(
            text=f"Quality Score: {score}/100  |  Signal-to-Noise Ratio (SNR): {snr}x  |  Isolates Removed: {isolates}"
        )

        for item in self.tree_hubs.get_children():
            self.tree_hubs.delete(item)

        G = self.current_graph
        if G is None or G.number_of_nodes() == 0:
            return

        targets_in_g = [n for n, d in G.nodes(data=True) if d.get("type") != "Ligand"]
        if not targets_in_g:
            return

        deg_centrality = nx.degree_centrality(G)
        bet_centrality = nx.betweenness_centrality(G) if G.number_of_nodes() < 500 else {}
        close_centrality = nx.closeness_centrality(G) if G.number_of_nodes() < 500 else {}

        ranked_hubs = sorted(targets_in_g, key=lambda n: deg_centrality.get(n, 0), reverse=True)[:15]

        for rank, gene in enumerate(ranked_hubs, start=1):
            ndata = G.nodes[gene]
            pname = ndata.get("Protein_Name", gene)
            deg = G.degree[gene]
            bet = f"{bet_centrality.get(gene, 0):.4f}"
            cls_v = f"{close_centrality.get(gene, 0):.4f}"
            role = f"Hub ({ndata.get('Directionality', '')})"
            self.tree_hubs.insert("", tk.END, values=(rank, gene, pname, deg, bet, cls_v, role))

    # -------------------------------------------------------------------------
    # EXPORT & UTILITY ACTIONS
    # -------------------------------------------------------------------------
    def on_open_web_viewer(self):
        if self.current_html_path and os.path.exists(self.current_html_path):
            webbrowser.open(f"file:///{os.path.abspath(self.current_html_path)}")
            self.log(f"Opened web visualizer in default browser: {self.current_html_path}", "info")
        else:
            messagebox.showinfo("Not Ready", "Please run an analysis first to generate the interactive web visualizer.")

    def on_export_excel(self):
        if self.current_targets_df.empty:
            messagebox.showinfo("No Data", "No prediction data available to export. Run an analysis first.")
            return

        save_path = filedialog.asksaveasfilename(
            title="Save Multi-Sheet Excel Workbook",
            defaultextension=".xlsx",
            filetypes=[("Excel Files", "*.xlsx")]
        )
        if save_path:
            try:
                with pd.ExcelWriter(save_path, engine="openpyxl") as writer:
                    self.current_targets_df.to_excel(writer, sheet_name="Target_Predictions", index=False)
                    if self.current_props:
                        pd.DataFrame([self.current_props]).to_excel(writer, sheet_name="ADMET_Physicochemical", index=False)
                    if self.current_graph:
                        edges = []
                        for u, v, d in self.current_graph.edges(data=True):
                            edges.append({
                                "Source": u, "Target": v, "Type": d.get("type", "interacts"),
                                "Weight": d.get("weight", 1.0), "Directionality": d.get("directionality", "")
                            })
                        pd.DataFrame(edges).to_excel(writer, sheet_name="Network_Edges", index=False)
                messagebox.showinfo("Export Successful", f"Excel report exported to:\n{save_path}")
                self.log(f"Exported Excel to: {save_path}", "success")
            except Exception as e:
                messagebox.showerror("Export Failed", f"Failed to save Excel file:\n{e}")

    def on_export_csv(self):
        if self.current_targets_df.empty:
            messagebox.showinfo("No Data", "No prediction data available to export. Run an analysis first.")
            return

        folder = filedialog.askdirectory(title="Select Folder to Export CSV Files")
        if folder:
            try:
                self.current_targets_df.to_csv(os.path.join(folder, "NetPhAn_Targets_Ranked.csv"), index=False)
                if self.current_props:
                    pd.DataFrame([self.current_props]).to_csv(os.path.join(folder, "NetPhAn_ADMET_Lipinski.csv"), index=False)
                if self.current_graph:
                    edges = []
                    for u, v, d in self.current_graph.edges(data=True):
                        edges.append({
                            "Source": u, "Target": v, "Type": d.get("type", "interacts"),
                            "Weight": d.get("weight", 1.0), "Directionality": d.get("directionality", "")
                        })
                    pd.DataFrame(edges).to_csv(os.path.join(folder, "NetPhAn_Network_Edges.csv"), index=False)
                messagebox.showinfo("Export Successful", f"CSVs saved to:\n{folder}")
                self.log(f"Exported CSVs to: {folder}", "success")
            except Exception as e:
                messagebox.showerror("Export Failed", f"Failed to save CSVs:\n{e}")

    def on_open_output_folder(self):
        platform_dir = os.path.join(PROJECT_ROOT, "Platform_Results")
        out_dir = platform_dir if os.path.exists(platform_dir) else os.path.join(PROJECT_ROOT, "script_outputs")
        os.makedirs(out_dir, exist_ok=True)
        try:
            if sys.platform == "win32":
                os.startfile(out_dir)
            else:
                webbrowser.open(f"file:///{out_dir}")
        except Exception:
            webbrowser.open(f"file:///{out_dir}")

    def on_clear_results(self):
        for item in self.tree_targets.get_children():
            self.tree_targets.delete(item)
        for item in self.tree_admet.get_children():
            self.tree_admet.delete(item)
        for item in self.tree_hubs.get_children():
            self.tree_hubs.delete(item)

        self.current_targets_df = pd.DataFrame()
        self.current_graph = None
        self.current_props = {}
        self.current_audit = {}

        self.ax_network.clear()
        self.ax_network.axis("off")
        self.ax_network.text(0.5, 0.5, "Results cleared.", ha="center", va="center", color="#7f8c8d")
        self.canvas_network.draw()

        self._draw_placeholder_charts()
        self.lbl_target_summary.configure(text="Targets Found: 0  |  Activators (+): 0  |  Inhibitors (-): 0")
        self.lbl_admet_verdict.configure(text="Lipinski Rule of 5: Not yet analyzed", foreground=self.COLOR_PRIMARY)
        self.lbl_admet_details.configure(text="Run analysis or click 'Quick ADMET' to evaluate druglikeness.")
        self.lbl_status.configure(text="Ready")
        self.log("Results cleared.", "info")

    # -------------------------------------------------------------------------
    # CLEAN SHUTDOWN FOR PYSCRIPTER
    # -------------------------------------------------------------------------
    def on_closing(self):
        """
        Cleans up resources without calling sys.exit(), allowing PyScripter's
        Python engine to remain active and healthy for repeated runs.
        """
        self.is_running = False
        try:
            plt.close("all")
        except Exception:
            pass
        try:
            self.root.quit()
        except Exception:
            pass
        try:
            self.root.destroy()
        except Exception:
            pass


# -----------------------------------------------------------------------------
# 5. ENTRY POINT FOR PYSCRIPTER
# -----------------------------------------------------------------------------
def main():
    """Main launcher compatible with PyScripter interactive execution."""
    try:
        if tk._default_root is not None:
            try:
                tk._default_root.destroy()
            except Exception:
                pass
    except Exception:
        pass

    root = tk.Tk()

    # Center window on screen in PyScripter
    try:
        w, h = 1320, 840
        sw = root.winfo_screenwidth()
        sh = root.winfo_screenheight()
        x = max(0, int((sw - w) / 2))
        y = max(0, int((sh - h) / 2))
        root.geometry(f"{w}x{h}+{x}+{y}")
    except Exception:
        root.geometry("1320x840")

    app = NetPhAnPyScripterGUI(root)

    # Bring window to front above PyScripter
    try:
        root.deiconify()
        root.lift()
        root.focus_force()
        root.attributes("-topmost", True)
        root.after(400, lambda: root.attributes("-topmost", False))
    except Exception:
        pass

    root.mainloop()


if __name__ == "__main__":
    main()
