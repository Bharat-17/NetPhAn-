"""
========================================================================================
NetPhAn: Network Pharmacology & Systems Biology Platform (Jupyter Notebook Edition)
========================================================================================
A dedicated, self-contained Python application designed specifically to run inside
Jupyter Notebook with an interactive ipywidgets graphical user interface and
publication-grade visual outputs.

Key Capabilities Provided in Jupyter Notebook:
1. Interactive Graphical UI:
   - Molecule Presets, Custom SMILES, or Excel/CSV File Input
   - Species Selector (Homo sapiens, Mus musculus, Rattus norvegicus)
   - Quality & Confidence Threshold Sliders (Target Probability, STRING PPI Score)
   - AI Structure Embeddings Selector (ChemBERTa Transformer vs. Molecular GNN)
   - Functional Efficacy Directionality Toggle (Agonist vs. Antagonist ML)
2. Tabbed Results Workstation:
   - Tab 1:  🧪 Chemical Structures & In-Silico ADMET (Lipinski Rule of 5)
   - Tab 2:  🎯 Macromolecular Target Predictions & Homology
   - Tab 3:  ⚡ Functional Efficacy & Directionality Calls (Activation vs. Inhibition)
   - Tab 4:  🔗 Context Enrichment & Unified Lineages (Compound -> Target -> Disease)
   - Tab 5:  🏆 CytoHubba Centralities (All 11 Algorithms & Consensus Ranking)
   - Tab 6:  📊 NetworkAnalyzer Basic Graph Statistics & Topology
   - Tab 7:  🌐 Interactive 2D Plotly Network Graph
   - Tab 8:  ☀️ Biological Signaling Pathway Sunburst Diagram
   - Tab 9:  ⚛️ Vis.js Physics-Driven Interactive Canvas (IFrame)
   - Tab 10: 📈 Publication-Grade Visualizations (Venn, Bubble, Bar, Donut)
   - Tab 11: 💾 Export Results Center (Excel, CSVs, SDF, JSON)

Authors: Dr. Rahul D. Jawarkar & Bharat Gopalrao Somkuwar
Platform: Network Pharmacology Platform (AI Edition)
========================================================================================
"""

import os
import sys
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import time
import io
import math
import warnings
from typing import Optional, List, Dict, Any, Union, Tuple

# Configure writable Matplotlib directory
if "MPLCONFIGDIR" not in os.environ:
    scratch_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "scratch")
    os.makedirs(scratch_dir, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = scratch_dir

# Ensure project root is in sys.path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# Suppress minor external warnings
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning, message=".*invalid value encountered.*")

import pandas as pd
import numpy as np
import networkx as nx
import matplotlib
import matplotlib.pyplot as plt
from rdkit import Chem
from rdkit.Chem import Draw, Descriptors, Lipinski

# NetPhAn core local engines
import network_pharma as np_pharma
from network_pharma.pipeline import NetworkPharmacologyPipeline
from network_pharma.result import PipelineResult
from cytohubba_engine import CytoHubbaEngine
from network_analyzer import NetworkAnalyzer
from quality_gatekeeper import QualityConfidenceGatekeeper
from biological_data_abstractor import BiologicalDataAbstractor
from interactive_web_visualizer import InteractiveWebVisualizer
from context_enrichment import DisGeNETClient, ContextEnrichmentEngine
from string_db_api import StringDBPredictor
from network_pharma_plots import (
    TargetIntersectionEngine,
    PathwayEnrichmentEngine,
    InteractionTopologyEngine
)

# IPython & ipywidgets for Notebook GUI
try:
    from IPython.display import display, HTML, IFrame, Markdown, clear_output
    import ipywidgets as widgets
    IPYWIDGETS_AVAILABLE = True
except ImportError:
    IPYWIDGETS_AVAILABLE = False
    display = print

# Curated benchmark presets
PRESET_MOLECULES = {
    "Aspirin (NSAID / COX inhibitor)": {
        "name": "Aspirin",
        "smiles": "CC(=O)Oc1ccccc1C(=O)O",
        "disease": "Rheumatoid Arthritis"
    },
    "Quercetin (Flavonoid antioxidant)": {
        "name": "Quercetin",
        "smiles": "O=C1C(O)=C(c2ccc(O)c(O)c2)Oc2cc(O)cc(O)c12",
        "disease": "Colorectal Neoplasms"
    },
    "Curcumin (Polyphenol anti-inflammatory)": {
        "name": "Curcumin",
        "smiles": "O=C(/C=C/c1ccc(O)c(OC)c1)CC(=O)/C=C/c1ccc(O)c(OC)c1",
        "disease": "Rheumatoid Arthritis"
    },
    "Resveratrol (Stilbenoid / SIRT1 activator)": {
        "name": "Resveratrol",
        "smiles": "Oc1ccc(/C=C/c2cc(O)cc(O)c2)cc1",
        "disease": "Type 2 Diabetes Mellitus"
    },
    "Metformin (Biguanide / AMPK activator)": {
        "name": "Metformin",
        "smiles": "CN(C)C(=N)NC(=N)N",
        "disease": "Type 2 Diabetes Mellitus"
    },
    "Multi-Compound TCM Mixture (Quercetin + Resveratrol + Curcumin)": {
        "name": "Mixture",
        "smiles": "MIXTURE",
        "disease": "Rheumatoid Arthritis"
    }
}


# =============================================================================
# 1. CORE CHEMICAL & ADMET COMPUTATION FUNCTIONS
# =============================================================================

def calculate_physicochemical_admet(smiles: str, name: str = "Molecule") -> Dict[str, Any]:
    """Computes RDKit physicochemical descriptors, Lipinski Rule of 5 and ADMET parameters."""
    mol = Chem.MolFromSmiles(str(smiles).strip())
    if not mol:
        return {"Ligand": name, "SMILES": smiles, "Status": "Invalid SMILES"}

    mw = round(Descriptors.MolWt(mol), 2)
    logp = round(Descriptors.MolLogP(mol), 2)
    tpsa = round(Descriptors.TPSA(mol), 2)
    hbd = Lipinski.NumHDonors(mol)
    hba = Lipinski.NumHAcceptors(mol)
    rotb = Lipinski.NumRotatableBonds(mol)
    arom_rings = Lipinski.NumAromaticRings(mol)
    formula = Chem.rdMolDescriptors.CalcMolFormula(mol)

    violations = 0
    if mw > 500: violations += 1
    if logp > 5: violations += 1
    if hbd > 5: violations += 1
    if hba > 10: violations += 1
    lipinski_pass = "Pass" if violations <= 1 else f"Fail ({violations})"

    veber_pass = "Pass" if (rotb <= 10 and tpsa <= 140) else "Fail"
    gi_absorb = "High" if (tpsa < 131.6 and -0.4 <= logp <= 5.6) else "Moderate/Low"
    bbb_permeant = "Yes" if (1.0 <= logp <= 3.0 and tpsa < 90 and mw < 400) else "No"
    bioavail_score = 0.55 if violations <= 1 else 0.17

    return {
        "Ligand": name,
        "SMILES": smiles,
        "Formula": formula,
        "MW (g/mol)": mw,
        "LogP": logp,
        "TPSA (Å²)": tpsa,
        "HBD": hbd,
        "HBA": hba,
        "RotB": rotb,
        "Aromatic_Rings": arom_rings,
        "Lipinski_Violations": violations,
        "Lipinski_Rule": lipinski_pass,
        "Veber_Filter": veber_pass,
        "GI_Absorption": gi_absorb,
        "BBB_Permeant": bbb_permeant,
        "Bioavailability": bioavail_score
    }


def parse_input_molecules(input_data: Union[pd.DataFrame, str, List[Dict[str, str]]]) -> pd.DataFrame:
    """Standardizes input into a clean DataFrame with columns ['Ligand Name', 'SMILES']."""
    if isinstance(input_data, pd.DataFrame):
        df = input_data.copy()
        s_col = "SMILES" if "SMILES" in df.columns else ("smiles" if "smiles" in df.columns else df.columns[1])
        n_col = "Ligand Name" if "Ligand Name" in df.columns else ("Ligand" if "Ligand" in df.columns else df.columns[0])
        return pd.DataFrame({
            "Ligand Name": df[n_col].astype(str),
            "SMILES": df[s_col].astype(str)
        })
    elif isinstance(input_data, str):
        s = input_data.strip()
        # Check if file path
        if os.path.exists(s) and (s.endswith(".xlsx") or s.endswith(".xls") or s.endswith(".csv")):
            df = pd.read_excel(s) if s.endswith((".xlsx", ".xls")) else pd.read_csv(s)
            return parse_input_molecules(df)
        return pd.DataFrame([{"Ligand Name": "Query_Molecule", "SMILES": s}])
    elif isinstance(input_data, list):
        return pd.DataFrame(input_data)
    else:
        raise ValueError("Unsupported input format.")


# =============================================================================
# 2. COMPLETE PIPELINE EXECUTION
# =============================================================================

def execute_pipeline(
    input_data: Union[pd.DataFrame, str, List[Dict[str, str]]],
    species: str = "Homo sapiens (Human)",
    min_probability: float = 0.55,
    min_string_score: int = 700,
    ai_model: str = "ChemBERTa (384-D Transformer)",
    predict_efficacy: bool = True,
    enable_string_ppi: bool = True,
    verbose: bool = True
) -> PipelineResult:
    """Executes the full Network Pharmacology analysis and returns a rich PipelineResult."""
    df_input = parse_input_molecules(input_data)

    db_config = {
        "pubchem": False,
        "chembl": True,
        "swiss": False,  # fast local reverse-screening mode
        "uniprot": False,
        "ncbi": False,
        "ensembl": False,
        "epmc": False,
        "string_db": enable_string_ppi
    }

    t0 = time.time()
    pipeline = NetworkPharmacologyPipeline(
        species=species,
        min_probability=min_probability,
        min_string_score=min_string_score,
        enable_homology=True,
        ai_model=ai_model,
        predict_efficacy=predict_efficacy,
        databases=db_config,
        verbose=False
    )

    result = pipeline.run(df_input)
    elapsed = round(time.time() - t0, 2)

    if verbose:
        print(f"[✓] Analysis successfully completed in {elapsed}s.")
        print(f"    - Ligands: {len(result.summary_df)} | Targets: {len(result.targets_df)}")
        print(f"    - Efficacy Calls: {len(result.efficacy_df)} | Pathways: {len(result.meta_nodes)}")
        print(f"    - Interactome Graph: {result.G.number_of_nodes()} nodes, {result.G.number_of_edges()} edges")

    return result


# =============================================================================
# 3. INTERACTIVE IPYWIDGETS APPLICATION FOR JUPYTER NOTEBOOK
# =============================================================================

class JupyterNetworkPharmaApp:
    """
    Complete interactive GUI application that runs inside Jupyter Notebook.
    Built with ipywidgets, RDKit, Plotly, NetworkX, and Vis.js.
    """

    def __init__(self):
        self.current_result: Optional[PipelineResult] = None
        self._build_ui()

    def _build_ui(self):
        """Constructs the interactive widget layout."""
        # 1. Header banner
        header_html = widgets.HTML("""
        <div style="background: linear-gradient(135deg, #1e3799, #0984e3); color: white; padding: 18px 24px;
                    border-radius: 10px; margin-bottom: 15px; box-shadow: 0 4px 6px rgba(0,0,0,0.1);">
            <div style="display: flex; justify-content: space-between; align-items: center;">
                <div>
                    <h2 style="margin: 0; font-size: 24px; font-weight: 700; color: white;">🧬 NetPhAn: Network Pharmacology Platform</h2>
                    <p style="margin: 5px 0 0 0; font-size: 13px; color: #dff9fb;">
                        AI Edition (ChemBERTa Transformer, Functional Directionality ML, CytoHubba & NetworkAnalyzer)
                    </p>
                </div>
                <div style="text-align: right; font-size: 11px; color: #c7ecee;">
                    <span>Jupyter Notebook Edition</span><br>
                    <strong>Dr. Rahul D. Jawarkar & Bharat Somkuwar</strong>
                </div>
            </div>
        </div>
        """)

        # 2. Input Mode Selection
        self.preset_dropdown = widgets.Dropdown(
            options=list(PRESET_MOLECULES.keys()),
            value="Aspirin (NSAID / COX inhibitor)",
            description="Preset:",
            layout=widgets.Layout(width="98%")
        )
        self.preset_dropdown.observe(self._on_preset_change, names="value")

        self.compound_name_input = widgets.Text(
            value="Aspirin",
            description="Ligand Name:",
            layout=widgets.Layout(width="98%")
        )

        self.smiles_input = widgets.Textarea(
            value=PRESET_MOLECULES["Aspirin (NSAID / COX inhibitor)"]["smiles"],
            description="SMILES:",
            placeholder="Enter standard SMILES string...",
            layout=widgets.Layout(width="98%", height="65px")
        )

        self.file_path_input = widgets.Text(
            value="",
            description="File Path:",
            placeholder="Optional path to Excel (.xlsx) or CSV file...",
            layout=widgets.Layout(width="98%")
        )

        # 3. Settings controls
        self.species_dropdown = widgets.Dropdown(
            options=[
                "Homo sapiens (Human)",
                "Mus musculus (Mouse)",
                "Rattus norvegicus (Rat)"
            ],
            value="Homo sapiens (Human)",
            description="Species:",
            layout=widgets.Layout(width="98%")
        )

        self.prob_slider = widgets.FloatSlider(
            value=0.55,
            min=0.30,
            max=0.90,
            step=0.05,
            description="Target Prob:",
            readout_format=".2f",
            layout=widgets.Layout(width="98%")
        )

        self.string_dropdown = widgets.Dropdown(
            options=[
                ("Highest Confidence (900)", 900),
                ("High Confidence (700) [Recommended]", 700),
                ("Medium Confidence (400)", 400),
                ("Low Confidence (150)", 150)
            ],
            value=700,
            description="STRING PPI:",
            layout=widgets.Layout(width="98%")
        )

        self.ai_model_dropdown = widgets.Dropdown(
            options=[
                "ChemBERTa (384-D Transformer)",
                "Molecular Graph Neural Network (GNN)"
            ],
            value="ChemBERTa (384-D Transformer)",
            description="AI Model:",
            layout=widgets.Layout(width="98%")
        )

        self.efficacy_checkbox = widgets.Checkbox(
            value=True,
            description="Predict Directionality (Agonist [+] vs. Antagonist [-])",
            layout=widgets.Layout(width="98%")
        )

        self.ppi_checkbox = widgets.Checkbox(
            value=True,
            description="Query Live STRING DB Protein-Protein Interactions",
            layout=widgets.Layout(width="98%")
        )

        # 4. Action Button & Progress
        self.run_button = widgets.Button(
            description="🚀 Run Network Pharmacology Analysis",
            button_style="primary",
            tooltip="Execute reverse screening, efficacy ML, CytoHubba, and interactome",
            layout=widgets.Layout(width="98%", height="42px", margin="10px 0")
        )
        self.run_button.on_click(self._on_run_click)

        self.status_output = widgets.Output()

        # Layout Input Box
        left_box = widgets.VBox([
            widgets.HTML("<b>1. Chemical Molecule Input</b>"),
            self.preset_dropdown,
            self.compound_name_input,
            self.smiles_input,
            self.file_path_input
        ], layout=widgets.Layout(flex="1 1 50%", padding="12px", border="1px solid #dcdde1", border_radius="8px"))

        right_box = widgets.VBox([
            widgets.HTML("<b>2. Analysis Parameters & Models</b>"),
            self.species_dropdown,
            self.prob_slider,
            self.string_dropdown,
            self.ai_model_dropdown,
            self.efficacy_checkbox,
            self.ppi_checkbox
        ], layout=widgets.Layout(flex="1 1 50%", padding="12px", border="1px solid #dcdde1", border_radius="8px"))

        controls_box = widgets.HBox([left_box, right_box], layout=widgets.Layout(width="100%", gap="15px"))

        # 5. Output Tabs Container
        self.tabs = widgets.Tab()
        self.tab_outputs = {
            "admet": widgets.Output(),
            "targets": widgets.Output(),
            "efficacy": widgets.Output(),
            "lineages": widgets.Output(),
            "cytohubba": widgets.Output(),
            "topology": widgets.Output(),
            "plotly_net": widgets.Output(),
            "sunburst": widgets.Output(),
            "visjs": widgets.Output(),
            "plots": widgets.Output(),
            "export": widgets.Output(),
            "reset": widgets.Output()
        }

        tab_titles = [
            "🧪 ADMET & Structures",
            "🎯 Predicted Targets",
            "⚡ Functional Efficacy",
            "🔗 Unified Lineages",
            "🏆 CytoHubba Hubs",
            "📊 NetworkAnalyzer",
            "🌐 Interactive Graph",
            "☀️ Pathway Sunburst",
            "⚛️ Physics Canvas",
            "📈 Publication Plots",
            "💾 Export Results",
            "🔄 Reset Session"
        ]
        self.tabs.children = list(self.tab_outputs.values())
        for i, title in enumerate(tab_titles):
            self.tabs.set_title(i, title)

        self._build_reset_tab()

        # Main App View
        self.app_view = widgets.VBox([
            header_html,
            controls_box,
            self.run_button,
            self.status_output,
            self.tabs
        ], layout=widgets.Layout(width="100%"))

    def _on_preset_change(self, change):
        """Updates SMILES input when preset changes."""
        preset_key = change["new"]
        if preset_key in PRESET_MOLECULES:
            info = PRESET_MOLECULES[preset_key]
            if info["smiles"] == "MIXTURE":
                self.compound_name_input.value = "TCM_Mixture"
                self.smiles_input.value = (
                    "O=C1C(O)=C(c2ccc(O)c(O)c2)Oc2cc(O)cc(O)c12\n"
                    "Oc1ccc(/C=C/c2cc(O)cc(O)c2)cc1\n"
                    "O=C(/C=C/c1ccc(O)c(OC)c1)CC(=O)/C=C/c1ccc(O)c(OC)c1"
                )
            else:
                self.compound_name_input.value = info["name"]
                self.smiles_input.value = info["smiles"]

    def _on_run_click(self, b):
        """Executes the analysis and renders all tab outputs."""
        with self.status_output:
            clear_output()
            print("⏳ Initializing Network Pharmacology Reverse Screening... Please wait.")

        # Determine input molecules
        file_path = self.file_path_input.value.strip()
        smiles_val = self.smiles_input.value.strip()
        name_val = self.compound_name_input.value.strip() or "Ligand"

        if file_path and os.path.exists(file_path):
            df_input = parse_input_molecules(file_path)
        elif "\n" in smiles_val:
            lines = [l.strip() for l in smiles_val.split("\n") if l.strip()]
            df_input = pd.DataFrame([
                {"Ligand Name": f"{name_val}_{i+1}", "SMILES": smi}
                for i, smi in enumerate(lines)
            ])
        else:
            df_input = pd.DataFrame([{"Ligand Name": name_val, "SMILES": smiles_val}])

        try:
            result = execute_pipeline(
                input_data=df_input,
                species=self.species_dropdown.value,
                min_probability=self.prob_slider.value,
                min_string_score=self.string_dropdown.value,
                ai_model=self.ai_model_dropdown.value,
                predict_efficacy=self.efficacy_checkbox.value,
                enable_string_ppi=self.ppi_checkbox.value,
                verbose=False
            )
            self.current_result = result

            with self.status_output:
                clear_output()
                display(HTML(f"""
                <div style="background: #e8f8f5; border-left: 5px solid #27ae60; padding: 12px 16px; border-radius: 6px; margin-bottom: 12px;">
                    <strong style="color: #27ae60; font-size: 14px;">✓ Analysis Completed Successfully!</strong><br>
                    <span style="color: #2c3e50; font-size: 13px;">
                        Retained <b>{len(result.targets_df)} targets</b> across <b>{len(result.meta_nodes)} hierarchical pathway clusters</b>.
                        Interactome has <b>{result.G.number_of_nodes()} nodes</b> and <b>{result.G.number_of_edges()} edges</b>.
                        Review the detailed outputs in the tabs below.
                    </span>
                </div>
                """))

            self._populate_tabs(df_input, result)

        except Exception as e:
            with self.status_output:
                clear_output()
                print(f"[!] Error during pipeline execution: {e}")
                import traceback
                traceback.print_exc()

    def _populate_tabs(self, df_input: pd.DataFrame, result: PipelineResult):
        """Renders rich content into each notebook tab."""
        # Tab 1: ADMET & Structures
        with self.tab_outputs["admet"]:
            clear_output()
            display(Markdown("### 🧪 2D Chemical Structures"))
            mols = []
            legends = []
            for _, r in df_input.iterrows():
                m = Chem.MolFromSmiles(str(r["SMILES"]).strip())
                if m:
                    mols.append(m)
                    legends.append(str(r["Ligand Name"]))
            if mols:
                img = Draw.MolsToGridImage(mols, molsPerRow=min(4, len(mols)), subImgSize=(250, 220), legends=legends)
                display(img)

            display(Markdown("### 💊 In-Silico ADMET & Lipinski's Rule of 5"))
            admet_rows = [calculate_physicochemical_admet(r["SMILES"], r["Ligand Name"]) for _, r in df_input.iterrows()]
            display(pd.DataFrame(admet_rows))

        # Tab 2: Predicted Targets
        with self.tab_outputs["targets"]:
            clear_output()
            display(Markdown(f"### 🎯 Ranked Macromolecular Target Predictions ({len(result.targets_df)} Targets Retained)"))
            cols = ["Ligand", "Gene_Symbol", "Protein_Name", "Probability_Score", "Directionality", "Target_Class", "Associated_Disease"]
            avail = [c for c in cols if c in result.targets_df.columns]
            display(result.targets_df[avail].head(30))

        # Tab 3: Functional Efficacy
        with self.tab_outputs["efficacy"]:
            clear_output()
            display(Markdown("### ⚡ Functional Efficacy & Mechanism Directionality ML"))
            display(Markdown("Predicts explicit pharmacology: **Activation (+) [Agonist/PAM]** vs. **Inhibition (-) [Antagonist/NAM]**."))
            cols = ["Ligand", "Gene_Symbol", "Directionality", "Efficacy_Score", "Functional_Mechanism", "Agonist_Probability", "Antagonist_Probability"]
            avail = [c for c in cols if c in result.efficacy_df.columns]
            display(result.efficacy_df[avail].head(30))

        # Tab 4: Unified Lineages
        with self.tab_outputs["lineages"]:
            clear_output()
            display(Markdown("### 🔗 Unified Pharmacological Lineages"))
            display(Markdown("Maps: `Compound ➔ Target ➔ Interaction Score ➔ Associated Disease (DisGeNET / Open Targets)`"))
            cols = ["Compound", "Target", "Interaction_Score", "Associated_Disease", "Disease_Category", "Unified_Lineage"]
            avail = [c for c in cols if c in result.lineage_df.columns]
            display(result.lineage_df[avail].head(30))

        # Tab 5: CytoHubba Hub Targets
        with self.tab_outputs["cytohubba"]:
            clear_output()
            display(Markdown("### 🏆 CytoHubba Core Hub Target Screening (All 11 Centrality Algorithms)"))
            hub_df = CytoHubbaEngine.build_cytohubba_dataframe(result.G, target_only=True)
            if hub_df.empty:
                hub_df = CytoHubbaEngine.build_cytohubba_dataframe(result.G, target_only=False)
            disp_cols = ["Target", "Consensus_Rank", "MCC", "Degree", "Betweenness", "Closeness", "MNC", "DMNC", "Bottleneck", "EPC", "Stress"]
            avail = [c for c in disp_cols if c in hub_df.columns]
            display(hub_df[avail].head(25))

        # Tab 6: NetworkAnalyzer Graph Statistics
        with self.tab_outputs["topology"]:
            clear_output()
            display(Markdown("### 📊 NetworkAnalyzer Graph Topology Statistics"))
            df_stats = NetworkAnalyzer.get_summary_dataframe(result.G)
            display(df_stats)

        # Tab 7: Interactive 2D Plotly Network Graph
        with self.tab_outputs["plotly_net"]:
            clear_output()
            display(Markdown("### 🌐 Interactive 2D Interactome Network Graph"))
            fig = result.plot_network(title="Interactive Target Interactome Network")
            display(HTML(fig.to_html(include_plotlyjs="cdn", full_html=False)))

        # Tab 8: Pathway Sunburst
        with self.tab_outputs["sunburst"]:
            clear_output()
            display(Markdown("### ☀️ Hierarchical Biological Pathway & GO Sunburst"))
            fig_sun = result.plot_sunburst()
            display(HTML(fig_sun.to_html(include_plotlyjs="cdn", full_html=False)))

        # Tab 9: Vis.js Physics Network Canvas
        with self.tab_outputs["visjs"]:
            clear_output()
            display(Markdown("### ⚛️ Vis.js Physics-Driven Spring-Electrical Canvas"))
            temp_physics_html = os.path.join(os.getcwd(), "Jupyter_Physics_Network.html")
            InteractiveWebVisualizer.generate_pyvis_network_html(
                result.G,
                temp_physics_html,
                meta_nodes=result.meta_nodes,
                height="650px",
                layout_name="Prefuse Force-Directed (Spring Clustering)",
                physics_enabled=True
            )
            display(IFrame(src="Jupyter_Physics_Network.html", width="100%", height="650px"))

        # Tab 10: Publication-Grade Figures
        with self.tab_outputs["plots"]:
            clear_output()
            display(Markdown("### 📈 Publication-Grade Visualizations (300 DPI Matplotlib Figures)"))
            self._render_publication_plots(result)

        # Tab 11: Export Center
        with self.tab_outputs["export"]:
            clear_output()
            display(Markdown("### 💾 Export Center: Save All Analysis Tables & Graphics"))
            out_dir = os.path.join(os.getcwd(), "Jupyter_Analysis_Results")
            paths = result.export(output_dir=out_dir, formats=["excel", "csv", "html", "pyvis", "sdf", "json"])
            display(HTML(f"""
            <div style="background: #f1f2f6; border-radius: 8px; padding: 16px; border: 1px solid #ced6e0;">
                <p><b>Analysis files exported to:</b> <code>{out_dir}</code></p>
                <ul>
                    <li>📊 <b>Excel Workbook:</b> <code>{os.path.basename(paths.get('excel', ''))}</code> (Multi-sheet)</li>
                    <li>📁 <b>CSV Tables:</b> <code>{paths.get('csv', '')}</code></li>
                    <li>📑 <b>NetPhAN HTML Reports:</b> <code>{paths.get('netphan_html_reports', '')}</code></li>
                    <li>🌐 <b>Interactive HTMLs:</b> <code>{os.path.basename(paths.get('pyvis_physics', ''))}</code></li>
                    <li>🧬 <b>RDKit Enriched SDF:</b> <code>{os.path.basename(paths.get('sdf', ''))}</code></li>
                    <li>📄 <b>JSON Data Package:</b> <code>{os.path.basename(paths.get('json', ''))}</code></li>
                </ul>
            </div>
            """))

    def _render_publication_plots(self, result: PipelineResult):
        """Generates publication-grade Matplotlib plots inside the notebook tab."""
        target_records = result.targets_df.to_dict(orient="records") if not result.targets_df.empty else []

        # 1. Target Overlap Venn Diagram
        sets_dict = TargetIntersectionEngine.extract_sets_from_records(
            target_records,
            group_by="Ligand",
            include_disease=True,
            selected_disease="Rheumatoid Arthritis"
        )
        if len(sets_dict) >= 2:
            display(Markdown("#### 1. Target Intersection Venn Diagram (Bioactives vs. Disease Target Profile)"))
            fig_venn = TargetIntersectionEngine.plot_venn_matplotlib(
                sets_dict,
                title="Target Overlap: Bioactive Compounds vs. Disease Targets",
                figsize=(8, 6)
            )
            plt.show()

        # 2. Pathway Enrichment Bubble Plot
        target_genes = result.targets_df["Gene_Symbol"].dropna().unique().tolist() if not result.targets_df.empty else []
        enrich_df = PathwayEnrichmentEngine.perform_enrichment(target_genes)
        if not enrich_df.empty:
            display(Markdown("#### 2. KEGG & GO Biological Pathway Enrichment (Bubble Plot)"))
            fig_bubble = PathwayEnrichmentEngine.plot_bubble_matplotlib(
                enrich_df,
                top_n=12,
                x_metric="Gene_Ratio",
                color_metric="p_value",
                title="Enriched Biological Pathways (Gene Ratio vs. Statistical Significance)",
                figsize=(9, 6)
            )
            plt.show()

            # 3. Pathway Bar Chart
            display(Markdown("#### 3. Top Enriched Pathways (-log10 p-value Bar Chart)"))
            fig_bar = PathwayEnrichmentEngine.plot_bar_matplotlib(
                enrich_df,
                top_n=12,
                sort_by="-log10(p_value)",
                title="Top Enriched Biological Pathways",
                figsize=(9, 5.5)
            )
            plt.show()

        # 4. Protein Family Donut Chart
        if not result.targets_df.empty and "Target_Class" in result.targets_df.columns:
            display(Markdown("#### 4. Macromolecular Target Family Distribution"))
            counts = result.targets_df["Target_Class"].value_counts()
            fig, ax = plt.subplots(figsize=(7, 5.5), dpi=150)
            wedges, texts, autotexts = ax.pie(
                counts.values,
                labels=counts.index,
                autopct="%1.1f%%",
                startangle=140,
                pctdistance=0.8,
                wedgeprops=dict(width=0.4, edgecolor="white", linewidth=2)
            )
            plt.setp(autotexts, size=9, weight="bold")
            plt.setp(texts, size=10)
            ax.set_title("Macromolecular Protein Target Family Distribution", fontsize=12, fontweight="bold", pad=15)
            plt.show()

    def _build_reset_tab(self):
        """Builds the interactive Reset Tab controls and confirmations."""
        with self.tab_outputs["reset"]:
            clear_output()

            reset_html = widgets.HTML("""
            <div style="background: #fff3cd; border-left: 5px solid #ffc107; padding: 16px 20px; border-radius: 8px; margin-bottom: 18px;">
                <h4 style="margin: 0 0 6px 0; color: #856404; font-size: 16px;">🔄 Reset Session & Clear Analysis Workstation</h4>
                <p style="margin: 0; color: #664d03; font-size: 13px;">
                    This tab allows you to wipe previous predictions, clear chemical inputs, restore analysis parameters to defaults,
                    or reset the entire application workstation to start a fresh investigation.
                </p>
            </div>
            """)

            # Reset Options
            self.reset_opt_inputs = widgets.Checkbox(
                value=True,
                description="Clear Chemical Molecule Inputs (SMILES, Ligand Name, File Path)",
                layout=widgets.Layout(width="98%")
            )
            self.reset_opt_params = widgets.Checkbox(
                value=True,
                description="Restore Analysis Parameters (Human proteome, 0.55 cutoff, STRING 700)",
                layout=widgets.Layout(width="98%")
            )
            self.reset_opt_outputs = widgets.Checkbox(
                value=True,
                description="Clear All Output Tabs (Tables, Network Graphs, Sunburst, Plots)",
                layout=widgets.Layout(width="98%")
            )

            # Reset Action Buttons
            btn_reset_selected = widgets.Button(
                description="🔄 Reset Selected Components",
                button_style="warning",
                tooltip="Execute reset based on checked options",
                layout=widgets.Layout(width="280px", height="38px", margin="10px 0")
            )

            btn_factory_reset = widgets.Button(
                description="💥 Complete Factory Reset (Wipe All)",
                button_style="danger",
                tooltip="Completely resets inputs, parameters, outputs, and cache",
                layout=widgets.Layout(width="280px", height="38px", margin="10px 0 10px 10px")
            )

            reset_status = widgets.Output()

            def _do_reset(full=False):
                with reset_status:
                    clear_output()
                    # 1. Inputs
                    if full or self.reset_opt_inputs.value:
                        self.preset_dropdown.value = "Aspirin (NSAID / COX inhibitor)"
                        self.compound_name_input.value = "Aspirin"
                        self.smiles_input.value = PRESET_MOLECULES["Aspirin (NSAID / COX inhibitor)"]["smiles"]
                        self.file_path_input.value = ""

                    # 2. Parameters
                    if full or self.reset_opt_params.value:
                        self.species_dropdown.value = "Homo sapiens (Human)"
                        self.prob_slider.value = 0.55
                        self.string_dropdown.value = 700
                        self.ai_model_dropdown.value = "ChemBERTa (384-D Transformer)"
                        self.efficacy_checkbox.value = True
                        self.ppi_checkbox.value = True

                    # 3. Outputs
                    if full or self.reset_opt_outputs.value:
                        self.current_result = None
                        for key, out_w in self.tab_outputs.items():
                            if key != "reset":
                                with out_w:
                                    clear_output()
                                    display(Markdown("*Tab cleared. Run analysis to populate results.*"))
                        with self.status_output:
                            clear_output()

                    display(HTML("""
                    <div style="background: #e8f8f5; border-left: 5px solid #27ae60; padding: 12px 16px; border-radius: 6px; margin-top: 12px;">
                        <strong style="color: #27ae60; font-size: 14px;">✓ Session Successfully Reset!</strong><br>
                        <span style="color: #2c3e50; font-size: 13px;">
                            Selected options have been restored to defaults and previous analysis outputs have been cleared.
                        </span>
                    </div>
                    """))

            btn_reset_selected.on_click(lambda b: _do_reset(full=False))
            btn_factory_reset.on_click(lambda b: _do_reset(full=True))

            btn_box = widgets.HBox([btn_reset_selected, btn_factory_reset])

            reset_container = widgets.VBox([
                reset_html,
                widgets.HTML("<b>Select Reset Options:</b>"),
                self.reset_opt_inputs,
                self.reset_opt_params,
                self.reset_opt_outputs,
                btn_box,
                reset_status
            ])
            display(reset_container)

    def display(self):
        """Displays the complete interactive application widget in Jupyter Notebook."""
        if IPYWIDGETS_AVAILABLE:
            display(self.app_view)
        else:
            print("[!] ipywidgets is not installed or not available in this environment.")


# =============================================================================
# 4. CONVENIENCE LAUNCHER & API SHORTCUTS
# =============================================================================

def launch_app():
    """
    1-line shortcut to launch the complete interactive GUI inside Jupyter Notebook.
    
    Usage inside Jupyter Notebook:
        import jupyter_network_pharmacology_app as netpharma_app
        netpharma_app.launch_app()
    """
    app = JupyterNetworkPharmaApp()
    app.display()
    return app


if __name__ == "__main__":
    print("=" * 80)
    print("NetPhAn: Network Pharmacology Platform (Jupyter Notebook Edition)")
    print("=" * 80)
    print("To launch the interactive GUI inside your Jupyter Notebook, run:")
    print(">>> import jupyter_network_pharmacology_app as app")
    print(">>> app.launch_app()")
    print("\nOr simply execute:")
    print(">>> %run jupyter_network_pharmacology_app.py")
    print("=" * 80)
    # Quick non-blocking sanity check
    res = execute_pipeline("CC(=O)Oc1ccccc1C(=O)O", verbose=False)
    print(f"✓ Quick Pipeline Sanity Check Passed ({len(res.targets_df)} targets predicted).")
