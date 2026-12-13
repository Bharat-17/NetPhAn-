"""
Streamlit Web Visualizer for Network Pharmacology Predictor
===========================================================
Modern, interactive web application featuring:
- Automated Data-Abstracting Algorithms (Grouping 500+ proteins into hierarchical GO/Pathway meta-nodes)
- Automated Quality & Confidence Filtering Gatekeeper (preventing "garbage in, garbage out")
- Interactive Physics-based Network Viewer (Pyvis / Vis.js)
- Plotly 2D/3D Network, Sunburst, and Treemap visualizers
- Selective Cluster Expansion & Zoom-in capabilities
"""

import os
import sys
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import tempfile
from typing import Tuple, List, Dict, Any, Optional
import streamlit as st
import pandas as pd
import networkx as nx
import streamlit.components.v1 as components

# Ensure local modules are accessible
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from quality_gatekeeper import QualityConfidenceGatekeeper
from biological_data_abstractor import BiologicalDataAbstractor
from interactive_web_visualizer import InteractiveWebVisualizer
from network_topology import NetworkTopologyAnalyzer
from rdkit import Chem
from rdkit.Chem import Descriptors, Lipinski
from efficacy_classifier import EfficacyClassifierEngine
from target_prediction_engine import SIBToolsInteroperability, SimilarityPrincipleEngine, ADMETCalculator
from context_enrichment import ContextEnrichmentEngine, DisGeNETClient
from cytohubba_engine import CytoHubbaEngine
from network_analyzer import NetworkAnalyzer
from network_layouts import NetworkVisualLayouts
from string_db_api import StringDBPredictor
from network_pharma_plots import (
    TargetIntersectionEngine,
    InteractionTopologyEngine,
    PathwayEnrichmentEngine
)

# Streamlit Page Config
st.set_page_config(
    page_title="NetPhAn Interactive Visualizer",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling
st.markdown("""
<style>
    .main-title { font-size: 2.1rem; font-weight: bold; color: #2980b9; margin-bottom: 0px; }
    .sub-title { font-size: 1.05rem; color: #7f8c8d; margin-bottom: 20px; }
    .metric-card { background: #262730; padding: 14px; border-radius: 8px; border-left: 4px solid #2980b9; margin-bottom: 10px; }
    .gate-badge { display: inline-block; padding: 4px 10px; border-radius: 12px; font-weight: bold; font-size: 12px; }
</style>
""", unsafe_allow_html=True)


@st.cache_data
def generate_sample_500_dataset() -> Tuple[List[dict], nx.Graph]:
    """Generates a rich benchmark dataset with 500 proteins to test meta-node abstraction."""
    sample_targets = []
    G = nx.Graph()
    ligands = ["Quercetin", "Resveratrol", "Curcumin", "Metformin"]

    for lig in ligands:
        G.add_node(lig, type="Ligand", mw=302.24, logp=1.8, PubChem_CID="5280343")

    pways = BiologicalDataAbstractor.PATHWAY_KNOWLEDGE_BASE
    target_idx = 1

    for p_key, p_val in pways.items():
        genes = list(p_val["genes"])
        for g in genes:
            lig = ligands[target_idx % len(ligands)]
            eff = "Activation (+)" if (target_idx % 3 != 0) else "Inhibition (-)"
            eff_score = round(0.65 if "+" in eff else -0.72, 2)
            prob = round(0.50 + ((target_idx * 7) % 48) / 100.0, 2)
            dis_info = DisGeNETClient.get_top_disease(g)
            lineage = ContextEnrichmentEngine.format_lineage(lig, g, prob, dis_info["Disease_Name"])

            tgt = {
                "Ligand": lig,
                "Gene_Symbol": g,
                "Protein_Name": f"{g} Protein",
                "Target_Class": p_val["name"].split()[0],
                "Probability_Score": prob,
                "Directionality": eff,
                "Directionality_Sign": "+" if "+" in eff else "-",
                "Efficacy_Score": eff_score,
                "Agonist_Probability": 0.75 if "+" in eff else 0.15,
                "Antagonist_Probability": 0.25 if "+" in eff else 0.85,
                "Functional_Mechanism": "Agonist (+)" if "+" in eff else "Inhibitor (-)",
                "Interaction_Type": "activates (+)" if "+" in eff else "inhibits (-)",
                "Edge_Color": "#27ae60" if "+" in eff else "#c0392b",
                "UniProt_ID": f"P{target_idx:05d}",
                "Associated_Disease": dis_info["Disease_Name"],
                "Disease_UMLS_ID": dis_info["Disease_UMLS_ID"],
                "Disease_Class": dis_info["Disease_Class"],
                "GDA_Score": dis_info["GDA_Score"],
                "Disease_Source": dis_info["Source"],
                "Unified_Lineage": lineage
            }
            sample_targets.append(tgt)

            G.add_node(g, type="Target", **tgt)
            G.add_edge(lig, g, type="Ligand-Target", weight=prob, directionality=tgt["Directionality_Sign"], color=tgt["Edge_Color"], unified_lineage=lineage)
            target_idx += 1

    # Synthetic internal PPIs
    all_genes = [t["Gene_Symbol"] for t in sample_targets]
    for i in range(len(all_genes) - 1):
        if i % 2 == 0:
            score = 300 + ((i * 37) % 650)
            G.add_edge(all_genes[i], all_genes[i+1], type="PPI", weight=score / 1000.0, color="#95a5a6")

    return sample_targets, G


def load_dataset_from_platform_results() -> Tuple[List[dict], nx.Graph, str]:
    """Attempts to load results from the local Platform_Results directory."""
    results_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Platform_Results")
    excel_path = os.path.join(results_dir, "Network_Pharmacology_Results.xlsx")
    csv_path = os.path.join(results_dir, "Target_Predictions_Ranked.csv")

    if os.path.exists(excel_path):
        try:
            df = pd.read_excel(excel_path, sheet_name="Targets_Ranked")
            targets = df.to_dict(orient="records")

            # Enrich with DisGeNET if needed
            for t in targets:
                if "Associated_Disease" not in t or not t["Associated_Disease"]:
                    lig = str(t.get("Ligand", "Ligand"))
                    gene = str(t.get("Gene_Symbol", t.get("Target", "")))
                    if gene:
                        d_info = DisGeNETClient.get_top_disease(gene)
                        t["Associated_Disease"] = d_info["Disease_Name"]
                        t["Disease_UMLS_ID"] = d_info["Disease_UMLS_ID"]
                        t["Disease_Class"] = d_info["Disease_Class"]
                        t["GDA_Score"] = d_info["GDA_Score"]
                        t["Disease_Source"] = d_info["Source"]
                        t["Unified_Lineage"] = ContextEnrichmentEngine.format_lineage(
                            lig, gene, t.get("Probability_Score", 0.70), d_info["Disease_Name"]
                        )

            # Build graph
            G = nx.Graph()
            for t in targets:
                lig = str(t.get("Ligand", "Ligand"))
                gene = str(t.get("Gene_Symbol", ""))
                if not G.has_node(lig):
                    G.add_node(lig, type="Ligand")
                if gene:
                    if not G.has_node(gene):
                        t_attrs = dict(t)
                        t_attrs.setdefault("type", "Target")
                        G.add_node(gene, **t_attrs)
                    G.add_edge(
                        lig, gene,
                        type="Ligand-Target",
                        weight=t.get("Probability_Score", 0.8),
                        directionality=t.get("Directionality_Sign", ""),
                        color=t.get("Edge_Color", "#2980b9"),
                        unified_lineage=t.get("Unified_Lineage", "")
                    )

            # Load edges if available
            try:
                df_edges = pd.read_excel(excel_path, sheet_name="Network_Edges")
                for _, erow in df_edges.iterrows():
                    u = str(erow["Source"])
                    v = str(erow["Target"])
                    if u and v:
                        G.add_edge(u, v, type=erow.get("Type", "interacts"), weight=erow.get("Weight", 1.0))
            except Exception:
                pass

            return targets, G, f"Loaded {len(targets)} targets from Platform_Results"
        except Exception as e:
            pass

    # Fallback to demo 500-protein dataset
    targets, G = generate_sample_500_dataset()
    return targets, G, "Demo Benchmark Dataset (500+ Proteins across 10 Pathways)"


@st.cache_data(show_spinner=False)
def predict_single_smiles_network(
    smiles: str,
    ligand_name: str = "Molecule",
    min_prob: float = 0.50,
    min_string_score: int = 700,
    enable_ppi: bool = True
) -> Tuple[List[dict], nx.Graph, dict]:
    """Dynamically predicts targets, efficacy directionality, and ADMET for a single SMILES."""
    try:
        from target_prediction_engine import robust_mol_from_smiles
        mol = robust_mol_from_smiles(smiles)
    except Exception:
        mol = Chem.MolFromSmiles(smiles)
    if not mol:
        return [], nx.Graph(), {"Error": "Invalid SMILES string"}

    # ADMET & Physicochemical properties
    mw = round(Descriptors.MolWt(mol), 2)
    logp = round(Descriptors.MolLogP(mol), 2)
    tpsa = round(Descriptors.TPSA(mol), 2)
    hbd = Lipinski.NumHDonors(mol)
    hba = Lipinski.NumHAcceptors(mol)
    rotb = Lipinski.NumRotatableBonds(mol)
    aromatic_rings = Lipinski.NumAromaticRings(mol)
    formula = Chem.rdMolDescriptors.CalcMolFormula(mol)
    
    violations = sum([mw > 500, logp > 5, hbd > 5, hba > 10])
    lipinski_pass = (violations <= 1)

    admet_info = {
        "Formula": formula,
        "MW": mw,
        "LogP": logp,
        "TPSA": tpsa,
        "HBD": hbd,
        "HBA": hba,
        "RotB": rotb,
        "Aromatic_Rings": aromatic_rings,
        "Lipinski_Violations": violations,
        "Lipinski_Pass": lipinski_pass
    }

    # Reverse target prediction using SimilarityPrincipleEngine and Chemogenomic KB
    raw_pred = SimilarityPrincipleEngine.predict_targets_for_molecule(
        smiles, ligand_label=ligand_name, min_prob=min_prob
    )

    targets = []
    G = nx.Graph()
    G.add_node(
        ligand_name,
        type="Ligand",
        mw=mw,
        logp=logp,
        smiles=smiles,
        color="#f39c12",
        shape="hexagon",
        size=35
    )

    for item in raw_pred:
        gene = item.get("Gene_Symbol", "")
        if not gene:
            continue
        prob = float(item.get("Probability_Score", 0.6))
        t_class = item.get("Target_Class", "GPCR")

        # Functional Efficacy Prediction (Agonist (+) vs Antagonist (-))
        eff = EfficacyClassifierEngine.predict_efficacy(smiles, target_gene=gene, target_class=t_class)
        t_record = item.copy()
        t_record.update(eff)
        t_record["Ligand"] = ligand_name

        # Disease context
        d_info = DisGeNETClient.get_top_disease(gene)
        t_record["Associated_Disease"] = d_info.get("Disease_Name", "General")
        t_record["Disease_UMLS_ID"] = d_info.get("Disease_UMLS_ID", "")
        t_record["Disease_Class"] = d_info.get("Disease_Class", "")
        t_record["GDA_Score"] = d_info.get("GDA_Score", 0.5)
        t_record["Unified_Lineage"] = ContextEnrichmentEngine.format_lineage(
            ligand_name, gene, prob, d_info.get("Disease_Name", "General")
        )

        targets.append(t_record)
        t_attrs = dict(t_record)
        t_attrs.setdefault("type", "Target")
        G.add_node(gene, **t_attrs)
        G.add_edge(
            ligand_name, gene,
            type="Ligand-Target",
            weight=prob,
            directionality=t_record.get("Directionality_Sign", "-"),
            color=t_record.get("Edge_Color", "#c0392b"),
            title=f"{ligand_name} -> {gene} ({t_record.get('Directionality', '')})"
        )

    # STRING PPI Expansion
    if enable_ppi and len(targets) > 1:
        genes = [t["Gene_Symbol"] for t in targets]
        try:
            ppi_edges = StringDBPredictor.get_ppi_network(
                target_genes=genes,
                species=9606,
                required_score=min_string_score,
                add_nodes=0
            )
            for e in ppi_edges:
                u, v, sc = e["Source"], e["Target"], e["Score"]
                if G.has_node(u) and G.has_node(v):
                    G.add_edge(u, v, type="PPI", weight=sc, color="#bdc3c7", title=f"PPI ({u}-{v}, Score: {sc})")
        except Exception:
            pass

    return targets, G, admet_info


# --- SIDEBAR: CONTROLS & QUALITY GATEKEEPER ---
st.sidebar.markdown("### 🎛️ Dataset & Pipeline Controls")

# Check if a single molecule has been promoted from the Single SMILES Tab
if "promoted_single_targets" in st.session_state and st.session_state["promoted_single_targets"]:
    sidebar_sources = [
        f"Active Promoted: {st.session_state.get('promoted_single_name', 'Single SMILES')}",
        "Single SMILES Input",
        "Platform_Results (Auto-Detect)",
        "Demo 500-Protein Network",
        "Upload Custom Excel/CSV"
    ]
else:
    sidebar_sources = [
        "Single SMILES Input",
        "Platform_Results (Auto-Detect)",
        "Demo 500-Protein Network",
        "Upload Custom Excel/CSV"
    ]

data_source = st.sidebar.radio("Data Source:", sidebar_sources, index=0)

if data_source.startswith("Active Promoted:"):
    raw_targets = st.session_state["promoted_single_targets"]
    raw_G = st.session_state["promoted_single_graph"]
    data_status = f"Promoted Single SMILES: {st.session_state.get('promoted_single_name', 'Compound')}"
elif data_source == "Single SMILES Input":
    st.sidebar.markdown("#### 🔬 Single Compound Input")
    sidebar_preset = st.sidebar.selectbox(
        "Choose Preset Molecule:",
        ["Aspirin", "Quercetin", "Curcumin", "Resveratrol", "Metformin", "Salbutamol", "Custom"],
        index=0
    )
    preset_smi_map = {
        "Aspirin": ("Aspirin", "CC(=O)Oc1ccccc1C(=O)O"),
        "Quercetin": ("Quercetin", "O=C1C(O)=C(c2ccc(O)c(O)c2)Oc2cc(O)cc(O)c12"),
        "Curcumin": ("Curcumin", "O=C(/C=C/c1ccc(O)c(OC)c1)CC(=O)/C=C/c1ccc(O)c(OC)c1"),
        "Resveratrol": ("Resveratrol", "Oc1ccc(/C=C/c2cc(O)cc(O)c2)cc1"),
        "Metformin": ("Metformin", "CN(C)C(=N)NC(=N)N"),
        "Salbutamol": ("Salbutamol", "CC(C)(C)NCC(c1ccc(c(c1)CO)O)O"),
        "Custom": ("CustomMolecule", "CC(=O)Oc1ccccc1C(=O)O")
    }
    p_name, p_smi = preset_smi_map.get(sidebar_preset, ("Aspirin", "CC(=O)Oc1ccccc1C(=O)O"))
    side_lig_name = st.sidebar.text_input("Ligand Name:", value=p_name, key="side_lig_name_sb")
    side_smiles = st.sidebar.text_input("SMILES String:", value=p_smi, key="side_smiles_sb")

    raw_targets, raw_G, _ = predict_single_smiles_network(
        side_smiles, ligand_name=side_lig_name, min_prob=0.35, min_string_score=700, enable_ppi=True
    )
    data_status = f"Single SMILES Analysis: {side_lig_name} ({len(raw_targets)} targets)"
elif data_source == "Upload Custom Excel/CSV":
    uploaded_file = st.sidebar.file_uploader("Upload Target Predictions (.xlsx / .csv):", type=["xlsx", "csv"])
    if uploaded_file:
        if uploaded_file.name.endswith(".csv"):
            df_up = pd.read_csv(uploaded_file)
        else:
            df_up = pd.read_excel(uploaded_file)
        raw_targets = df_up.to_dict(orient="records")
        raw_G = nx.Graph()
        for t in raw_targets:
            lig = str(t.get("Ligand", "Ligand"))
            gene = str(t.get("Gene_Symbol", t.get("Target", "")))
            if "Associated_Disease" not in t or not t["Associated_Disease"]:
                if gene:
                    d_info = DisGeNETClient.get_top_disease(gene)
                    t["Associated_Disease"] = d_info["Disease_Name"]
                    t["Disease_UMLS_ID"] = d_info["Disease_UMLS_ID"]
                    t["Disease_Class"] = d_info["Disease_Class"]
                    t["GDA_Score"] = d_info["GDA_Score"]
                    t["Disease_Source"] = d_info["Source"]
                    t["Unified_Lineage"] = ContextEnrichmentEngine.format_lineage(
                        lig, gene, t.get("Probability_Score", 0.70), d_info["Disease_Name"]
                    )
            if not raw_G.has_node(lig):
                raw_G.add_node(lig, type="Ligand")
            if gene:
                t_attrs = dict(t)
                t_attrs.setdefault("type", "Target")
                raw_G.add_node(gene, **t_attrs)
                raw_G.add_edge(lig, gene, type="Ligand-Target", weight=t.get("Probability_Score", 0.8), unified_lineage=t.get("Unified_Lineage", ""))
        data_status = f"Loaded {len(raw_targets)} targets from {uploaded_file.name}"
    else:
        raw_targets, raw_G, data_status = generate_sample_500_dataset()
elif data_source == "Demo 500-Protein Network":
    raw_targets, raw_G, data_status = generate_sample_500_dataset()
else:
    raw_targets, raw_G, data_status = load_dataset_from_platform_results()

st.sidebar.caption(f"📁 {data_status}")

st.sidebar.markdown("---")
st.sidebar.markdown("### 🛡️ Quality & Confidence Gatekeeper")
st.sidebar.caption("Enforce strict thresholds before rendering to prevent *garbage in, garbage out*.")

min_prob = st.sidebar.slider(
    "🎯 Min Target Probability Threshold:",
    min_value=0.30, max_value=0.95, value=0.60, step=0.05,
    help="Prunes targets with low binding probability scores."
)

min_string = st.sidebar.select_slider(
    "🧬 Min STRING PPI Confidence:",
    options=[150, 400, 700, 900],
    value=700,
    format_func=lambda x: f"{x} ({'Low' if x==150 else ('Medium' if x==400 else ('High' if x==700 else 'Highest'))})",
    help="Filters out noisy protein-protein interactions below the confidence threshold."
)

min_eff = st.sidebar.slider(
    "⚡ Min Efficacy Confidence:",
    min_value=0.50, max_value=0.90, value=0.55, step=0.05,
    help="Filters out ambiguous agonist/antagonist directionality calls."
)

remove_isolates = st.sidebar.checkbox("✂️ Prune Disconnected Isolates", value=True)

# Run Gatekeeper Filter
filtered_G, filtered_targets, audit = QualityConfidenceGatekeeper.apply_gatekeeper_filters(
    raw_G, raw_targets,
    min_probability=min_prob,
    min_string_score=min_string,
    min_efficacy_confidence=min_eff,
    remove_isolates=remove_isolates
)

# Display Gatekeeper Audit Badge in Sidebar
st.sidebar.markdown(f"**Gate Status:** {audit['status_text']}")
st.sidebar.markdown(
    f"<div class='metric-card'>"
    f"<b>Quality Score:</b> {audit['quality_score']} / 100<br>"
    f"<b>Nodes:</b> {audit['passed_nodes']} / {audit['raw_nodes']} ({audit['node_pruning_pct']}% noise pruned)<br>"
    f"<b>Edges:</b> {audit['passed_edges']} / {audit['raw_edges']} ({audit['edge_pruning_pct']}% noise pruned)<br>"
    f"<b>Signal-to-Noise Ratio:</b> {audit['signal_to_noise_ratio']}x"
    f"</div>",
    unsafe_allow_html=True
)

if "extra_ppi_edges" not in st.session_state:
    st.session_state["extra_ppi_edges"] = []

# --- SIDEBAR: LAYOUT & VISUAL STYLING ---
st.sidebar.markdown("---")
st.sidebar.markdown("### 🎨 Publication Layout & Styling")

selected_layout = st.sidebar.selectbox(
    "Network Layout Algorithm:",
    [
        "Prefuse Force-Directed (Spring Clustering)",
        "yFiles Organic Layout (Smooth Biological Modules)",
        "Circular Concentric (Herb Outer -> Target Middle -> Disease Center)",
        "Stratified Hierarchical Tiers"
    ],
    help="Select publication-grade layout algorithm"
)

color_mode = st.sidebar.radio(
    "Node Color Mapping:",
    ["Continuous Degree Gradient (Blue ➔ Orange ➔ Red)", "Biological Cluster Colors"],
    help="Continuous mapping highlighting core therapeutic hub targets"
)
color_by_degree = ("Degree Gradient" in color_mode)

# --- SIDEBAR: STRING DB LIVE PPI INTEGRATION ---
st.sidebar.markdown("---")
st.sidebar.markdown("### 🧬 STRING DB Direct PPI Import")
with st.sidebar.expander("Query STRING Database (Live API)", expanded=False):
    string_species = st.selectbox(
        "Species:",
        ["Homo sapiens (Human, 9606)", "Mus musculus (Mouse, 10090)", "Rattus norvegicus (Rat, 10116)"]
    )
    string_taxid = 9606 if "9606" in string_species else (10090 if "10090" in string_species else 10116)
    string_req_score = st.slider("Min STRING Score:", 150, 900, min_string, step=50)
    add_interactors = st.slider("Add Extra STRING Interactors:", 0, 10, 0, help="Expand interactome beyond query targets")

    col_btn1, col_btn2 = st.columns(2)
    with col_btn1:
        if st.button("🚀 Fetch PPIs", use_container_width=True):
            gene_list = [t.get("Gene_Symbol", "") for t in filtered_targets if t.get("Gene_Symbol")]
            with st.spinner("Fetching PPI interactions from STRING DB..."):
                fetched_ppi = StringDBPredictor.get_ppi_network(
                    target_genes=gene_list,
                    species=string_taxid,
                    required_score=string_req_score,
                    add_nodes=add_interactors
                )
                if fetched_ppi:
                    st.session_state["extra_ppi_edges"].extend(fetched_ppi)
                    st.success(f"Fetched {len(fetched_ppi)} STRING PPI edges!")
                else:
                    st.info("No PPI interactions returned from STRING for current targets/threshold.")
    with col_btn2:
        if st.button("Clear Live PPIs", use_container_width=True):
            st.session_state["extra_ppi_edges"] = []
            st.rerun()

# Apply any live imported STRING PPI edges into filtered_G
for edge in st.session_state.get("extra_ppi_edges", []):
    s, t_node, sc = edge["Source"], edge["Target"], edge["Score"]
    if not filtered_G.has_node(s):
        filtered_G.add_node(s, type="Target", Target_Class="STRING Interactor", Protein_Name=f"{s} Protein")
    if not filtered_G.has_node(t_node):
        filtered_G.add_node(t_node, type="Target", Target_Class="STRING Interactor", Protein_Name=f"{t_node} Protein")
    filtered_G.add_edge(
        s, t_node,
        type="PPI",
        weight=sc,
        string_score=sc,
        directionality="neutral",
        interaction="Protein-Protein Interaction",
        color="#95a5a6"
    )

# --- SIDEBAR: DATA-ABSTRACTING & META-NODES ---
st.sidebar.markdown("---")
st.sidebar.markdown("### 🧬 Data-Abstracting & Meta-Nodes")

view_mode = st.sidebar.radio(
    "Network Presentation Mode:",
    [
        "1. Hierarchical Meta-Nodes (GO & Pathways)",
        "2. Hybrid (Selective Cluster Expansion)",
        "3. Full Target Network (All Individual Nodes)"
    ]
)

# Compute Meta-Nodes from filtered dataset
meta_nodes = BiologicalDataAbstractor.group_targets_into_meta_nodes(filtered_targets, filtered_G)
all_cluster_names = {m["cluster_id"]: f"{m['short_label']} ({m['member_count']} targets)" for m in meta_nodes}

expanded_ids = set()
if "Hybrid" in view_mode:
    selected_clusters = st.sidebar.multiselect(
        "Select Meta-Nodes to Expand (Drill-Down):",
        options=list(all_cluster_names.keys()),
        format_func=lambda k: all_cluster_names[k],
        default=list(all_cluster_names.keys())[:2] if meta_nodes else []
    )
    expanded_ids = set(selected_clusters)
elif "Full" in view_mode:
    expanded_ids = set(all_cluster_names.keys())

# Build the display graph according to abstraction level
display_G = BiologicalDataAbstractor.build_hierarchical_meta_graph(
    filtered_G, meta_nodes, expanded_cluster_ids=expanded_ids
)

# --- MAIN CONTENT AREA ---
st.markdown("<div class='main-title'>🧬 NetPhAn Interactive Visualizer</div>", unsafe_allow_html=True)
st.markdown(
    "<div class='sub-title'>Automated Data-Abstracting (GO & Pathways) • Quality Confidence Gatekeeper • CytoHubba 11 Algorithms • NetworkAnalyzer</div>",
    unsafe_allow_html=True
)

# Overview Metrics Row
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Target Proteins", f"{len(filtered_targets)}", delta=f"-{audit['rejected_targets_prob']} low-prob")
c2.metric("Biological Meta-Nodes", f"{len(meta_nodes)}", delta="Abstracted")
c3.metric("Network Nodes", f"{display_G.number_of_nodes()}", delta=f"{len(expanded_ids)} clusters expanded")
c4.metric("Network Edges", f"{display_G.number_of_edges()}")
c5.metric("Signal-to-Noise", f"{audit['signal_to_noise_ratio']}x", delta="High Confidence")

# Main Tabs (Updated with Single SMILES, Target Intersections, D-C-T-D, PPI, and Pathway Enrichment)
tab_single, tab_physics, tab_plotly, tab_intersect, tab_dctd_ppi, tab_pathway_p, tab_cytohubba, tab_analyzer, tab_clusters, tab_lineages, tab_audit, tab_data, tab_reset = st.tabs([
    "🔬 Single SMILES Network Analysis",
    "🕸️ Physics Network (Pyvis / Vis.js)",
    "📊 Plotly 2D & Sunburst",
    "🎯 Target Intersections (Venn & UpSet)",
    "🌐 D-C-T-D & PPI Networks",
    "📊 Pathway Enrichment (Bubble, Bar, Chord)",
    "🎯 CytoHubba (11 Hub Algorithms)",
    "📈 NetworkAnalyzer (Statistics)",
    "🧬 Meta-Node Clusters & Pathways",
    "🔗 Context Enrichment (Unified Lineage)",
    "🛡️ Quality Gatekeeper Analytics",
    "📋 Filtered Targets",
    "🔄 Reset Session"
])

# --- TAB 0: SINGLE SMILES NETWORK ANALYSIS ---
with tab_single:
    st.markdown("### 🔬 Single Molecule SMILES Network Analysis")
    st.markdown(
        "Directly input or select a chemical compound's SMILES string to dynamically predict reverse pharmacological targets, "
        "characterize agonist (+) vs. antagonist (-) efficacy directionality, compute in-silico ADMET properties, "
        "and explore its dedicated interactome network graph."
    )

    col_s1, col_s2, col_s3 = st.columns([2, 3, 2])
    with col_s1:
        tab_preset = st.selectbox(
            "Quick Molecule Presets:",
            [
                "Aspirin (Anti-inflammatory / COX inhibitor)",
                "Quercetin (Flavonoid antioxidant / Multi-kinase)",
                "Curcumin (Polyphenol anti-inflammatory)",
                "Resveratrol (Sirtuin activator / Polyphenol)",
                "Metformin (Antidiabetic / AMPK activator)",
                "Salbutamol (Beta-2 adrenergic agonist)",
                "Custom SMILES"
            ],
            key="tab_preset_sel"
        )

    tab_preset_map = {
        "Aspirin": ("Aspirin", "CC(=O)Oc1ccccc1C(=O)O"),
        "Quercetin": ("Quercetin", "O=C1C(O)=C(c2ccc(O)c(O)c2)Oc2cc(O)cc(O)c12"),
        "Curcumin": ("Curcumin", "O=C(/C=C/c1ccc(O)c(OC)c1)CC(=O)/C=C/c1ccc(O)c(OC)c1"),
        "Resveratrol": ("Resveratrol", "Oc1ccc(/C=C/c2cc(O)cc(O)c2)cc1"),
        "Metformin": ("Metformin", "CN(C)C(=N)NC(=N)N"),
        "Salbutamol": ("Salbutamol", "CC(C)(C)NCC(c1ccc(c(c1)CO)O)O")
    }

    t_def_name = "Aspirin"
    t_def_smi = "CC(=O)Oc1ccccc1C(=O)O"
    for k, v in tab_preset_map.items():
        if k in tab_preset:
            t_def_name, t_def_smi = v
            break

    with col_s2:
        t_lig_name = st.text_input("Compound Name:", value=t_def_name, key="tab_single_name")
        t_smiles = st.text_input("SMILES String:", value=t_def_smi, key="tab_single_smiles")

    with col_s3:
        t_species = st.selectbox(
            "Organism Proteome:",
            ["Homo sapiens (Human)", "Mus musculus (Mouse)", "Rattus norvegicus (Rat)"],
            key="tab_single_species"
        )
        t_prob_cut = st.slider("Min Target Probability:", 0.30, 0.95, 0.50, 0.05, key="tab_single_prob")

    col_opt1, col_opt2 = st.columns([2, 3])
    with col_opt1:
        t_include_ppi = st.checkbox("Include STRING PPI Interactor Edges", value=True, key="tab_single_ppi_chk")
        t_ppi_score = st.slider("Min STRING Score:", 150, 900, 700, 50, key="tab_single_ppi_slider") if t_include_ppi else 700
    with col_opt2:
        btn_run_tab_single = st.button("🚀 Analyze Molecule & Generate Network", type="primary", use_container_width=True, key="btn_run_tab_single")

    # Run or retrieve single analysis
    if "current_single_results" not in st.session_state or btn_run_tab_single:
        with st.spinner(f"Predicting reverse targets and functional efficacy for {t_lig_name}..."):
            t_targets, t_G, t_admet = predict_single_smiles_network(
                t_smiles, ligand_name=t_lig_name, min_prob=t_prob_cut, min_string_score=t_ppi_score, enable_ppi=t_include_ppi
            )
            st.session_state["current_single_results"] = {
                "name": t_lig_name,
                "smiles": t_smiles,
                "targets": t_targets,
                "graph": t_G,
                "admet": t_admet
            }

    cur_single = st.session_state.get("current_single_results", {})
    t_targets = cur_single.get("targets", [])
    t_G = cur_single.get("graph", nx.Graph())
    t_admet = cur_single.get("admet", {})

    if "Error" in t_admet:
        st.error(f"❌ {t_admet['Error']}")
    else:
        # Chemical Profile & ADMET Cards
        st.markdown("#### 🧪 Chemical Profile & In-Silico ADMET Drug-Likeness")
        a1, a2, a3, a4, a5, a6 = st.columns(6)
        a1.metric("Formula", str(t_admet.get("Formula", "N/A")))
        a2.metric("Mol. Weight", f"{t_admet.get('MW', 0.0)} g/mol")
        a3.metric("LogP (Lipophilicity)", f"{t_admet.get('LogP', 0.0)}")
        a4.metric("TPSA", f"{t_admet.get('TPSA', 0.0)} Å²")
        a5.metric("H-Donors / Acceptors", f"{t_admet.get('HBD', 0)} / {t_admet.get('HBA', 0)}")
        lip_pass = t_admet.get("Lipinski_Pass", True)
        a6.metric("Lipinski Rule of 5", "Pass ✅" if lip_pass else "Fail ⚠️", delta=f"{t_admet.get('Lipinski_Violations', 0)} violations")

        # Network Summary Metrics
        st.markdown("#### 🌐 Target Interactome & Directionality Summary")
        m1, m2, m3, m4, m5 = st.columns(5)
        act_cnt = sum(1 for t in t_targets if t.get("Directionality_Sign") == "+")
        inh_cnt = sum(1 for t in t_targets if t.get("Directionality_Sign") == "-")
        ppi_edges_cnt = sum(1 for u, v, d in t_G.edges(data=True) if d.get("type") == "PPI")
        m1.metric("Predicted Targets", f"{len(t_targets)}")
        m2.metric("Activation (+) Targets", f"{act_cnt}", delta="Agonists / Activators")
        m3.metric("Inhibition (-) Targets", f"{inh_cnt}", delta="Antagonists / Inhibitors")
        m4.metric("PPI Edges", f"{ppi_edges_cnt}", delta="STRING Interactome")
        avg_prob = np.mean([float(t.get("Probability_Score", 0)) for t in t_targets]) if t_targets else 0.0
        m5.metric("Avg Binding Prob.", f"{avg_prob:.2f}", delta="Confidence")

        # Interactive Pyvis Canvas for Single Molecule
        st.markdown("#### ⚛️ Interactive Single-Molecule Physics Network")
        st.caption("Drag nodes to rearrange, zoom in/out with mouse scroll. Color coding: 🟢 Green = Activation (+), 🔴 Red = Inhibition (-), 🟡 Gold = Molecule, ⚪ Gray = PPI Edges.")

        with tempfile.NamedTemporaryFile(suffix=".html", delete=False) as tmp_single_file:
            tmp_single_html = tmp_single_file.name

        try:
            s_meta = BiologicalDataAbstractor.group_targets_into_meta_nodes(t_targets, t_G)
        except Exception:
            s_meta = []

        InteractiveWebVisualizer.generate_pyvis_network_html(
            t_G,
            tmp_single_html,
            meta_nodes=s_meta,
            height="650px",
            layout_name="Prefuse Force-Directed (Spring Clustering)",
            color_by_degree=False,
            physics_enabled=True
        )

        with open(tmp_single_html, "r", encoding="utf-8") as f:
            single_html_content = f.read()

        components.html(single_html_content, height=680, scrolling=True)

        try:
            os.remove(tmp_single_html)
        except Exception:
            pass

        # Targets Table
        st.markdown("#### 📋 Target Predictions & Functional Efficacy Table")
        if t_targets:
            df_single_tgts = pd.DataFrame(t_targets)
            show_cols = [
                "Gene_Symbol", "Protein_Name", "Target_Class", "Probability_Score",
                "Directionality", "Efficacy_Score", "Functional_Mechanism", "Associated_Disease"
            ]
            avail_s_cols = [c for c in show_cols if c in df_single_tgts.columns]
            st.dataframe(df_single_tgts[avail_s_cols], use_container_width=True, hide_index=True)

            # Action / Export Buttons
            btn_c1, btn_c2, btn_c3, btn_c4 = st.columns(4)
            with btn_c1:
                csv_data = df_single_tgts.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="📥 Download Targets (.csv)",
                    data=csv_data,
                    file_name=f"{cur_single.get('name', 'Compound')}_Targets.csv",
                    mime="text/csv",
                    use_container_width=True
                )
            with btn_c2:
                import io
                excel_buffer = io.BytesIO()
                with pd.ExcelWriter(excel_buffer, engine="openpyxl") as writer:
                    df_single_tgts.to_excel(writer, sheet_name="Targets", index=False)
                    pd.DataFrame([t_admet]).to_excel(writer, sheet_name="ADMET", index=False)
                st.download_button(
                    label="📥 Download Excel Report (.xlsx)",
                    data=excel_buffer.getvalue(),
                    file_name=f"{cur_single.get('name', 'Compound')}_Network_Report.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    use_container_width=True
                )
            with btn_c3:
                st.download_button(
                    label="🌐 Download Network (.html)",
                    data=single_html_content,
                    file_name=f"{cur_single.get('name', 'Compound')}_Network.html",
                    mime="text/html",
                    use_container_width=True
                )
            with btn_c4:
                if st.button("🌟 Promote to Full Dashboard", use_container_width=True, help="Populate all 11 other dashboard tabs (CytoHubba, Pathway Enrichment, Sunburst, etc.) with this single molecule"):
                    st.session_state["promoted_single_targets"] = t_targets
                    st.session_state["promoted_single_graph"] = t_G
                    st.session_state["promoted_single_name"] = cur_single.get("name", "Compound")
                    st.session_state["promoted_single_status"] = f"Single Molecule: {cur_single.get('name', 'Compound')}"
                    st.success(f"Promoted {cur_single.get('name')} to main dashboard! Check other tabs.")
                    st.rerun()

# --- TAB 1: PYVIS INTERACTIVE PHYSICS NETWORK ---
with tab_physics:
    st.markdown(
        f"**Layout:** `{selected_layout}` | **Coloring:** `{'Degree Continuous' if color_by_degree else 'Cluster Color'}` | "
        f"**Displaying:** {display_G.number_of_nodes()} nodes and {display_G.number_of_edges()} edges. "
        "Drag nodes to rearrange, use scroll wheel to zoom, and hover over Meta-Nodes or Targets for rich annotations."
    )

    with tempfile.NamedTemporaryFile(suffix=".html", delete=False) as tmp_file:
        tmp_html_path = tmp_file.name

    InteractiveWebVisualizer.generate_pyvis_network_html(
        display_G,
        tmp_html_path,
        meta_nodes=meta_nodes,
        height="720px",
        layout_name=selected_layout,
        color_by_degree=color_by_degree,
        physics_enabled=True
    )

    with open(tmp_html_path, "r", encoding="utf-8") as f:
        html_content = f.read()

    components.html(html_content, height=750, scrolling=True)

    try:
        os.remove(tmp_html_path)
    except Exception:
        pass

# --- TAB 2: PLOTLY 2D & SUNBURST ---
with tab_plotly:
    col_p1, col_p2 = st.columns([3, 2])
    with col_p1:
        fig_net = InteractiveWebVisualizer.create_plotly_network_figure(
            display_G,
            title=f"Plotly Network Graph ({selected_layout})",
            layout_name=selected_layout,
            color_by_degree=color_by_degree
        )
        st.plotly_chart(fig_net, use_container_width=True)

    with col_p2:
        if meta_nodes:
            fig_sunburst = InteractiveWebVisualizer.create_plotly_sunburst(meta_nodes)
            st.plotly_chart(fig_sunburst, use_container_width=True)

# --- TAB: TARGET INTERSECTIONS (VENN & UPSET) ---
with tab_intersect:
    st.markdown("### 🎯 Target Intersection Plots")
    st.caption(
        "Identify overlapping targets between bioactive compounds (e.g. Traditional Chinese Medicine herbs/compounds) "
        "and target disease profiles to reveal core therapeutic targets."
    )

    all_raw_compounds = sorted(list(set(str(t.get("Ligand", "Compound")).strip() for t in filtered_targets if t.get("Ligand"))))

    col_i1, col_i2, col_i3 = st.columns([1.5, 2, 1.5])
    with col_i1:
        plot_type_intersect = st.radio(
            "Plot Type:",
            ["Venn Diagram (2-3 Sets)", "UpSet Plot (Scalable Multi-Set)"],
            help="Venn diagrams show overlapping circles (2-3 datasets). UpSet plots scale cleanly to >4 or 5 datasets."
        )
    with col_i2:
        default_comps = all_raw_compounds[:3] if len(all_raw_compounds) >= 3 else all_raw_compounds
        selected_comps = st.multiselect(
            "Select Compounds / Datasets to Compare:",
            options=all_raw_compounds,
            default=default_comps,
            help="Select bioactive compounds to assess target overlap"
        )
    with col_i3:
        include_disease = st.checkbox("Include Disease Profile", value=True)
        disease_names = list(TargetIntersectionEngine.BENCHMARK_DISEASE_PROFILES.keys())
        selected_dis = st.selectbox("Disease Profile:", options=disease_names, index=0) if include_disease else None

    # Filter target records to selected compounds
    active_records = [t for t in filtered_targets if str(t.get("Ligand", "")).strip() in selected_comps]

    # Extract sets
    sets_dict = TargetIntersectionEngine.extract_sets_from_records(
        active_records,
        group_by="Ligand",
        include_disease=include_disease,
        selected_disease=selected_dis
    )

    if sets_dict and len(sets_dict) >= 2:
        stats_inter = TargetIntersectionEngine.compute_intersections(sets_dict)

        m_col1, m_col2, m_col3 = st.columns(3)
        m_col1.metric("Compared Datasets", f"{len(sets_dict)}")
        m_col2.metric("Total Unique Targets", f"{stats_inter['total_unique_genes']}")
        m_col3.metric("Common to ALL Sets", f"{stats_inter['common_all_count']}", delta="Core Overlap Targets")

        if "Venn" in plot_type_intersect:
            col_v1, col_v2 = st.columns([3, 2])
            with col_v1:
                fig_venn = TargetIntersectionEngine.plot_venn_matplotlib(
                    sets_dict,
                    title=f"Common Target Genes ({' vs '.join(list(sets_dict.keys())[:3])})"
                )
                st.pyplot(fig_venn)

                with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp_img:
                    fig_venn.savefig(tmp_img.name, dpi=600, bbox_inches="tight")
                    tmp_img_path = tmp_img.name
                with open(tmp_img_path, "rb") as f_img:
                    st.download_button(
                        label="📥 Download Publication Venn Diagram (600 DPI PNG)",
                        data=f_img.read(),
                        file_name="Target_Intersection_Venn_600DPI.png",
                        mime="image/png"
                    )
                try:
                    os.remove(tmp_img_path)
                except Exception:
                    pass

            with col_v2:
                fig_plotly_venn = TargetIntersectionEngine.plot_venn_plotly(sets_dict)
                st.plotly_chart(fig_plotly_venn, use_container_width=True)

        else:
            col_u1, col_u2 = st.columns([1, 1])
            with col_u1:
                st.markdown("#### 📊 Publication UpSet Plot (Matplotlib 600 DPI)")
                fig_upset = TargetIntersectionEngine.plot_upset_matplotlib(
                    sets_dict,
                    title="Target Intersection UpSet Plot (Scaled Overlap Matrix)"
                )
                st.pyplot(fig_upset)

                with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp_img:
                    fig_upset.savefig(tmp_img.name, dpi=600, bbox_inches="tight")
                    tmp_img_path = tmp_img.name
                with open(tmp_img_path, "rb") as f_img:
                    st.download_button(
                        label="📥 Download Publication UpSet Plot (600 DPI PNG)",
                        data=f_img.read(),
                        file_name="Target_Intersection_UpSet_600DPI.png",
                        mime="image/png"
                    )
                try:
                    os.remove(tmp_img_path)
                except Exception:
                    pass

            with col_u2:
                st.markdown("#### 🔍 Interactive UpSet Explorer (Plotly)")
                fig_plotly_upset = TargetIntersectionEngine.plot_upset_plotly(sets_dict)
                st.plotly_chart(fig_plotly_upset, use_container_width=True)

        st.markdown("---")
        st.markdown("#### 📋 Core Overlapping Therapeutic Target Genes")
        if stats_inter["common_all_count"] > 0:
            common_targets_list = stats_inter["common_all_genes"]
            common_records = [t for t in filtered_targets if str(t.get("Gene_Symbol", "")).strip().upper() in set(common_targets_list)]
            if common_records:
                df_common = pd.DataFrame(common_records)[
                    ["Gene_Symbol", "Protein_Name", "Target_Class", "Probability_Score", "Directionality", "Associated_Disease"]
                ].drop_duplicates(subset=["Gene_Symbol"])
                st.dataframe(df_common, use_container_width=True, hide_index=True)

                csv_common = df_common.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="📥 Download Common Overlapping Targets (.csv)",
                    data=csv_common,
                    file_name="Common_Overlapping_Targets.csv",
                    mime="text/csv"
                )
            else:
                st.info(f"Common Target Genes: {', '.join(common_targets_list)}")
        else:
            st.info("No single target is shared by all selected sets simultaneously. Check pairwise intersections in the plot above.")
    else:
        st.warning("Please select at least 2 compounds / datasets or enable the disease profile to compute target intersections.")

# --- TAB: INTERACTION & TOPOLOGY NETWORKS (D-C-T-D & PPI) ---
with tab_dctd_ppi:
    st.markdown("### 🌐 Interaction & Topology Network Graphs")
    st.caption(
        "Publication-grade graph visualizations representing molecules as nodes and interactions as edges. "
        "Supports bipartite/multipartite Drug–Compound–Target–Disease (D-C-T-D) networks and Protein-Protein Interaction (PPI) hub networks."
    )

    net_mode = st.radio(
        "Network Mode:",
        [
            "1. Drug–Compound–Target–Disease (D-C-T-D) Network",
            "2. Protein-Protein Interaction (PPI) Network & Hubs"
        ],
        horizontal=True
    )

    if "D-C-T-D" in net_mode:
        col_d1, col_d2, col_d3 = st.columns([1.5, 1.5, 1])
        with col_d1:
            dctd_layout = st.selectbox(
                "Layout Arrangement:",
                ["Multipartite (4-Tier Flow)", "Circular Concentric (Herb Outer -> Disease Inner)", "Prefuse Force-Directed"]
            )
            layout_key = "multipartite" if "Multipartite" in dctd_layout else ("circular" if "Circular" in dctd_layout else "force")
        with col_d2:
            herb_name_input = st.text_input("Herb / Drug Formulation Name:", value="Herbal Extract / TCM")
        with col_d3:
            max_dctd_targets = st.slider("Max Targets to Display:", min_value=10, max_value=80, value=30, step=5)

        dctd_records = filtered_targets[:max_dctd_targets]
        G_dctd = InteractionTopologyEngine.build_dctd_network(
            dctd_records,
            default_herb=herb_name_input
        )

        st.markdown(
            f"**Displaying:** {G_dctd.number_of_nodes()} nodes "
            f"(Herbs, Active Compounds, Protein Targets, Indications) and {G_dctd.number_of_edges()} interaction edges."
        )

        col_g1, col_g2 = st.columns([3, 2])
        with col_g1:
            fig_dctd_plotly = InteractionTopologyEngine.plot_dctd_plotly(
                G_dctd,
                layout=layout_key,
                title=f"Drug–Compound–Target–Disease Network ({dctd_layout})"
            )
            st.plotly_chart(fig_dctd_plotly, use_container_width=True)
        with col_g2:
            fig_dctd_mpl = InteractionTopologyEngine.plot_dctd_matplotlib(
                G_dctd,
                layout=layout_key,
                title="D-C-T-D Network (Publication Grade)"
            )
            st.pyplot(fig_dctd_mpl)

            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp_img:
                fig_dctd_mpl.savefig(tmp_img.name, dpi=600, bbox_inches="tight")
                tmp_img_path = tmp_img.name
            with open(tmp_img_path, "rb") as f_img:
                st.download_button(
                    label="📥 Download Publication D-C-T-D Network (600 DPI PNG)",
                    data=f_img.read(),
                    file_name="Drug_Compound_Target_Disease_Network_600DPI.png",
                    mime="image/png"
                )
            try:
                os.remove(tmp_img_path)
            except Exception:
                pass

    else:
        col_p1, col_p2, col_p3 = st.columns([1.5, 1.5, 1])
        with col_p1:
            ppi_layout = st.selectbox(
                "PPI Layout Arrangement:",
                ["Prefuse Force-Directed (Functional Clusters)", "Circular Layout (Attribute Ring)"]
            )
            ppi_layout_key = "circular" if "Circular" in ppi_layout else "force"
        with col_p2:
            ppi_score_thresh = st.select_slider(
                "STRING Interaction Confidence:",
                options=[150, 400, 700, 900],
                value=400,
                format_func=lambda x: f"{x} ({'Low' if x==150 else ('Medium' if x==400 else ('High' if x==700 else 'Highest'))})"
            )
        with col_p3:
            max_ppi_nodes = st.slider("Max Targets in PPI:", min_value=10, max_value=60, value=25, step=5)

        tgt_genes = [str(t.get("Gene_Symbol", "")).strip().upper() for t in filtered_targets if t.get("Gene_Symbol")]
        tgt_genes = sorted(list(set(tgt_genes)))[:max_ppi_nodes]

        G_ppi = InteractionTopologyEngine.build_ppi_network(
            tgt_genes,
            string_score=ppi_score_thresh,
            species=9606
        )

        st.markdown(
            f"**Interactome Status:** {G_ppi.number_of_nodes()} target proteins and {G_ppi.number_of_edges()} high-confidence physical/functional interactions. "
            "Node size & color reflect topological degree / betweenness centrality to identify hub proteins."
        )

        col_pi1, col_pi2 = st.columns([3, 2])
        with col_pi1:
            fig_ppi_plotly = InteractionTopologyEngine.plot_ppi_plotly(
                G_ppi,
                layout=ppi_layout_key,
                title=f"Protein-Protein Interaction Network ({ppi_layout})"
            )
            st.plotly_chart(fig_ppi_plotly, use_container_width=True)
        with col_pi2:
            fig_ppi_mpl = InteractionTopologyEngine.plot_ppi_matplotlib(
                G_ppi,
                layout=ppi_layout_key,
                title="PPI Network & Hub Targets (Publication Grade)"
            )
            st.pyplot(fig_ppi_mpl)

            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp_img:
                fig_ppi_mpl.savefig(tmp_img.name, dpi=600, bbox_inches="tight")
                tmp_img_path = tmp_img.name
            with open(tmp_img_path, "rb") as f_img:
                st.download_button(
                    label="📥 Download Publication PPI Network (600 DPI PNG)",
                    data=f_img.read(),
                    file_name="PPI_Hub_Network_600DPI.png",
                    mime="image/png"
                )
            try:
                os.remove(tmp_img_path)
            except Exception:
                pass

# --- TAB: PATHWAY ENRICHMENT PLOTS (BUBBLE, BAR & CHORD) ---
with tab_pathway_p:
    st.markdown("### 📊 Pathway Enrichment Plots")
    st.caption(
        "Define biological actions and signaling pathways (KEGG and Gene Ontology) of the identified target genes. "
        "Generates publication-standard **Bubble Plots**, **Bar Charts**, and **Circular Chord Diagrams**."
    )

    enrich_mode = st.radio(
        "Enrichment Plot Type:",
        [
            "1. Bubble Plot (Enrichment Factor & Gene Ratio)",
            "2. Bar Chart (Top Enriched Pathways Ranking)",
            "3. Chord Diagram (Compound/Target – Pathway Many-to-Many)"
        ],
        horizontal=True
    )

    col_ep1, col_ep2, col_ep3 = st.columns([1.5, 1.5, 1])
    with col_ep1:
        top_n_pways = st.slider("Screen Top N Pathways:", min_value=5, max_value=25, value=12, step=1)
    with col_ep2:
        bubble_x_metric = st.selectbox("X-Axis Metric (Bubble Plot):", ["Gene_Ratio", "Enrichment_Factor"])
    with col_ep3:
        sig_metric = st.selectbox("Significance Gradient:", ["p_value", "FDR"])

    target_genes_list = [str(t.get("Gene_Symbol", "")).strip().upper() for t in filtered_targets if t.get("Gene_Symbol")]
    df_enrich = PathwayEnrichmentEngine.perform_enrichment(target_genes_list)

    if not df_enrich.empty:
        total_pways = len(df_enrich)
        sig_pways = len(df_enrich[df_enrich["p_value"] < 0.05])
        st.markdown(f"**Enrichment Summary:** Identified **{total_pways}** associated pathways (**{sig_pways}** statistically significant at p < 0.05).")

        if "Bubble" in enrich_mode:
            col_b1, col_b2 = st.columns([3, 2])
            with col_b1:
                fig_bubble_plotly = PathwayEnrichmentEngine.plot_bubble_plotly(
                    df_enrich,
                    top_n=top_n_pways,
                    x_metric=bubble_x_metric,
                    color_metric=sig_metric
                )
                st.plotly_chart(fig_bubble_plotly, use_container_width=True)
            with col_b2:
                fig_bubble_mpl = PathwayEnrichmentEngine.plot_bubble_matplotlib(
                    df_enrich,
                    top_n=top_n_pways,
                    x_metric=bubble_x_metric,
                    color_metric=sig_metric,
                    title="KEGG / GO Pathway Enrichment (Bubble Plot)"
                )
                st.pyplot(fig_bubble_mpl)

                with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp_img:
                    fig_bubble_mpl.savefig(tmp_img.name, dpi=600, bbox_inches="tight")
                    tmp_img_path = tmp_img.name
                with open(tmp_img_path, "rb") as f_img:
                    st.download_button(
                        label="📥 Download Publication Bubble Plot (600 DPI PNG)",
                        data=f_img.read(),
                        file_name="Pathway_Enrichment_Bubble_600DPI.png",
                        mime="image/png"
                    )
                try:
                    os.remove(tmp_img_path)
                except Exception:
                    pass

        elif "Bar" in enrich_mode:
            col_br1, col_br2 = st.columns([3, 2])
            with col_br1:
                fig_bar_plotly = PathwayEnrichmentEngine.plot_bar_plotly(
                    df_enrich,
                    top_n=top_n_pways,
                    sort_by="-log10(p_value)"
                )
                st.plotly_chart(fig_bar_plotly, use_container_width=True)
            with col_br2:
                fig_bar_mpl = PathwayEnrichmentEngine.plot_bar_matplotlib(
                    df_enrich,
                    top_n=top_n_pways,
                    sort_by="-log10(p_value)",
                    title="Top Enriched Biological Pathways"
                )
                st.pyplot(fig_bar_mpl)

                with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp_img:
                    fig_bar_mpl.savefig(tmp_img.name, dpi=600, bbox_inches="tight")
                    tmp_img_path = tmp_img.name
                with open(tmp_img_path, "rb") as f_img:
                    st.download_button(
                        label="📥 Download Publication Bar Chart (600 DPI PNG)",
                        data=f_img.read(),
                        file_name="Pathway_Enrichment_Bar_600DPI.png",
                        mime="image/png"
                    )
                try:
                    os.remove(tmp_img_path)
                except Exception:
                    pass

        else:
            col_ch1, col_ch2 = st.columns([1, 1])
            with col_ch1:
                st.markdown("#### 🔍 Interactive Target – Pathway Chord Explorer (Plotly)")
                fig_chord_plotly = PathwayEnrichmentEngine.plot_chord_plotly(
                    df_enrich,
                    filtered_targets,
                    top_pathways=min(8, top_n_pways),
                    title="Compound / Target – Pathway Chord Diagram"
                )
                st.plotly_chart(fig_chord_plotly, use_container_width=True)
            with col_ch2:
                st.markdown("#### 📊 Publication Chord Diagram (Matplotlib 600 DPI)")
                fig_chord_mpl = PathwayEnrichmentEngine.plot_chord_matplotlib(
                    df_enrich,
                    filtered_targets,
                    top_pathways=min(8, top_n_pways),
                    title="Target – Pathway Chord Diagram"
                )
                st.pyplot(fig_chord_mpl)

                with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp_img:
                    fig_chord_mpl.savefig(tmp_img.name, dpi=600, bbox_inches="tight")
                    tmp_img_path = tmp_img.name
                with open(tmp_img_path, "rb") as f_img:
                    st.download_button(
                        label="📥 Download Publication Chord Diagram (600 DPI PNG)",
                        data=f_img.read(),
                        file_name="Pathway_Target_Chord_Diagram_600DPI.png",
                        mime="image/png"
                    )
                try:
                    os.remove(tmp_img_path)
                except Exception:
                    pass

        st.markdown("---")
        st.markdown("#### 📋 Comprehensive Pathway Enrichment Table")
        pway_table_cols = ["Pathway_ID", "Pathway_Name", "Category", "Gene_Count", "Gene_Ratio", "Enrichment_Factor", "p_value", "FDR", "Genes_Str"]
        df_show = df_enrich[[c for c in pway_table_cols if c in df_enrich.columns]]
        st.dataframe(df_show, use_container_width=True, hide_index=True)

        csv_pways = df_show.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="📥 Download Pathway Enrichment Dataset (.csv)",
            data=csv_pways,
            file_name="Pathway_Enrichment_Analysis.csv",
            mime="text/csv"
        )
    else:
        st.warning("No pathways were enriched with the current set of filtered target genes.")

# --- TAB 3: CYTOHUBBA CORE THERAPEUTIC TARGET SCREENING ---
with tab_cytohubba:
    st.markdown("### 🎯 CytoHubba: Core Therapeutic Target Screening")
    st.caption(
        "Screens hub genes and main drug targets using all **11 topological algorithms** from CytoHubba: "
        "**Degree, Betweenness Centrality, Closeness Centrality, MCC, MNC, DMNC, Bottleneck, EPC, Stress, Radiality, and EcCentricity**."
    )

    cyto_col1, cyto_col2, cyto_col3 = st.columns([2, 1, 1])
    with cyto_col1:
        selected_alg = st.selectbox(
            "Primary Hub Screening Algorithm:",
            [
                "MCC (Maximal Clique Centrality - Recommended)",
                "Consensus Rank (Multi-Algorithm Consensus)",
                "Degree (Direct Connections)",
                "Betweenness (Information Bottleneck)",
                "Closeness (Shortest Distance to all Nodes)",
                "MNC (Maximum Neighborhood Component)",
                "DMNC (Density of Maximum Neighborhood Component)",
                "Bottleneck (Key Pathway Intersection)",
                "EPC (Edge Percolated Component)",
                "Stress Centrality (Total Shortest Paths)",
                "Radiality (Component Diameter Radial Centrality)",
                "EcCentricity (Maximum Inverted Distance)"
            ]
        )
        # Extract clean algorithm name
        alg_clean = selected_alg.split()[0].replace("(Maximal", "").strip()
        if "Consensus" in selected_alg:
            alg_clean = "Consensus_Rank"

    with cyto_col2:
        top_hubs_count = st.slider("Screen Top N Hub Targets:", min_value=5, max_value=50, value=15, step=5)

    with cyto_col3:
        target_only_check = st.checkbox("Only Target Proteins (Exclude Ligands)", value=True)

    # Compute full CytoHubba metrics & ranks
    cyto_df = CytoHubbaEngine.build_cytohubba_dataframe(display_G, target_only=target_only_check)

    if not cyto_df.empty:
        sort_by_col = "Consensus_Rank" if alg_clean == "Consensus_Rank" else f"{alg_clean}_Rank"
        if sort_by_col in cyto_df.columns:
            cyto_df_sorted = cyto_df.sort_values(by=[sort_by_col, "Consensus_Rank"], ascending=True).reset_index(drop=True)
        else:
            cyto_df_sorted = cyto_df

        # Display Top Hubs Bar Chart
        if "MCC" in cyto_df_sorted.columns:
            st.plotly_chart(
                InteractiveWebVisualizer.create_cytohubba_chart(cyto_df_sorted, top_n=top_hubs_count),
                use_container_width=True
            )

        st.markdown(f"#### 📋 Top {top_hubs_count} Screened Core Therapeutic Targets ({alg_clean})")

        # Columns to display in summary view
        main_cols = [
            "Target", "Consensus_Rank", "MCC_Rank", "Degree_Rank", "Betweenness_Rank",
            "Degree", "MCC", "Betweenness", "Closeness", "MNC", "DMNC", "Bottleneck",
            "EPC", "Stress", "Radiality", "EcCentricity", "Directionality", "Associated_Disease"
        ]
        available_cols = [c for c in main_cols if c in cyto_df_sorted.columns]

        st.dataframe(cyto_df_sorted[available_cols].head(top_hubs_count), use_container_width=True, hide_index=True)

        col_c1, col_c2 = st.columns(2)
        with col_c1:
            csv_cyto = cyto_df_sorted.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="📥 Download Full CytoHubba 11-Algorithm Dataset (.csv)",
                data=csv_cyto,
                file_name="CytoHubba_11_Algorithms_Target_Screening.csv",
                mime="text/csv",
                help="Exports complete scores and ranks for Degree, Betweenness, Closeness, MCC, MNC, DMNC, Bottleneck, EPC, Stress, Radiality, EcCentricity"
            )
        with col_c2:
            st.info(f"💡 **Top Core Hub Target:** `{cyto_df_sorted.iloc[0]['Target']}` (Rank #1 by {alg_clean})")
    else:
        st.warning("No targets available in the active graph to run CytoHubba analysis.")

# --- TAB 4: NETWORKANALYZER (STATISTICS & DISTRIBUTIONS) ---
with tab_analyzer:
    st.markdown("### 📈 NetworkAnalyzer: Basic Network Statistics & Distributions")
    st.caption("Standard graph structural parameters and distribution profiles (NetworkAnalyzer standard).")

    analyzer_results = NetworkAnalyzer.analyze_network(display_G)
    summary_stats = analyzer_results["summary"]

    # Key Statistics Metrics Row
    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Nodes", f"{summary_stats['number_of_nodes']}")
    m2.metric("Edges", f"{summary_stats['number_of_edges']}")
    m3.metric("Avg Degree", f"{summary_stats['avg_degree']}")
    m4.metric("Network Density", f"{summary_stats['network_density']}")
    m5.metric("Centralization", f"{summary_stats['network_centralization']}")
    m6.metric("Avg Clustering", f"{summary_stats['avg_clustering_coeff']}")

    m7, m8, m9, m10, m11, m12 = st.columns(6)
    m7.metric("Max Degree", f"{summary_stats['max_degree']}")
    m8.metric("Heterogeneity", f"{summary_stats['network_heterogeneity']}")
    m9.metric("Char. Path Length", f"{summary_stats['characteristic_path_length']}")
    m10.metric("Diameter", f"{summary_stats['network_diameter']}")
    m11.metric("Radius", f"{summary_stats['network_radius']}")
    m12.metric("Components", f"{summary_stats['connected_components_count']}")

    st.markdown("---")
    st.markdown("#### 📊 NetworkAnalyzer Structural Distributions")

    analyzer_figs = InteractiveWebVisualizer.create_network_analyzer_figures(analyzer_results)
    col_d1, col_d2, col_d3 = st.columns(3)

    with col_d1:
        if "degree_distribution" in analyzer_figs:
            st.plotly_chart(analyzer_figs["degree_distribution"], use_container_width=True)
    with col_d2:
        if "shortest_paths" in analyzer_figs:
            st.plotly_chart(analyzer_figs["shortest_paths"], use_container_width=True)
    with col_d3:
        if "clustering_vs_degree" in analyzer_figs:
            st.plotly_chart(analyzer_figs["clustering_vs_degree"], use_container_width=True)

    st.markdown("#### 📋 Detailed Network Statistics Summary")
    st.dataframe(NetworkAnalyzer.get_summary_dataframe(display_G), use_container_width=True, hide_index=True)

# --- TAB 3: META-NODE CLUSTERS & PATHWAYS ---
with tab_clusters:
    st.markdown("### 🧬 Hierarchical Meta-Nodes Summary (Gene Ontology & Pathways)")
    st.markdown("Even if 500+ proteins are imported, they are automatically structured into the primary biological modules below:")

    cluster_table = []
    for m in meta_nodes:
        cluster_table.append({
            "Meta-Node": m["short_label"],
            "Full Biological Pathway": m["name"],
            "Target Count": m["member_count"],
            "Gene Ontology (BP)": m["go_bp"],
            "Dominant Directionality": m["dominant_direction"],
            "Net Efficacy Score": f"{m['avg_efficacy_score']:+0.2f}",
            "Top Hub Gene": m["top_hub"]
        })

    st.dataframe(pd.DataFrame(cluster_table), use_container_width=True, hide_index=True)

    st.markdown("#### 🔬 Inspect Cluster Members")
    selected_meta = st.selectbox(
        "Choose a Meta-Node to inspect constituent proteins:",
        options=meta_nodes,
        format_func=lambda m: f"{m['name']} ({m['member_count']} targets)"
    )

    if selected_meta:
        c_left, c_right = st.columns([1, 2])
        with c_left:
            st.markdown(f"**Pathway:** {selected_meta['name']}")
            st.markdown(f"**Gene Ontology Process:** {selected_meta['go_bp']}")
            st.markdown(f"**Total Targets in Module:** {selected_meta['member_count']}")
            st.markdown(f"**Dominant Directionality:** {selected_meta['dominant_direction']}")
            st.markdown(f"**Average Efficacy Score:** {selected_meta['avg_efficacy_score']:+0.2f}")
            st.markdown(f"**Key Hub Target:** `{selected_meta['top_hub']}`")
        with c_right:
            st.markdown("**Member Proteins:**")
            m_df = pd.DataFrame(selected_meta["targets_data"])[
                ["Gene_Symbol", "Protein_Name", "Probability_Score", "Directionality", "Efficacy_Score", "UniProt_ID"]
            ] if selected_meta["targets_data"] else pd.DataFrame()
            if not m_df.empty:
                st.dataframe(m_df, use_container_width=True, hide_index=True)

# --- TAB 4: CONTEXT ENRICHMENT & UNIFIED LINEAGES ---
with tab_lineages:
    st.markdown("### 🔗 Automatic Context Enrichment: Unified Pharmacological Lineages")
    st.caption(
        "Direct background querying of **UniProt, ChEMBL, PubChem, and DisGeNET / Open Targets** "
        "without requiring third-party plugins. Produces the unified line: **Compound → Target → Interaction Score → Associated Disease**"
    )

    lineage_df = ContextEnrichmentEngine.build_lineage_dataframe(filtered_targets)

    if not lineage_df.empty:
        total_lineages = len(lineage_df)
        unique_mols = lineage_df["Compound"].nunique()
        unique_targets = lineage_df["Target"].nunique()
        high_conf_gda = len(lineage_df[lineage_df["GDA_Score"] >= 0.80])

        cl1, cl2, cl3, cl4 = st.columns(4)
        cl1.metric("Unified Lineages", f"{total_lineages}")
        cl2.metric("Molecules", f"{unique_mols}")
        cl3.metric("Targets", f"{unique_targets}")
        cl4.metric("High-GDA Indications", f"{high_conf_gda}", delta="Score ≥ 0.80")

        st.markdown("#### 🌟 Top Unified Lineages Showcase")
        st.caption("Visual inspection of high-probability compound-target-disease chains:")

        # Show top 5 lineage visual cards
        top_n = min(5, len(lineage_df))
        top_records = lineage_df.head(top_n).to_dict(orient="records")
        for rec in top_records:
            comp = rec["Compound"]
            tgt = rec["Target"]
            score = rec["Interaction_Score"]
            dis = rec["Associated_Disease"]
            umls = rec["Disease_UMLS_ID"]
            d_class = rec["Disease_Class"]
            gda = rec["GDA_Score"]

            card_html = (
                f"<div style='background: #1e272e; padding: 12px 18px; border-radius: 8px; "
                f"border-left: 5px solid #00d2d3; margin-bottom: 8px; font-family: monospace; font-size: 13.5px;'>"
                f"<span style='color: #f1c40f; font-weight: bold;'>{comp}</span> "
                f"<span style='color: #00d2d3; font-weight: bold;'> ➔ </span> "
                f"<span style='color: #3498db; font-weight: bold;'>{tgt}</span> "
                f"<span style='color: #00d2d3; font-weight: bold;'> ➔ </span> "
                f"<span style='color: #2ecc71; font-weight: bold;'>{score:.2f}</span> "
                f"<span style='color: #00d2d3; font-weight: bold;'> ➔ </span> "
                f"<span style='color: #e74c3c; font-weight: bold;'>{dis}</span> "
                f"<span style='color: #95a5a6; font-size: 11.5px; margin-left: 10px; font-family: sans-serif;'>"
                f"(UMLS: <code>{umls}</code> | Class: <em>{d_class}</em> | GDA: <b>{gda:.2f}</b>)"
                f"</span></div>"
            )
            st.markdown(card_html, unsafe_allow_html=True)

        st.markdown("---")
        st.markdown("#### 🔍 Filter & Search Lineage Records")

        search_col, score_col = st.columns([2, 1])
        with search_col:
            lineage_search = st.text_input(
                "Filter lineages by Molecule, Target, or Disease keyword:",
                placeholder="e.g. Quercetin, PTGS2, Arthritis, Neoplasm..."
            )
        with score_col:
            min_lineage_score = st.slider(
                "Min Interaction Score:",
                min_value=0.0, max_value=1.0, value=0.0, step=0.05
            )

        df_lineage_view = lineage_df[lineage_df["Interaction_Score"] >= min_lineage_score]
        if lineage_search:
            kw = lineage_search.strip().lower()
            df_lineage_view = df_lineage_view[
                df_lineage_view["Compound"].str.lower().str.contains(kw, na=False) |
                df_lineage_view["Target"].str.lower().str.contains(kw, na=False) |
                df_lineage_view["Associated_Disease"].str.lower().str.contains(kw, na=False) |
                df_lineage_view["Disease_Class"].str.lower().str.contains(kw, na=False)
            ]

        # Display table
        show_cols = [
            "Compound", "Target", "Interaction_Score", "Associated_Disease",
            "Disease_UMLS_ID", "Disease_Class", "GDA_Score", "Unified_Lineage"
        ]
        st.dataframe(df_lineage_view[show_cols], use_container_width=True, hide_index=True)

        # Download actions
        dl1, dl2 = st.columns(2)
        with dl1:
            raw_lines = "\n".join(df_lineage_view["Unified_Lineage"].tolist())
            st.download_button(
                label="📄 Download Unified Lineages (.txt)",
                data=raw_lines.encode("utf-8"),
                file_name="Unified_Lineages_Compound_Target_Disease.txt",
                mime="text/plain",
                help="Exports the clean line-by-line list: Compound → Target → Interaction Score → Associated Disease"
            )
        with dl2:
            csv_lineages = df_lineage_view.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="📥 Download Full Lineage Table (.csv)",
                data=csv_lineages,
                file_name="Context_Enrichment_Lineages.csv",
                mime="text/csv",
                help="Exports the complete tabular dataset with UMLS IDs, disease classifications, and scores"
            )
    else:
        st.warning("No target predictions available to compute context enrichment lineages.")

# --- TAB 5: QUALITY GATEKEEPER ANALYTICS ---
with tab_audit:
    st.markdown("### 🛡️ Quality & Confidence Filtering Diagnostics")
    st.markdown("Pre-render programmatic gatekeeper results preventing low-confidence artifact inclusion:")

    qa1, qa2, qa3, qa4 = st.columns(4)
    qa1.metric("Quality Rigor Score", f"{audit['quality_score']} / 100")
    qa2.metric("Target Probability Cutoff", f"≥ {audit['min_probability']}")
    qa3.metric("STRING Confidence Cutoff", f"≥ {audit['min_string_score']}")
    qa4.metric("Efficacy Confidence Cutoff", f"≥ {audit['min_efficacy_confidence']}")

    st.markdown("#### 📊 Noise Pruning Breakdown")
    prune_df = pd.DataFrame([
        {"Metric": "Target Predictions", "Raw Input": audit["raw_targets_count"], "Quality Passed": audit["passed_targets_count"], "Pruned Noise": audit["rejected_targets_prob"] + audit["rejected_targets_eff"], "Pruning %": f"{round(((audit['raw_targets_count']-audit['passed_targets_count'])/max(1, audit['raw_targets_count']))*100, 1)}%"},
        {"Metric": "Network Nodes", "Raw Input": audit["raw_nodes"], "Quality Passed": audit["passed_nodes"], "Pruned Noise": audit["pruned_nodes"], "Pruning %": f"{audit['node_pruning_pct']}%"},
        {"Metric": "Network Edges", "Raw Input": audit["raw_edges"], "Quality Passed": audit["passed_edges"], "Pruned Noise": audit["pruned_edges"], "Pruning %": f"{audit['edge_pruning_pct']}%"}
    ])
    st.dataframe(prune_df, use_container_width=True, hide_index=True)

    st.info(f"💡 **Gatekeeper Verdict:** {audit['status_text']} — Signal-to-Noise Ratio is **{audit['signal_to_noise_ratio']}x**.")

# --- TAB 6: FILTERED TARGETS ---
with tab_data:
    st.markdown("### 📋 Quality-Approved Target Dataset")
    if filtered_targets:
        df_display = pd.DataFrame(filtered_targets)
        cols_to_show = [c for c in ["Ligand", "Gene_Symbol", "Protein_Name", "Target_Class", "Probability_Score", "Directionality", "Efficacy_Score", "Associated_Disease", "Unified_Lineage", "UniProt_ID"] if c in df_display.columns]
        st.dataframe(df_display[cols_to_show], use_container_width=True, hide_index=True)

        col_d1, col_d2 = st.columns(2)
        with col_d1:
            csv_data = df_display.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📥 Download Filtered Targets (CSV)",
                data=csv_data,
                file_name="Quality_Filtered_Targets.csv",
                mime="text/csv"
            )

# --- TAB 12: RESET SESSION ---
with tab_reset:
    st.markdown("### 🔄 Reset Session & Clear Cache")
    st.info("Reset your session to clear all cached interactomes, uploaded datasets, and restore initial dashboard defaults.")
    col_r1, col_r2 = st.columns(2)
    with col_r1:
        if st.button("🔄 Clear Streamlit Cache & Rerun", type="primary", use_container_width=True):
            st.cache_data.clear()
            st.rerun()
    with col_r2:
        if st.button("🧹 Clear All Session State & Datasets", use_container_width=True):
            for k in list(st.session_state.keys()):
                del st.session_state[k]
            st.cache_data.clear()
            st.rerun()

