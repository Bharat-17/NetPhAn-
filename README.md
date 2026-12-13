# Network Pharmacology Platform (AI Edition)

## Overview
This platform is a comprehensive desktop application for Network Pharmacology and Systems Biology analysis of bioactive small molecules. It pairs multithreaded reverse screening and multi-omics data integration with an advanced **Interactive Network Visualizer**, graph topological screening, multi-species homology mapping, AI-driven structure embeddings, and functional efficacy prediction.

---

## Key Modules & Capabilities

### 1. Multi-Species Reverse Screening & Homology Mapping
- **Vertebrate Proteomes Supported**:
  - *Homo sapiens* (Human, NCBI TaxID: `9606`)
  - *Mus musculus* (Mouse, NCBI TaxID: `10090`)
  - *Rattus norvegicus* (Rat, NCBI TaxID: `10116`)
- **Species-Specific Targeting**: Restricts SwissTargetPrediction, STRING DB PPI networks, ChEMBL bioactivities, UniProt records, and Ensembl genomic coordinates to the selected organism.
- **Homology Mapping (Orthologs & Close Paralogs)**: Maps predicted targets across species (e.g. Mouse/Rat target $\leftrightarrow$ Human ortholog), calculating sequence identity percentage and orthology relationships.

### 2. AI-Driven Structure Embeddings & Scaffold-Hopping Engine
- **Beyond Rigid 2D/3D Fingerprints**: Traditional fingerprints (Morgan, MACCS) rely strictly on predefined substructure fragments and fail on novel scaffolds. The platform integrates deep continuous latent vector representations:
  - **ChemBERTa (RoBERTa Transformer)**: 384-dimensional dense semantic vectors pre-trained on 77 million SMILES strings (`deepchem/ChemBERTa-77M-MLM`).
  - **Molecular Graph Neural Networks (GNN)**: 256-dimensional graph-level vectors computed via PyTorch Geometric (`torch_geometric`) with atom/bond message passing and dual mean/max pooling.
- **Novel Scaffold Target Discovery**: Predicts biological targets for entirely novel scaffolds via continuous latent cosine similarity against target reference clusters.
- **Automated Scaffold-Hop Detection**: Flags chemotypes that have low 2D fingerprint similarity (< 0.40) but strong AI semantic latent alignment ($\ge 0.70$), highlighting breakthroughs in scaffold hopping.

### 3. Functional Efficacy Prediction (Agonist vs. Antagonist Directionality)
- **Beyond Binding Probability**: Classical reverse-screening only predicts *if* a ligand binds. The platform trains downstream machine learning classifiers on functional bioactivity assay data ($\text{EC}_{50}$ activation assays vs. $\text{IC}_{50}/K_B$ inhibition assays from ChEMBL & pharmacology benchmarks) to predict **explicit functional directionality**:
  - **Activation (+)**: Agonist, Partial Agonist, Activator, Positive Allosteric Modulator (PAM).
  - **Inhibition (-)**: Antagonist, Blocker, Inverse Agonist, Negative Allosteric Modulator (NAM).
- **Calibrated Continuous Efficacy Score**: Ranging from **-1.0** (Full Antagonist/Inhibitor) to **+1.0** (Full Agonist/Activator), providing quantitative confidence in pharmacology directionality.
- **Functional Network Interaction Mapping**:
  - Activation interactions: Mapped to vibrant green edges (`#27ae60`) and labeled as `Activation (+)`.
  - Inhibition interactions: Mapped to crimson red edges (`#c0392b`) and labeled as `Inhibition (-)`.

### 4. Comprehensive Target Analysis & Visualisation
- **Ranked Probability Scores**: Targets are ranked by a combined likelihood probability score (0.0 to 1.0 / 0% to 100%) integrating:
  1. 2D molecular fingerprint similarity (Tanimoto/Morgan against known reference actives).
  2. Experimental bioactivity potency from ChEMBL ($p\text{ChEMBL} = -\log_{10} \text{IC}_{50} / K_i$).
  3. SwissTargetPrediction likelihood scores.
- **Protein Family Distribution**: Automatically divides predicted targets into functional protein families:
  - G-protein coupled receptors (GPCRs)
  - Kinases
  - Proteases
  - Electrochemical transporters / Transporters
  - Ion channels (Voltage-gated, Ligand-gated)
  - Nuclear receptors
  - Cytochrome P450 enzymes
  - Hydrolases, Phosphatases, Oxidoreductases, Transferases, etc.
  - Interactive **Visual Pie Chart** and **Frequency Bar Chart** embedded in the visualizer.
- **Database Interoperability**: Each prediction links outward to:
  - [UniProt](https://www.uniprot.org/) for protein structure and sequence data.
  - [ChEMBL](https://www.ebi.ac.uk/chembl/) for target report cards and bioactivity records.
  - [STRING DB](https://string-db.org/) for interactive PPI diagrams.
  - [PubChem](https://pubchem.ncbi.nlm.nih.gov/) for chemical substance records.
  - [NCBI Gene](https://www.ncbi.nlm.nih.gov/gene/) for functional summaries.
  - [Europe PMC](https://europepmc.org/) for literature co-occurrences.

### 5. SIB Tool Interoperability & In-Silico ADMET
- **Direct SIB Tool Forwarding**: Single-click buttons to forward molecules directly with pre-loaded SMILES into:
  - [SwissADME](http://www.swissadme.ch/) (Absorption, Distribution, Metabolism, Excretion).
  - [SwissSimilarity](http://www.swisssimilarity.ch/) (Finding bioactive analogs).
  - [SwissTargetPrediction](http://www.swisstargetprediction.ch/) (Live web server).
- **Built-in In-Silico ADMET Calculator**:
  - Lipinski's Rule of Five (MW, LogP, HBD, HBA).
  - Veber Filter (Rotatable Bonds, TPSA).
  - Gastrointestinal (GI) Absorption & Blood-Brain Barrier (BBB) Permeation.
  - Bioavailability Score & Synthetic Accessibility (SA) Score estimation.

### 6. Interactive Network Visualizer, CytoHubba & NetworkAnalyzer
- **Direct STRING Database Protein-Protein Interaction (PPI) Integration**:
  - Live query and import of high-confidence PPIs directly from STRING DB (v11.5/v12.0) across Human (9606), Mouse (10090), and Rat (10116).
  - Decomposition of full evidence subscores (Experimental, Curated Databases, Co-expression, Text-mining).
  - Configurable interaction confidence thresholds (150, 400, 700, 900) with optional interactor expansion.
- **CytoHubba Core Therapeutic Target Screening (11 Topological Centrality Algorithms)**:
  - Implements all **11 gold-standard topological algorithms** to identify main drug targets and hub proteins:
    1. **Degree (Deg)**: Total direct interacting partners.
    2. **Betweenness Centrality (BC)**: Critical information bottleneck bridges.
    3. **Closeness Centrality (CC)**: Shortest mean geodesic distance across interactome.
    4. **Maximal Clique Centrality (MCC)**: High-order clique connectivity, the gold standard for therapeutic hub gene discovery.
    5. **Maximum Neighborhood Component (MNC)**: Size of the maximum connected component in the neighbor-induced subgraph.
    6. **Density of Maximum Neighborhood Component (DMNC)**: Density ($|E| / |V|^{1.7}$) of the neighbor-induced maximum component.
    7. **Bottleneck (BN)**: High-traffic nodes spanning shortest-path trees.
    8. **Edge Percolated Component (EPC)**: Robustness under random edge percolation simulations.
    9. **Stress Centrality (SC)**: Total count of shortest paths passing through a node.
    10. **Radiality (Rad)**: Node reachability relative to network diameter.
    11. **EcCentricity (EC)**: Maximum inverted geodesic distance.
  - Multi-algorithm consensus ranking (Borda / mean rank aggregation) with automated top-$N$ hub target screening and CSV export.
- **NetworkAnalyzer (Cytoscape-Grade Basic Network Statistics)**:
  - Comprehensive topological analysis and distribution profiles:
    - **Node Degree Distribution $P(k)$**: Degree frequency histogram and power-law behavior.
    - **Shortest Path Length Distribution**: Characteristic path length, network diameter, radius.
    - **Clustering Coefficient Distribution $C(k)$**: Local clustering and average clustering coefficient vs. degree.
    - **Network Centralization & Heterogeneity**: Graph centralization and degree variance indicators.
    - **Network Density, Connected Components, and Giant Component Ratio**: Structural connectivity metrics.
- **Publication-Grade Network Layout Algorithms**:
  - **Force-Directed / Prefuse Force-Directed Layout**: Physical spring-electrical system where highly connected drug targets pull closer into cohesive visual clusters while unrelated elements repel.
  - **yFiles Organic Layout (Emulation)**: Highly optimized multi-scale modular spring layout with node overlap removal, cluster preservation, and simulated annealing cooling for smooth, aesthetically organized biological network plots.
  - **Circular / Hierarchical Concentric Layout**: Stratified concentric rings grouping nodes cleanly by biological category:
    * *Outer Circle*: Herb / Drug components (Ligands)
    * *Middle Circle*: Target proteins
    * *Inner Circle*: Diseases, Pathways, and Biological Meta-Nodes
  - **Stratified Hierarchical Tiers**: Layered 3-tier presentation (Top: Herbs/Ligands $\to$ Middle: Targets $\to$ Bottom: Diseases).
- **Publication Visual Styling & Quantitative Mappings**:
  - **Node Shape by Biological Type**:
    * *Hexagon*: Drug / Herb components (e.g. Quercetin, Resveratrol)
    * *Circle*: Target proteins (e.g. EGFR, AKT1)
    * *Diamond / Vee*: Diseases, Pathways, and PPI Interactors
  - **Node Size & Color by Degree**:
    * Continuous color gradient mapping: Cool Blue (`#3498db`) $\to$ Warm Gold (`#f39c12`) $\to$ Bright Red (`#e74c3c`), instantly highlighting core hub targets.
    * Node size dynamically scaled proportional to Degree or Betweenness.
  - **Edge Weight & Thickness**:
    * Connecting line thickness continuously mapped to interaction scores (STRING confidence score 0.15–0.999 or binding affinity), rendering stronger interactions as bold, prominent edges.

### 7. Advanced Network Pharmacology Publication Plots & Visualizations
The platform provides a complete suite of publication-grade visualizers (available in both the Desktop GUI and Streamlit Web Application, exportable at 300 DPI PNG, SVG, and PDF):

1. **Target Intersection Plots**:
   - **Venn Diagrams**: Show the overlapping target genes between bioactive compounds (e.g. from Traditional Chinese Medicine herbs/compounds) and target disease profiles to pinpoint core therapeutic targets.
   - **UpSet Plots**: Scalable intersection analysis used instead of Venn diagrams when comparing intersections across >4 or 5 datasets, making data scaling readable without circular clutter. Displays intersection sizes, set sizes, and the connected dot matrix of set membership.

2. **Interaction & Topology Network Graphs**:
   - **Drug–Compound–Target–Disease (D-C-T-D) Networks**: Bipartite or multipartite networks displaying the overall workflow: mapping Herbs/Drugs $\to$ Active Components $\to$ Therapeutic Protein Targets $\to$ Disease Indications.
   - **Protein-Protein Interaction (PPI) Networks**: Visualizes interactions between disease-related genes and drug targets, identifying high-degree hub proteins through topological metrics like degree and betweenness centrality.
   - **Circular or Force-Directed Layouts**: Switches between physical force-directed layouts (clustering tightly related nodes together) and circular layouts (visually organizing nodes by attribute or type).

3. **Pathway Enrichment Plots**:
   - **Bubble Plots (Enrichment Dot Plots)**: Plots enriched KEGG and Gene Ontology pathways along the Y-axis against the Gene Ratio or Fold Enrichment Factor on the X-axis. Bubble size indicates target gene count, and continuous color gradient represents statistical significance ($p$-value or FDR).
   - **Bar Charts**: Ranks top-enriched biological pathways by statistical significance ($-\log_{10}(p\text{-value})$) or count with value annotations and significance color coding.
   - **Chord Diagrams**: Circular plots displaying complex many-to-many relationships, connecting specific active compounds or target genes directly to the multiple metabolic or signaling pathways they activate.

### 8. Multi-Format Data Export
All results are automatically organized inside the `Platform_Results` directory:
- `Network_Pharmacology_Results.xlsx`: Multi-sheet workbook with `Targets_Ranked`, `Protein_Families`, `Network_Topology_Centrality`, `Network_Edges`, `ADMET_Druglikeness`, `AI_Structure_Embeddings`, `Functional_Efficacy`, `Hierarchical_MetaNodes`, and `Quality_Gatekeeper_Audit`.
- `Target_Predictions_Ranked.csv`: Full tabular ranked target predictions.
- `Functional_Efficacy_Predictions.csv`: Agonist vs. Antagonist classification and continuous efficacy scores.
- `AI_Structure_Embeddings.csv`: Latent semantic embeddings and scaffold-hop markers.
- `ADMET_Druglikeness.csv`: Comprehensive physicochemical and pharmacokinetic profiles.
- `Interactive_Physics_Network.html`: Full physics-driven interactive canvas (Pyvis / Vis.js) with cluster hover tooltips.
- `Hierarchical_MetaNodes_Network.html`: High-level pathway meta-node abstraction canvas with cross-talk edges.
- `Summary_Report.html`: Global summary table with deep database links and efficacy badges.
- `[Ligand]_NetPhAN_Report.html`: Dedicated NetPhAN target prediction report with probability bars, functional directionality badges (Activation vs. Inhibition), cross-species homology, and literature links.

### 8. Automated Data-Abstracting Algorithms (Hierarchical Meta-Nodes)
- **Problem**: When a user imports 500+ proteins, visualizing all nodes simultaneously produces an unreadable "giant hairball" web.
- **Solution**: Automated biological data abstraction groups 500+ proteins into hierarchical **"meta-nodes"** based on:
  - **Gene Ontology (Biological Process & Molecular Function)**: GO:BP and GO:MF semantic mapping.
  - **Biological Signaling Pathways**: GPCR signaling, MAPK/RTK proliferation, PI3K/Akt/mTOR cell survival, Arachidonic Acid inflammatory cascade, Cell Cycle & Apoptosis, Nuclear Receptors, Neurotransmission, Xenobiotic Metabolism (CYP450), Ion Channels, and Proteolysis.
- **Interactive Drill-Down & Cluster Expansion**:
  - Macro-level network: Displays 8–15 clean macro-nodes with aggregated inter-pathway cross-talk edges.
  - Selective Expansion: Users can click/select any individual biological cluster (e.g. *MAPK/ERK & RTK Cascade*) to expand and unroll its constituent proteins while keeping all other clusters collapsed.
  - Hierarchical Sunburst and Treemap visualizations powered by Plotly.

### 9. Automated Quality & Confidence Filtering Gatekeeper
- **Programmatic Gateways Against "Garbage In, Garbage Out"**:
  - **Target Probability Gateway**: Configurable threshold (0.40 to 0.90, default 0.60/0.70) filtering out low-probability or promiscuous binding noise.
  - **STRING Interaction Confidence Gateway**: Four standard confidence tiers (Low 150, Medium 400, High 700 [Recommended], Highest 900 [Gold Standard]) to ensure only robust physical or functional protein associations are rendered.
  - **Functional Efficacy Confidence Gateway**: Filters out ambiguous directionality calls where Agonist vs. Antagonist confidence is insufficient.
  - **Disconnected Isolate Pruning**: Automatically prunes non-interacting singleton nodes to maximize network signal.
- **Live Quality Audit Diagnostics**:
  - Signal-to-Noise Ratio (SNR) calculation.
  - Node and edge pruning percentage meters.
  - Live Quality Rating badge: 🟢 High-Quality Gate (Publication Grade), 🟡 Balanced Gate, 🔴 Permissive Gate.

### 10. Modern Visualization Frameworks (Streamlit & Pyvis / Vis.js)
- **Standalone Streamlit Web Application (`app_streamlit.py`)**:
  - Multi-tab modern web dashboard accessible via browser at `http://localhost:8501`.
  - Live Quality Gatekeeper interactive sliders with real-time network re-filtering and SNR badge.
  - Pyvis physics-driven canvas with smooth zoom, pan, physics drag-and-drop, and cluster cards.
  - Plotly 2D/3D force-directed layout and interactive Gene Ontology Sunburst chart.
  - Cluster member drill-down and SIB companion tools forwarding panel.
- **1-Click Launchers**:
  - Direct sidebar buttons in the desktop app: `🛡️ Quality Gatekeeper`, `🚀 Streamlit Web App`, and `⚛️ Physics Canvas (Vis.js)`.
  - Batch scripts: `Launch_Streamlit_Visualizer.bat` and `Launch_Network_Pharma.bat`.

### 11. API-First Architecture & Python Data Science Integration (Pandas, RDKit, NetworkX)
The platform features a modular, well-documented Python API designed for seamless integration into computational chemistry, bioinformatics, and machine learning pipelines (Jupyter Notebooks, Nextflow, Snakemake, FastAPI, Celery).

#### A. Pandas DataFrame Integration (`df.netpharma`)
Any Pandas DataFrame containing chemical structures automatically gains the `.netpharma` accessor namespace:
```python
import pandas as pd
import network_pharma as np_pharma

# Standard chemical DataFrame
df = pd.DataFrame([
    {"Ligand Name": "Quercetin", "SMILES": "O=C1C(O)=C(c2ccc(O)c(O)c2)Oc2cc(O)cc(O)c12"},
    {"Ligand Name": "Resveratrol", "SMILES": "Oc1ccc(/C=C/c2cc(O)cc(O)c2)cc1"}
])

# One-liner execution returning a rich PipelineResult
result = df.netpharma.analyze(species="Homo sapiens (Human)", min_probability=0.60)

# Native DataFrames for every analysis component
targets_df = result.targets_df       # Ranked predictions, UniProt, ChEMBL, literature
efficacy_df = result.efficacy_df     # Agonist vs. Antagonist directionality (+/-) & scores
admet_df = result.admet_df           # Lipinski, Veber, TPSA, LogP, BBB, GI absorption
meta_nodes_df = result.meta_nodes_df # GO terms and biological signaling pathways
audit_df = result.audit_df           # Signal-to-Noise Ratio (SNR) and noise reduction %

# Fluent sub-methods
targets = df.netpharma.predict_targets()
admet = df.netpharma.calculate_admet()
```

#### B. RDKit Molecule Interoperability
```python
from rdkit import Chem
import network_pharma as np_pharma

# Pass RDKit Chem.Mol objects directly into the pipeline
pipeline = np_pharma.NetworkPharmacologyPipeline(species="Homo sapiens (Human)")
aspirin = Chem.MolFromSmiles("CC(=O)Oc1ccccc1C(=O)O")
aspirin.SetProp("_Name", "Aspirin")

result = pipeline.run(aspirin)

# Convert results back into enriched RDKit Mol objects
enriched_mols = result.to_rdkit_mols(include_predictions=True)
for mol in enriched_mols:
    print("Ligand:", mol.GetProp("Ligand_Name"))
    print("Top Target:", mol.GetProp("Top_Target_Gene"))
    print("Directionality:", mol.GetProp("Top_Target_Directionality"))
    print("MW:", mol.GetDoubleProp("ADMET_Molecular_Weight"))

# Draw 2D chemical structure grid with target captions
img = result.draw_molecules(mols_per_row=4)

# Export enriched molecules directly to an SD file (.sdf)
result.export("results_dir", formats=["sdf"])
```

#### C. NetworkX Graph Interoperability
```python
import networkx as nx

# Extract native NetworkX Graph decorated with pharmacological node/edge properties
G = result.to_networkx(abstracted=False)

# Seamlessly execute any standard NetworkX graph algorithms:
degree_cent = nx.degree_centrality(G)
betweenness = nx.betweenness_centrality(G)
communities = nx.community.greedy_modularity_communities(G)
core_hubs = [n for n, cent in degree_cent.items() if cent > 0.4]

# Hierarchical Pathway Meta-Graph (macro-nodes with cross-talk edges)
meta_G = result.to_networkx(abstracted=True)

# Selective Cluster Expansion: unroll specific pathway while keeping others collapsed
unrolled_G = result.to_networkx(abstracted=True, expanded_clusters={"MAPK_RTK_SIGNALING"})
```

#### D. Functional Top-Level Shortcuts
```python
import network_pharma as np_pharma

# Predict functional efficacy (Activation vs. Inhibition) for a target
eff = np_pharma.predict_efficacy("O=C1C(O)=C...", target_gene="PTGS2")
print(eff["Directionality"], eff["Efficacy_Score"])  # e.g. Inhibition (-), -0.75

# In-silico ADMET descriptors
admet = np_pharma.calculate_admet("Oc1ccc(/C=C/c2cc(O)cc(O)c2)cc1")

# Full pipeline run
res = np_pharma.analyze("O=C1...", ligand_name="Quercetin", species="Homo sapiens")

# Multi-format exports: Excel, CSV, Pyvis HTML, SDF, and JSON
res.export("my_analysis", formats=["excel", "csv", "pyvis", "sdf", "json"])
```

---

### 12. Automatic Context Enrichment: Unified Pharmacological Lineages
The platform automatically queries public biological and chemical APIs (**UniProt, ChEMBL, PubChem, and DisGeNET / Open Targets**) in the background without requiring third-party plugins.

When a user inputs a molecule, the tool generates the unified line:
$$\text{Compound} \longrightarrow \text{Target} \longrightarrow \text{Interaction Score} \longrightarrow \text{Associated Disease}$$

*Example*:
`Quercetin → PTGS2 → 0.88 → Osteoarthritis`
`Resveratrol → AKT1 → 0.85 → Colorectal Carcinoma`
`Curcumin → TNF → 0.82 → Rheumatoid Arthritis`

#### Key Capabilities:
- **Zero Third-Party Plugins**: Executes directly in native Python using REST and GraphQL calls with sub-millisecond cached fallbacks. Zero external desktop plugins or proprietary software required.
- **Deep Indication Annotation**: Each target gene is annotated with Disease Name, UMLS Concept ID, Disease Category/Class, and Gene-Disease Association (GDA) confidence scores.
- **Direct Python API Access**:
  ```python
  import network_pharma as np_pharma

  res = np_pharma.analyze("O=C1...", ligand_name="Quercetin")

  # 1. Clean list of arrow-delimited lineage lines
  for line in res.lineages:
      print(line)  # Quercetin → PTGS2 → 0.88 → Osteoarthritis

  # 2. Structured Pandas DataFrame with UMLS IDs and disease categories
  df_lineages = res.lineage_df
  print(df_lineages[["Compound", "Target", "Interaction_Score", "Associated_Disease", "Disease_UMLS_ID"]])

  # 3. Pandas Accessor fluent one-liner
  df_enriched = df.netpharma.enrich_context()
  lines = df.netpharma.get_lineages()
  ```
- **Desktop GUI Integration**:
  - `🔗 Context Enrichment` sidebar button opening a dedicated interactive inspector with search, filters, clipboard copying, and CSV export.
  - Tab 6 in Full Visualizer workstation (`🔗 Context Enrichment Lineages`).
  - Formatted badges and UMLS links in NetPhAN HTML reports.
- **Streamlit Web Dashboard**:
  - Dedicated **"🔗 Context Enrichment (Unified Lineage)"** tab.
  - Visual summary metric cards (Total Lineages, Molecules, Targets, High-GDA Indications).
  - Styled visual chain cards (`Compound` ➔ `Target` ➔ `Interaction Score` ➔ `Associated Disease`).
  - Interactive keyword search and score threshold filtering.
  - 1-click downloads for plain text lineage lists (`.txt`) and comprehensive tabular data (`.csv`).

---

## How to Run

### Option A: Desktop Application (CustomTkinter GUI)
Launch with:
```powershell
Launch_Network_Pharma.bat
```
Or run directly with Python:
```powershell
& "D:\Portable_python_3.10_new\App\Python\python.exe" "network_pharmacology_platform.py"
```

1. Click **📁 Load Excel Dataset** and select an Excel sheet containing `Ligand Name` and `SMILES`.
2. Configure your **Target Species**, **AI Embeddings**, and **Quality Gatekeeper** thresholds.
3. Click **🚀 Run Analysis** to execute multithreaded reverse screening and automated abstraction.
4. Click **🛡️ Quality Gatekeeper** to review live quality audit diagnostics and prune noise.
5. Click **🌐 Network Visualizer** to explore the network graph, protein families, functional efficacy, and hierarchical meta-nodes.
6. Click **🚀 Streamlit Web App** or **⚛️ Physics Canvas (Vis.js)** for web-based interactive exploration.

### Option B: Standalone Streamlit Web Application
Launch with:
```powershell
Launch_Streamlit_Visualizer.bat
```
Or run directly with Python:
```powershell
& "D:\Portable_python_3.10_new\App\Python\python.exe" -m streamlit run "app_streamlit.py"
```
The browser will automatically open to `http://localhost:8501`.

### Option C: Jupyter Notebook Interactive Application & Workflow
Launch Jupyter Notebook with:
```powershell
Launch_Jupyter_Notebook.bat
```
Or start notebook directly:
```powershell
& "D:\Portable_python_3.10_new\App\Python\python.exe" -m notebook "Network_Pharmacology_Workflow.ipynb"
```

You can run the application in Jupyter Notebook in two ways:
1. **Interactive Workstation GUI (`ipywidgets`)**:
   ```python
   from jupyter_network_pharmacology_app import launch_app
   app = launch_app()
   ```
   Renders a complete 12-tab graphical interface inside notebook cells with preset molecules, ADMET calculations, RDKit 2D structure grids, CytoHubba top hubs, NetworkAnalyzer topology, Plotly 2D/sunburst graphs, Vis.js physics canvas, publication plots, NetPhAN export reports, and session reset.

2. **Step-by-Step Programmatic Pipeline**:
   ```python
   import run_in_jupyter as np_jup

   # Execute pipeline for single or multi-molecule SMILES
   result = np_jup.execute_pipeline(
       input_data="CC(=O)Oc1ccccc1C(=O)O", # Aspirin
       species="Homo sapiens",
       min_probability=0.55
   )

   # Display interactive graphs and exports
   np_jup.display_pipeline_summary(result)
   np_jup.display_admet_and_structures(result)
   np_jup.display_cytohubba_analysis(result.G)
   np_jup.display_plotly_network(result.G)
   np_jup.display_visjs_network(result.G)
   ```

---

## 🔄 Session Management & Reset Capabilities

All environments include a dedicated **🔄 Reset Session** tab:
- **Jupyter Notebook (`jupyter_network_pharmacology_app.py`)**: Tab 12 features granular reset options (clear molecule inputs, restore analysis parameters, clear output tabs) and a 1-click **Complete Factory Reset**.
- **Desktop Application (`network_pharmacology_platform.py`)**: Config Tab 5 features quick-action buttons to restore default screening thresholds, clear in-memory datasets and active networks, and clear console activity logs.
- **Streamlit Web Dashboard (`app_streamlit.py`)**: Tab 13 features quick buttons to clear the Streamlit execution cache and completely wipe all session state variables.

