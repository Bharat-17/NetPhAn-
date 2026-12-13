"""
Verification Suite for API-First Architecture
=============================================
Tests:
1. Pandas Integration: df.netpharma accessor, DataFrames output, filtering, grouping.
2. RDKit Integration: Chem.Mol inputs/outputs, SD properties tags, SDF export.
3. NetworkX Integration: native nx.Graph, centrality algorithms, hierarchical meta-nodes.
4. Functional API: analyze(), predict_targets(), predict_efficacy(), calculate_admet().
5. Multi-format export: Excel, CSV, SDF, JSON, and Pyvis HTML.
"""

import os
import sys
import json
import tempfile
import pandas as pd
import networkx as nx
from rdkit import Chem

if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

# Test both import styles
import network_pharma as np_pharma
import network_pharma_api as npa

def test_api():
    print("=" * 75)
    print("🚀 TESTING NETWORK PHARMACOLOGY API-FIRST ARCHITECTURE")
    print("=" * 75)

    # -------------------------------------------------------------
    # 1. PANDAS DATAFRAME INTEGRATION & .netpharma ACCESSOR
    # -------------------------------------------------------------
    print("\n--- 1. Testing Pandas Integration & df.netpharma Accessor ---")
    df = pd.DataFrame([
        {
            "Ligand Name": "Quercetin",
            "SMILES": "O=C1C(O)=C(c2ccc(O)c(O)c2)Oc2cc(O)cc(O)c12"
        },
        {
            "Ligand Name": "Resveratrol",
            "SMILES": "Oc1ccc(/C=C/c2cc(O)cc(O)c2)cc1"
        },
        {
            "Ligand Name": "Curcumin",
            "SMILES": "O=C(/C=C/c1ccc(O)c(OC)c1)CC(=O)/C=C/c1ccc(O)c(OC)c1"
        }
    ])
    print(f"Input DataFrame:\n{df[['Ligand Name', 'SMILES']]}\n")

    # Run analysis via the custom Pandas accessor df.netpharma.analyze()
    print("Calling df.netpharma.analyze(species='Homo sapiens (Human)', min_probability=0.55)...")
    res = df.netpharma.analyze(
        species="Homo sapiens (Human)",
        min_probability=0.55,
        min_string_score=700,
        enable_homology=True,
        ai_model="ChemBERTa (384-D Transformer)",
        predict_efficacy=True,
        databases={"pubchem": False, "chembl": True, "swiss": True, "uniprot": False, "ncbi": False, "ensembl": False, "epmc": False, "string_db": True},
        verbose=False
    )

    print(f"✓ PipelineResult returned: {res}")
    assert isinstance(res, np_pharma.PipelineResult), "Must return a PipelineResult instance"
    assert isinstance(res.targets_df, pd.DataFrame), "targets_df must be a pandas DataFrame"
    assert isinstance(res.efficacy_df, pd.DataFrame), "efficacy_df must be a pandas DataFrame"
    assert isinstance(res.admet_df, pd.DataFrame), "admet_df must be a pandas DataFrame"
    assert isinstance(res.meta_nodes_df, pd.DataFrame), "meta_nodes_df must be a pandas DataFrame"
    assert len(res.targets_df) > 0, "Targets DataFrame should have records"

    print(f"✓ Targets DataFrame shape: {res.targets_df.shape}")
    print(f"✓ Efficacy DataFrame shape: {res.efficacy_df.shape}")
    print(f"✓ ADMET DataFrame shape: {res.admet_df.shape}")
    print(f"✓ Hierarchical Meta-Nodes DataFrame shape: {res.meta_nodes_df.shape}")

    # Standard Pandas operations on targets_df
    top_targets = res.targets_df[res.targets_df["Probability_Score"] >= 0.60]
    print(f"✓ Filtered high-probability targets count: {len(top_targets)}")

    fam_counts = res.targets_df.groupby("Target_Class")["Gene_Symbol"].count()
    print(f"✓ Group by Protein Family:\n{fam_counts}\n")

    # Test direct accessor methods
    admet_direct = df.netpharma.calculate_admet()
    assert isinstance(admet_direct, pd.DataFrame)
    assert "LogP" in admet_direct.columns and "Molecular_Weight" in admet_direct.columns
    print(f"✓ Direct df.netpharma.calculate_admet() returned {len(admet_direct)} records.")

    # -------------------------------------------------------------
    # 2. RDKIT MOLECULE INTEROPERABILITY
    # -------------------------------------------------------------
    print("\n--- 2. Testing RDKit Interoperability ---")
    # Convert DataFrame to RDKit mols
    rdkit_mols = res.to_rdkit_mols(include_predictions=True)
    print(f"✓ Converted to {len(rdkit_mols)} RDKit Chem.Mol objects.")
    assert len(rdkit_mols) == len(df), "RDKit mol count must match input ligands"

    for mol in rdkit_mols:
        assert isinstance(mol, Chem.Mol)
        lig_name = mol.GetProp("Ligand_Name")
        top_tgt = mol.GetProp("Top_Target_Gene")
        eff_dir = mol.GetProp("Top_Target_Directionality")
        mw_val = mol.GetDoubleProp("ADMET_Molecular_Weight")
        print(f"  • RDKit Mol: {lig_name:<12} | Top Target: {top_tgt:<8} | Directionality: {eff_dir:<16} | MW: {mw_val:.1f}")

    # Test passing RDKit Mols directly into pipeline.run()
    pipeline = np_pharma.NetworkPharmacologyPipeline(
        verbose=False,
        databases={"pubchem": False, "chembl": True, "swiss": True, "uniprot": False, "ncbi": False, "ensembl": False, "epmc": False, "string_db": False}
    )
    mol_input = Chem.MolFromSmiles("CC(=O)Oc1ccccc1C(=O)O") # Aspirin
    mol_input.SetProp("_Name", "Aspirin")
    aspirin_result = pipeline.run(mol_input)
    print(f"✓ Pipeline directly accepted RDKit Mol (Aspirin): {len(aspirin_result.targets_df)} targets found.")

    # -------------------------------------------------------------
    # 3. NETWORKX GRAPH INTEROPERABILITY
    # -------------------------------------------------------------
    print("\n--- 3. Testing NetworkX Graph Interoperability ---")
    G = res.to_networkx(abstracted=False)
    assert isinstance(G, nx.Graph), "Must return a native networkx.Graph"
    print(f"✓ Target NetworkX Graph: {G.number_of_nodes()} Nodes, {G.number_of_edges()} Edges.")

    # Standard NetworkX algorithms
    deg_cent = nx.degree_centrality(G)
    bet_cent = nx.betweenness_centrality(G)
    top_deg_node = max(deg_cent, key=deg_cent.get)
    print(f"✓ Highest degree node via nx.degree_centrality: {top_deg_node} (Score: {deg_cent[top_deg_node]:.3f})")
    print(f"✓ Betweenness centrality computed for {len(bet_cent)} nodes.")
    print(f"✓ Connected components: {nx.number_connected_components(G)}")

    # Hierarchical Meta-Node Graph
    meta_G = res.to_networkx(abstracted=True)
    assert isinstance(meta_G, nx.Graph), "Meta-graph must be a native networkx.Graph"
    print(f"✓ Hierarchical Meta-Nodes Graph: {meta_G.number_of_nodes()} Macro-Nodes, {meta_G.number_of_edges()} Cross-Talk Edges.")

    # Test selective cluster unrolling/expansion
    if len(res.meta_nodes) > 0:
        multi_member = next((m for m in res.meta_nodes if len(m.get("members", [])) > 1), None)
        target_cluster = multi_member if multi_member else res.meta_nodes[0]
        cid = target_cluster["cluster_id"]
        unrolled_G = res.to_networkx(abstracted=True, expanded_clusters={cid})
        print(f"✓ Unrolled cluster '{cid}': {unrolled_G.number_of_nodes()} nodes (expanded cluster members).")
        if multi_member:
            assert unrolled_G.number_of_nodes() > meta_G.number_of_nodes(), "Unrolled graph must contain more nodes"
        else:
            assert unrolled_G.number_of_nodes() >= meta_G.number_of_nodes(), "Unrolled graph must contain at least as many nodes"

    # -------------------------------------------------------------
    # 4. FUNCTIONAL TOP-LEVEL API SHORTCUTS
    # -------------------------------------------------------------
    print("\n--- 4. Testing Functional API Endpoints ---")
    # np_pharma.predict_efficacy()
    eff_call = np_pharma.predict_efficacy("O=C1C(O)=C(c2ccc(O)c(O)c2)Oc2cc(O)cc(O)c12", target_gene="PTGS2")
    print(f"✓ np_pharma.predict_efficacy('Quercetin', 'PTGS2'): {eff_call['Directionality']} (Score: {eff_call['Efficacy_Score']:+0.2f})")

    # np_pharma.calculate_admet()
    admet_call = np_pharma.calculate_admet("Oc1ccc(/C=C/c2cc(O)cc(O)c2)cc1")
    print(f"✓ np_pharma.calculate_admet('Resveratrol'): MW={admet_call['Molecular_Weight'].iloc[0]}, LogP={admet_call['LogP'].iloc[0]}")

    # -------------------------------------------------------------
    # 5. MULTI-FORMAT EXPORT & SERIALIZATION
    # -------------------------------------------------------------
    print("\n--- 5. Testing Multi-Format Export & Serialization ---")
    with tempfile.TemporaryDirectory() as tmp_dir:
        export_results = res.export(tmp_dir, formats=["excel", "csv", "pyvis", "sdf", "json"])
        print("Exported file manifests:")
        for fmt, path in export_results.items():
            exists = os.path.exists(path)
            size = os.path.getsize(path) if (exists and os.path.isfile(path)) else 0
            print(f"  • {fmt:<15}: {os.path.basename(path)} ({size:,} bytes, exists: {exists})")
            assert exists, f"Exported file {path} must exist"

        # Verify reading the exported SDF back into RDKit
        sdf_path = export_results["sdf"]
        mols_reloaded = np_pharma.read_sdf(sdf_path)
        print(f"✓ Successfully reloaded {len(mols_reloaded)} molecules from exported SDF back into RDKit.")
        assert len(mols_reloaded) == len(df)
        assert mols_reloaded[0].HasProp("Top_Target_Gene"), "Reloaded mol must have Top_Target_Gene SD tag"

        # Verify JSON
        json_path = export_results["json"]
        with open(json_path, "r", encoding="utf-8") as f:
            data_json = json.load(f)
        assert "targets" in data_json and "summary" in data_json
        print(f"✓ Successfully parsed exported JSON with {len(data_json['targets'])} targets.")

    print("\n" + "=" * 75)
    print("🎉 ALL API-FIRST ARCHITECTURE TESTS PASSED SUCCESSFULLY!")
    print("=" * 75)

if __name__ == "__main__":
    test_api()
