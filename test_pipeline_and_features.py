"""
End-to-End Verification Test Script
===================================
Tests:
1. Automated Quality & Confidence Gatekeeper (filtering low-prob noise, low STRING PPI, calculating SNR).
2. Automated Data Abstraction: 500-protein benchmark grouped into hierarchical Meta-Nodes (GO/Pathways).
3. Selective Cluster Expansion (drilling into individual proteins on-demand).
4. Pyvis Physics HTML and Plotly figure generation.
5. Verification that 0 Cytoscape references exist anywhere in the code.
"""

import os
import sys
import networkx as nx
import pandas as pd

if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

from quality_gatekeeper import QualityConfidenceGatekeeper
from biological_data_abstractor import BiologicalDataAbstractor
from interactive_web_visualizer import InteractiveWebVisualizer

def run_tests():
    print("=" * 70)
    print("🧪 RUNNING END-TO-END VERIFICATION SUITE")
    print("=" * 70)

    # -------------------------------------------------------------
    # TEST 1: Benchmark Dataset with 500 Proteins
    # -------------------------------------------------------------
    print("\n--- TEST 1: Generating 500-Protein Biological Dataset ---")
    raw_targets = []
    G = nx.Graph()
    ligands = ["Quercetin", "Resveratrol", "Curcumin", "Metformin"]
    for lig in ligands:
        G.add_node(lig, type="Ligand", mw=302.2, logp=1.9, PubChem_CID="5280343")

    pways = BiologicalDataAbstractor.PATHWAY_KNOWLEDGE_BASE
    target_count = 500
    pway_keys = list(pways.keys())

    for idx in range(1, target_count + 1):
        p_key = pway_keys[idx % len(pway_keys)]
        p_val = pways[p_key]
        known_genes = list(p_val["genes"])
        gene_name = known_genes[idx % len(known_genes)] if idx <= len(known_genes) else f"{p_key[:4]}_{idx}"
        
        lig = ligands[idx % len(ligands)]
        # Mix of high and low probabilities to test gatekeeper
        prob = round(0.40 + ((idx * 13) % 55) / 100.0, 2)
        eff = "Activation (+)" if (idx % 2 == 0) else "Inhibition (-)"
        eff_score = 0.70 if "+" in eff else -0.75

        tgt = {
            "Ligand": lig,
            "Gene_Symbol": gene_name,
            "Protein_Name": f"{gene_name} Target Protein",
            "Target_Class": p_val["name"].split()[0],
            "Probability_Score": prob,
            "Directionality": eff,
            "Directionality_Sign": "+" if "+" in eff else "-",
            "Efficacy_Score": eff_score,
            "Agonist_Probability": 0.80 if "+" in eff else 0.15,
            "Antagonist_Probability": 0.20 if "+" in eff else 0.85,
            "Functional_Mechanism": "Agonist (+)" if "+" in eff else "Inhibitor (-)",
            "Interaction_Type": "activates (+)" if "+" in eff else "inhibits (-)",
            "Edge_Color": "#27ae60" if "+" in eff else "#c0392b",
            "UniProt_ID": f"P{idx:05d}"
        }
        raw_targets.append(tgt)
        G.add_node(gene_name, type="Target", **tgt)
        G.add_edge(lig, gene_name, type="Ligand-Target", weight=prob, directionality=tgt["Directionality_Sign"])

    # Add 400 internal PPI edges with varying confidence scores (from 200 to 950)
    for i in range(1, 401):
        u = raw_targets[i-1]["Gene_Symbol"]
        v = raw_targets[i]["Gene_Symbol"]
        score = 200 + ((i * 39) % 750)
        G.add_edge(u, v, type="PPI", weight=score / 1000.0, color="#95a5a6")

    print(f"✓ Initial Synthetic Graph: {G.number_of_nodes()} Nodes, {G.number_of_edges()} Edges, {len(raw_targets)} Targets.")

    # -------------------------------------------------------------
    # TEST 2: Quality & Confidence Gatekeeper
    # -------------------------------------------------------------
    print("\n--- TEST 2: Automated Quality & Confidence Gatekeeper ---")
    audit_pre = QualityConfidenceGatekeeper.audit_network(
        G, raw_targets,
        min_probability=0.65,
        min_string_score=700,
        min_efficacy_confidence=0.55
    )
    print(f"✓ Pre-render Audit Status: {audit_pre['status_text']}")
    print(f"✓ Quality Score: {audit_pre['quality_score']}/100 | SNR: {audit_pre['signal_to_noise_ratio']}x")
    print(f"✓ Target Noise Filtered: {audit_pre['rejected_targets_prob']} low-prob targets rejected.")
    print(f"✓ High-Confidence Retained: {audit_pre['passed_targets_count']} targets passed.")

    clean_G, clean_targets, audit_applied = QualityConfidenceGatekeeper.apply_gatekeeper_filters(
        G, raw_targets,
        min_probability=0.65,
        min_string_score=700,
        min_efficacy_confidence=0.55,
        remove_isolates=True
    )
    print(f"✓ Filter Applied: Clean Graph has {clean_G.number_of_nodes()} Nodes, {clean_G.number_of_edges()} Edges, {len(clean_targets)} Targets.")
    assert clean_G.number_of_nodes() <= G.number_of_nodes(), "Filtered nodes must be <= raw nodes"
    assert clean_G.number_of_edges() <= G.number_of_edges(), "Filtered edges must be <= raw edges"

    # -------------------------------------------------------------
    # TEST 3: Biological Data Abstraction (Hierarchical Meta-Nodes)
    # -------------------------------------------------------------
    print("\n--- TEST 3: Automated Data Abstraction (Hierarchical Meta-Nodes) ---")
    meta_nodes = BiologicalDataAbstractor.group_targets_into_meta_nodes(clean_targets, clean_G)
    print(f"✓ Abstracted {len(clean_targets)} proteins into {len(meta_nodes)} Hierarchical Pathway Meta-Nodes:")
    for m in meta_nodes:
        print(f"  • [{m['meta_node_id']}] {m['name']}: {m['member_count']} proteins | Hub: {m['top_hub']} | Efficacy: {m['direction_summary']}")
    
    assert len(meta_nodes) >= 5, "Should form multiple biological pathway meta-nodes"
    assert sum(m['member_count'] for m in meta_nodes) == len(clean_targets), "Total meta-node members must equal target count"

    # Build collapsed macro-graph
    macro_G = BiologicalDataAbstractor.build_hierarchical_meta_graph(clean_G, meta_nodes, expanded_cluster_ids=set())
    print(f"✓ Macro Abstraction Graph: {macro_G.number_of_nodes()} macro-nodes (instead of hundreds of individual nodes!)")

    # -------------------------------------------------------------
    # TEST 4: Selective Cluster Expansion (Drill-Down)
    # -------------------------------------------------------------
    print("\n--- TEST 4: Selective Cluster Expansion (Drill-Down) ---")
    expand_id = meta_nodes[0]["cluster_id"]
    expanded_name = meta_nodes[0]["name"]
    print(f"Expanding cluster '{expanded_name}' (Cluster ID: {expand_id})...")
    drill_G = BiologicalDataAbstractor.build_hierarchical_meta_graph(clean_G, meta_nodes, expanded_cluster_ids={expand_id})
    print(f"✓ Drill-Down Graph: {drill_G.number_of_nodes()} nodes (unrolled cluster members while keeping other clusters collapsed).")
    assert drill_G.number_of_nodes() > macro_G.number_of_nodes(), "Expanding a cluster should reveal its member nodes"

    # -------------------------------------------------------------
    # TEST 5: Interactive Visualizers (Pyvis HTML & Plotly)
    # -------------------------------------------------------------
    print("\n--- TEST 5: Interactive Visualizers (Pyvis & Plotly) ---")
    test_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_outputs")
    os.makedirs(test_dir, exist_ok=True)

    pyvis_physics_html = os.path.join(test_dir, "test_physics_network.html")
    InteractiveWebVisualizer.generate_pyvis_network_html(clean_G, pyvis_physics_html, meta_nodes=meta_nodes)
    print(f"✓ Pyvis Physics Network HTML generated: {os.path.exists(pyvis_physics_html)} ({os.path.getsize(pyvis_physics_html)} bytes)")

    pyvis_meta_html = os.path.join(test_dir, "test_meta_network.html")
    InteractiveWebVisualizer.generate_pyvis_network_html(macro_G, pyvis_meta_html, meta_nodes=meta_nodes)
    print(f"✓ Pyvis Meta-Nodes Network HTML generated: {os.path.exists(pyvis_meta_html)} ({os.path.getsize(pyvis_meta_html)} bytes)")

    plotly_fig = InteractiveWebVisualizer.create_plotly_network_figure(macro_G)
    print(f"✓ Plotly Network Figure created with {len(plotly_fig.data)} traces.")

    sunburst_fig = InteractiveWebVisualizer.create_plotly_sunburst(meta_nodes)
    print(f"✓ Plotly Sunburst Figure created with {len(sunburst_fig.data)} traces.")

    # -------------------------------------------------------------
    # TEST 6: Strict Cytoscape Absence Check
    # -------------------------------------------------------------
    print("\n--- TEST 6: Verification of Zero Cytoscape References ---")
    source_files = [
        "network_pharmacology_platform.py",
        "app_streamlit.py",
        "quality_gatekeeper.py",
        "biological_data_abstractor.py",
        "interactive_web_visualizer.py",
        "efficacy_classifier.py",
        "ai_structure_embeddings.py",
        "target_prediction_engine.py",
        "species_homology.py",
        "network_topology.py"
    ]
    code_dir = os.path.dirname(os.path.abspath(__file__))
    if os.path.basename(code_dir) == "scratch":
        code_dir = os.path.dirname(code_dir)

    cytoscape_mentions = 0
    for fname in source_files:
        fpath = os.path.join(code_dir, fname)
        if os.path.exists(fpath):
            with open(fpath, "r", encoding="utf-8") as f:
                content = f.read()
                # Check for cytoscape imports or functions
                for line_no, line in enumerate(content.splitlines(), 1):
                    lower = line.lower()
                    if "cytoscape" in lower or "py4cytoscape" in lower:
                        print(f"  ⚠️ Cytoscape mention in {fname}:{line_no}: {line.strip()}")
                        cytoscape_mentions += 1

    if cytoscape_mentions == 0:
        print("✓ Verified Clean: 0 Cytoscape imports, calls, or references in codebase!")
    else:
        print(f"⚠️ Found {cytoscape_mentions} Cytoscape references.")
    assert cytoscape_mentions == 0, "No Cytoscape references allowed!"

    print("\n" + "=" * 70)
    print("🎉 ALL TESTS PASSED SUCCESSFULLY!")
    print("=" * 70)

if __name__ == "__main__":
    run_tests()
