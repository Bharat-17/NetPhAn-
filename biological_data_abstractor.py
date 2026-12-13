"""
Biological Data Abstractor & Hierarchical Meta-Node Engine
==========================================================
Automated data-abstracting algorithms that group hundreds or thousands of
proteins into hierarchical "meta-nodes" based on Gene Ontology (GO) terms
and biological signaling pathways.

Key Capabilities:
- High-level Meta-Node Abstraction: Converts 500-protein hairballs into 8-15 clean macro-nodes
- Biological Knowledge Base mapping genes to Pathways and GO terms (BP / MF)
- Interactive Drill-Down: Allows users to expand/collapse specific pathway clusters on demand
- Cross-Talk Edge Aggregation: Summarizes inter-pathway protein-protein interactions
- Efficacy Directionality Aggregation per biological module
"""

from typing import Dict, List, Set, Tuple, Any, Optional
import networkx as nx


class BiologicalDataAbstractor:
    """Groups proteins into hierarchical meta-nodes based on biological pathways and GO terms."""

    # Curated knowledge base mapping key pharmacological genes to standard pathways and GO terms
    PATHWAY_KNOWLEDGE_BASE = {
        # 1. GPCR Second Messenger Signaling
        "GPCR_SIGNALING": {
            "name": "GPCR Second Messenger Signaling",
            "go_bp": "GO:0007186 (G protein-coupled receptor signaling pathway)",
            "go_mf": "GO:0004930 (G protein-coupled receptor activity)",
            "color": "#3498db",  # Vibrant Blue
            "genes": {
                "ADRB1", "ADRB2", "ADRB3", "ADRA1A", "ADRA1B", "ADRA2A", "ADRA2B",
                "DRD1", "DRD2", "DRD3", "DRD4", "DRD5",
                "HTR1A", "HTR1B", "HTR2A", "HTR2B", "HTR2C", "HTR3A", "HTR4", "HTR6", "HTR7",
                "OPRM1", "OPRD1", "OPRK1", "CNR1", "CNR2",
                "CHRM1", "CHRM2", "CHRM3", "CHRM4", "CHRM5",
                "ADORA1", "ADORA2A", "ADORA2B", "ADORA3",
                "AGTR1", "AGTR2", "AVPR1A", "AVPR2", "EDNRA", "EDNRB",
                "S1PR1", "S1PR2", "S1PR3", "PTGER1", "PTGER2", "PTGER3", "PTGER4",
                "CXCR4", "CCR5", "CCR2", "F2R", "TACR1", "HRH1", "HRH2", "HRH3", "HRH4"
            }
        },

        # 2. MAPK/ERK & Receptor Tyrosine Kinase Proliferation
        "MAPK_RTK_SIGNALING": {
            "name": "MAPK/ERK & Receptor Tyrosine Kinase Cascade",
            "go_bp": "GO:0000165 (MAPK cascade) & GO:0007169 (Transmembrane RTK signaling)",
            "go_mf": "GO:0004713 (Protein tyrosine kinase activity)",
            "color": "#e67e22",  # Vivid Orange
            "genes": {
                "EGFR", "ERBB2", "ERBB3", "ERBB4", "KDR", "FLT1", "FLT4", "KIT",
                "PDGFRA", "PDGFRB", "FGFR1", "FGFR2", "FGFR3", "FGFR4",
                "MET", "RET", "ALK", "NTRK1", "NTRK2", "NTRK3", "IGF1R", "INSR",
                "BRAF", "RAF1", "ARAF", "KRAS", "NRAS", "HRAS",
                "MAP2K1", "MAP2K2", "MAPK1", "MAPK3", "MAPK8", "MAPK9", "MAPK14",
                "SRC", "LCK", "FYN", "YES1", "ABL1", "JAK1", "JAK2", "JAK3"
            }
        },

        # 3. PI3K/Akt/mTOR Cell Survival & Growth
        "PI3K_AKT_MTOR": {
            "name": "PI3K/Akt/mTOR Survival & Metabolism",
            "go_bp": "GO:0014066 (Regulation of phosphatidylinositol 3-kinase signaling)",
            "go_mf": "GO:0004672 (Protein kinase activity)",
            "color": "#9b59b6",  # Amethyst Purple
            "genes": {
                "PIK3CA", "PIK3CB", "PIK3CD", "PIK3CG", "PIK3R1", "PIK3R2",
                "AKT1", "AKT2", "AKT3", "MTOR", "PTEN", "PDPK1", "RPS6KB1",
                "GSK3A", "GSK3B", "TSC1", "TSC2", "RHEB", "MLST8", "RPTOR", "RICTOR"
            }
        },

        # 4. Arachidonic Acid & Inflammatory Cascade
        "INFLAMMATORY_CASCADE": {
            "name": "Arachidonic Acid & Inflammatory Cascade",
            "go_bp": "GO:0006690 (Icosanoid metabolic process) & GO:0006954 (Inflammatory response)",
            "go_mf": "GO:0004601 (Peroxidase activity) / GO:0004175 (Endopeptidase activity)",
            "color": "#e74c3c",  # Crimson Red
            "genes": {
                "PTGS1", "PTGS2", "ALOX5", "ALOX12", "ALOX15", "PLA2G4A", "PLA2G2A",
                "TBXAS1", "PTGIS", "LTA4H", "LTC4S", "PTGES", "PTGES2",
                "NOS1", "NOS2", "NOS3", "TNF", "IL1B", "IL6", "NFKB1", "RELA", "IKBKB"
            }
        },

        # 5. Cell Cycle, DNA Repair & Apoptosis
        "APOPTOSIS_CELL_CYCLE": {
            "name": "Cell Cycle Control & Apoptotic Signaling",
            "go_bp": "GO:0007049 (Cell cycle) & GO:0006915 (Apoptotic process)",
            "go_mf": "GO:0004674 (Protein serine/threonine kinase activity)",
            "color": "#1abc9c",  # Turquoise
            "genes": {
                "TP53", "MDM2", "CDKN1A", "CDKN2A", "CDK1", "CDK2", "CDK4", "CDK6",
                "CCND1", "CCNE1", "CCNA2", "CCNB1", "RB1", "E2F1",
                "BCL2", "BCL2L1", "BAX", "BAK1", "MCL1", "BIRC5",
                "CASP3", "CASP7", "CASP8", "CASP9", "PARP1", "ATM", "ATR", "CHEK1", "CHEK2"
            }
        },

        # 6. Nuclear Receptor & Steroid Hormone Signaling
        "NUCLEAR_RECEPTORS": {
            "name": "Nuclear Receptor & Steroid Hormone Transcription",
            "go_bp": "GO:0006355 (Regulation of transcription, DNA-templated)",
            "go_mf": "GO:0003700 (DNA-binding transcription factor activity)",
            "color": "#f39c12",  # Warm Amber
            "genes": {
                "ESR1", "ESR2", "AR", "PGR", "NR3C1", "NR3C2",
                "PPARA", "PPARD", "PPARG", "RARA", "RARB", "RARG", "RXRA", "RXRB", "RXRG",
                "VDR", "THRA", "THRB", "NR1I2", "NR1I3", "NR1H3", "NR1H4", "HNF4A"
            }
        },

        # 7. Neurotransmission & Monoamine Transport
        "NEUROTRANSMISSION": {
            "name": "Neurotransmission & Synaptic Transport",
            "go_bp": "GO:0007268 (Chemical synaptic transmission)",
            "go_mf": "GO:0005326 (Neurotransmitter transporter activity)",
            "color": "#2c3e50",  # Midnight Blue
            "genes": {
                "SLC6A2", "SLC6A3", "SLC6A4", "SLC6A1", "SLC1A2", "SLC18A2",
                "GABRA1", "GABRA2", "GABRA3", "GABRA5", "GABRB2", "GABRB3", "GABRG2",
                "GRIN1", "GRIN2A", "GRIN2B", "GRIA1", "GRIA2",
                "ACHE", "BCHE", "MAOA", "MAOB", "COMT", "DDC"
            }
        },

        # 8. Xenobiotic Drug Metabolism & Cytochrome P450
        "DRUG_METABOLISM": {
            "name": "Xenobiotic Metabolism & Pharmacokinetics",
            "go_bp": "GO:0006805 (Xenobiotic metabolic process)",
            "go_mf": "GO:0005506 (Iron ion binding) & GO:0020037 (Heme binding)",
            "color": "#16a085",  # Green Sea
            "genes": {
                "CYP1A1", "CYP1A2", "CYP1B1", "CYP2A6", "CYP2B6", "CYP2C8", "CYP2C9",
                "CYP2C19", "CYP2D6", "CYP2E1", "CYP3A4", "CYP3A5", "CYP3A7", "CYP4A11",
                "UGT1A1", "UGT1A6", "UGT2B7", "GSTP1", "GSTA1", "GSTM1",
                "ABCB1", "ABCC1", "ABCC2", "ABCG2", "SLCO1B1", "SLCO1B3", "SLC22A1", "SLC22A2"
            }
        },

        # 9. Ion Channels & Cardiac Electrophysiology
        "ION_CHANNELS": {
            "name": "Ion Transport & Membrane Potential Homeostasis",
            "go_bp": "GO:0006811 (Ion transport) & GO:0086001 (Cardiac action potential)",
            "go_mf": "GO:0005216 (Ion channel activity)",
            "color": "#27ae60",  # Emerald Green
            "genes": {
                "KCNH2", "KCNQ1", "KCNE1", "KCNJ11", "KCNA5",
                "SCN5A", "SCN1A", "SCN9A", "SCN10A",
                "CACNA1C", "CACNA1D", "CACNA1S", "CACNA1G",
                "TRPA1", "TRPV1", "TRPV4", "TRPM8", "CFTR", "ATP1A1"
            }
        },

        # 10. Proteases & Protein Degradation
        "PROTEASE_DEGRADATION": {
            "name": "Proteolysis & Ubiquitin-Proteasome Cascade",
            "go_bp": "GO:0006508 (Proteolysis) & GO:0043161 (Proteasome-mediated degradation)",
            "go_mf": "GO:0008233 (Peptidase activity)",
            "color": "#8e44ad",  # Violet
            "genes": {
                "ACE", "ACE2", "MMP1", "MMP2", "MMP9", "MMP12", "MMP13",
                "REN", "CTSB", "CTSD", "CTSL", "CTSK", "ELANE", "PRSS1",
                "F2", "F7", "F9", "F10", "PLAT", "PLAU", "PSMB5", "CRBN", "VHL"
            }
        }
    }

    @classmethod
    def get_gene_annotation(cls, gene_symbol: str, target_class: str = "") -> Dict[str, str]:
        """Maps an individual gene to its primary pathway and GO annotations."""
        clean_gene = gene_symbol.upper().strip()

        # Check knowledge base
        for key, pway in cls.PATHWAY_KNOWLEDGE_BASE.items():
            if clean_gene in pway["genes"]:
                return {
                    "cluster_id": key,
                    "pathway_name": pway["name"],
                    "go_bp": pway["go_bp"],
                    "go_mf": pway["go_mf"],
                    "cluster_color": pway["color"]
                }

        # Heuristic fallback based on protein family / naming pattern
        c_lower = target_class.lower()
        if "kinase" in c_lower or clean_gene.endswith("K") or clean_gene.startswith("MAPK"):
            return {
                "cluster_id": "MAPK_RTK_SIGNALING",
                "pathway_name": cls.PATHWAY_KNOWLEDGE_BASE["MAPK_RTK_SIGNALING"]["name"],
                "go_bp": cls.PATHWAY_KNOWLEDGE_BASE["MAPK_RTK_SIGNALING"]["go_bp"],
                "go_mf": cls.PATHWAY_KNOWLEDGE_BASE["MAPK_RTK_SIGNALING"]["go_mf"],
                "cluster_color": cls.PATHWAY_KNOWLEDGE_BASE["MAPK_RTK_SIGNALING"]["color"]
            }
        elif "gpcr" in c_lower or "receptor" in c_lower:
            return {
                "cluster_id": "GPCR_SIGNALING",
                "pathway_name": cls.PATHWAY_KNOWLEDGE_BASE["GPCR_SIGNALING"]["name"],
                "go_bp": cls.PATHWAY_KNOWLEDGE_BASE["GPCR_SIGNALING"]["go_bp"],
                "go_mf": cls.PATHWAY_KNOWLEDGE_BASE["GPCR_SIGNALING"]["go_mf"],
                "cluster_color": cls.PATHWAY_KNOWLEDGE_BASE["GPCR_SIGNALING"]["color"]
            }
        elif "ion channel" in c_lower:
            return {
                "cluster_id": "ION_CHANNELS",
                "pathway_name": cls.PATHWAY_KNOWLEDGE_BASE["ION_CHANNELS"]["name"],
                "go_bp": cls.PATHWAY_KNOWLEDGE_BASE["ION_CHANNELS"]["go_bp"],
                "go_mf": cls.PATHWAY_KNOWLEDGE_BASE["ION_CHANNELS"]["go_mf"],
                "cluster_color": cls.PATHWAY_KNOWLEDGE_BASE["ION_CHANNELS"]["color"]
            }
        elif "protease" in c_lower:
            return {
                "cluster_id": "PROTEASE_DEGRADATION",
                "pathway_name": cls.PATHWAY_KNOWLEDGE_BASE["PROTEASE_DEGRADATION"]["name"],
                "go_bp": cls.PATHWAY_KNOWLEDGE_BASE["PROTEASE_DEGRADATION"]["go_bp"],
                "go_mf": cls.PATHWAY_KNOWLEDGE_BASE["PROTEASE_DEGRADATION"]["go_mf"],
                "cluster_color": cls.PATHWAY_KNOWLEDGE_BASE["PROTEASE_DEGRADATION"]["color"]
            }
        elif "cytochrome" in c_lower or clean_gene.startswith("CYP") or "cyp" in c_lower:
            return {
                "cluster_id": "DRUG_METABOLISM",
                "pathway_name": cls.PATHWAY_KNOWLEDGE_BASE["DRUG_METABOLISM"]["name"],
                "go_bp": cls.PATHWAY_KNOWLEDGE_BASE["DRUG_METABOLISM"]["go_bp"],
                "go_mf": cls.PATHWAY_KNOWLEDGE_BASE["DRUG_METABOLISM"]["go_mf"],
                "cluster_color": cls.PATHWAY_KNOWLEDGE_BASE["DRUG_METABOLISM"]["color"]
            }
        elif "nuclear" in c_lower:
            return {
                "cluster_id": "NUCLEAR_RECEPTORS",
                "pathway_name": cls.PATHWAY_KNOWLEDGE_BASE["NUCLEAR_RECEPTORS"]["name"],
                "go_bp": cls.PATHWAY_KNOWLEDGE_BASE["NUCLEAR_RECEPTORS"]["go_bp"],
                "go_mf": cls.PATHWAY_KNOWLEDGE_BASE["NUCLEAR_RECEPTORS"]["go_mf"],
                "cluster_color": cls.PATHWAY_KNOWLEDGE_BASE["NUCLEAR_RECEPTORS"]["color"]
            }

        # Default general cellular cluster
        return {
            "cluster_id": "CELLULAR_SIGNALING",
            "pathway_name": "General Cellular Signaling & Metabolism",
            "go_bp": "GO:0050794 (Regulation of cellular process)",
            "go_mf": "GO:0005515 (Protein binding)",
            "cluster_color": "#7f8c8d"  # Slate Gray
        }

    @classmethod
    def group_targets_into_meta_nodes(cls, targets: List[dict], G: nx.Graph) -> List[Dict[str, Any]]:
        """
        Groups targets into hierarchical meta-nodes based on biological pathways and GO terms.
        Even for 500+ proteins, this abstracts them into 8-15 clean, high-level clusters.
        """
        clusters: Dict[str, Dict[str, Any]] = {}

        for tgt in targets:
            gene = tgt.get("Gene_Symbol", tgt.get("Gene", ""))
            if not gene:
                continue

            t_class = tgt.get("Target_Class", tgt.get("Class", ""))
            ann = cls.get_gene_annotation(gene, target_class=t_class)
            cid = ann["cluster_id"]

            if cid not in clusters:
                clusters[cid] = {
                    "cluster_id": cid,
                    "meta_node_id": f"MetaNode_{cid}",
                    "name": ann["pathway_name"],
                    "go_bp": ann["go_bp"],
                    "go_mf": ann["go_mf"],
                    "color": ann["cluster_color"],
                    "members": [],
                    "targets_data": [],
                    "activation_count": 0,
                    "inhibition_count": 0,
                    "total_efficacy_score": 0.0,
                    "ligands_targeting": set()
                }

            clusters[cid]["members"].append(gene)
            clusters[cid]["targets_data"].append(tgt)

            # Track efficacy
            direction = tgt.get("Directionality", "")
            eff_score = tgt.get("Efficacy_Score", 0.0)
            if "+" in direction:
                clusters[cid]["activation_count"] += 1
            elif "-" in direction:
                clusters[cid]["inhibition_count"] += 1
            clusters[cid]["total_efficacy_score"] += eff_score

            lig = tgt.get("Ligand", "")
            if lig:
                clusters[cid]["ligands_targeting"].add(lig)

        # Finalize meta-nodes metadata
        meta_nodes = []
        for cid, cdata in clusters.items():
            member_count = len(cdata["members"])
            if member_count == 0:
                continue

            avg_score = round(cdata["total_efficacy_score"] / member_count, 2)
            act = cdata["activation_count"]
            inh = cdata["inhibition_count"]

            if act > inh * 1.5:
                direction_summary = f"Predominantly Activation (+{act})"
                dominant_direction = "Activation (+)"
                edge_color = "#27ae60"
            elif inh > act * 1.5:
                direction_summary = f"Predominantly Inhibition (-{inh})"
                dominant_direction = "Inhibition (-)"
                edge_color = "#c0392b"
            else:
                direction_summary = f"Mixed Efficacy (+{act} / -{inh})"
                dominant_direction = "Mixed"
                edge_color = "#f39c12"

            # Identify top hub target inside this cluster
            top_hub = max(cdata["members"], key=lambda g: G.degree(g) if G.has_node(g) else 0)

            meta_nodes.append({
                "cluster_id": cid,
                "meta_node_id": cdata["meta_node_id"],
                "name": cdata["name"],
                "short_label": cdata["name"].split("&")[0].split("/")[0].strip(),
                "go_bp": cdata["go_bp"],
                "go_mf": cdata["go_mf"],
                "color": cdata["color"],
                "member_count": member_count,
                "members": sorted(list(set(cdata["members"]))),
                "targets_data": cdata["targets_data"],
                "activation_count": act,
                "inhibition_count": inh,
                "avg_efficacy_score": avg_score,
                "direction_summary": direction_summary,
                "dominant_direction": dominant_direction,
                "edge_color": edge_color,
                "ligands_targeting": sorted(list(cdata["ligands_targeting"])),
                "top_hub": top_hub
            })

        # Sort meta-nodes by member count descending
        meta_nodes.sort(key=lambda m: m["member_count"], reverse=True)
        return meta_nodes

    @classmethod
    def build_hierarchical_meta_graph(
        cls,
        G: nx.Graph,
        meta_nodes: List[Dict[str, Any]],
        expanded_cluster_ids: Optional[Set[str]] = None
    ) -> nx.Graph:
        """
        Builds a hierarchical abstraction graph.
        - Collapsed Meta-Nodes represent high-level pathways / GO modules (macro-nodes).
        - If a cluster ID is in expanded_cluster_ids, it is unrolled to reveal its individual proteins!
        - Ligands connect to Meta-Nodes (with weight proportional to member targets hit).
        - Inter-cluster edges show cross-talk between biological pathways.
        """
        if expanded_cluster_ids is None:
            expanded_cluster_ids = set()

        meta_G = nx.Graph()

        # Add Ligands
        for n, d in G.nodes(data=True):
            if d.get("type") == "Ligand":
                meta_G.add_node(n, **d)

        # Gene to cluster lookup
        gene_to_cluster = {}
        for m in meta_nodes:
            for g in m["members"]:
                gene_to_cluster[g] = m

        # Add Meta-Nodes (Collapsed or Expanded)
        for m in meta_nodes:
            cid = m["cluster_id"]
            mn_id = m["meta_node_id"]

            if cid in expanded_cluster_ids:
                # EXPANDED: Add individual protein nodes
                for g in m["members"]:
                    if G.has_node(g):
                        meta_G.add_node(g, **G.nodes[g], Cluster=m["name"], Cluster_Color=m["color"], Is_MetaNode=False)
                    else:
                        meta_G.add_node(g, type="Target", Cluster=m["name"], Cluster_Color=m["color"], Is_MetaNode=False)
            else:
                # COLLAPSED: Add single Macro Meta-Node
                meta_G.add_node(
                    mn_id,
                    type="MetaNode",
                    Label=f"{m['short_label']} ({m['member_count']})",
                    Pathway_Name=m["name"],
                    GO_BP=m["go_bp"],
                    GO_MF=m["go_mf"],
                    Member_Count=m["member_count"],
                    Members=m["members"],
                    Top_Hub=m["top_hub"],
                    Dominant_Direction=m["dominant_direction"],
                    Avg_Efficacy=m["avg_efficacy_score"],
                    Color=m["color"],
                    Is_MetaNode=True
                )

        # Connect Ligands to Targets or Meta-Nodes
        for m in meta_nodes:
            cid = m["cluster_id"]
            mn_id = m["meta_node_id"]

            if cid in expanded_cluster_ids:
                # Connect ligand directly to individual targets
                for tgt in m["targets_data"]:
                    lig = tgt.get("Ligand", "")
                    g = tgt.get("Gene_Symbol", "")
                    if lig and g and meta_G.has_node(lig) and meta_G.has_node(g):
                        meta_G.add_edge(
                            lig, g,
                            type="Ligand-Target",
                            directionality=tgt.get("Directionality_Sign", ""),
                            interaction=tgt.get("Interaction_Type", "interacts"),
                            color=tgt.get("Edge_Color", "#2980b9"),
                            weight=tgt.get("Probability_Score", 0.8)
                        )
            else:
                # Connect ligand to the collapsed Meta-Node
                for lig in m["ligands_targeting"]:
                    if meta_G.has_node(lig) and meta_G.has_node(mn_id):
                        hits_count = len([t for t in m["targets_data"] if t.get("Ligand") == lig])
                        meta_G.add_edge(
                            lig, mn_id,
                            type="Ligand-MetaNode",
                            weight=hits_count,
                            interaction=f"hits_{hits_count}_targets",
                            directionality=m["dominant_direction"],
                            color=m["edge_color"]
                        )

        # Cross-talk edges (PPIs between proteins in different clusters)
        inter_cluster_edges: Dict[Tuple[str, str], int] = {}

        for u, v, d in G.edges(data=True):
            if d.get("type") == "PPI":
                c_u = gene_to_cluster.get(u)
                c_v = gene_to_cluster.get(v)

                if c_u and c_v:
                    cid_u = c_u["cluster_id"]
                    cid_v = c_v["cluster_id"]

                    u_exp = cid_u in expanded_cluster_ids
                    v_exp = cid_v in expanded_cluster_ids

                    if u_exp and v_exp:
                        # Both expanded: retain full detailed PPI edge
                        if meta_G.has_node(u) and meta_G.has_node(v):
                            meta_G.add_edge(u, v, **d)
                    elif u_exp and not v_exp:
                        # u expanded, v collapsed: connect u to v's meta-node
                        mn_v = c_v["meta_node_id"]
                        if meta_G.has_node(u) and meta_G.has_node(mn_v):
                            meta_G.add_edge(u, mn_v, type="PPI-CrossTalk", weight=1.0, color="#bdc3c7")
                    elif not u_exp and v_exp:
                        # u collapsed, v expanded: connect u's meta-node to v
                        mn_u = c_u["meta_node_id"]
                        if meta_G.has_node(mn_u) and meta_G.has_node(v):
                            meta_G.add_edge(mn_u, v, type="PPI-CrossTalk", weight=1.0, color="#bdc3c7")
                    else:
                        # Both collapsed: aggregate cross-talk between the two meta-nodes
                        if cid_u != cid_v:
                            pair = tuple(sorted([c_u["meta_node_id"], c_v["meta_node_id"]]))
                            inter_cluster_edges[pair] = inter_cluster_edges.get(pair, 0) + 1

        # Add aggregated cross-talk edges between collapsed meta-nodes
        for (m1, m2), cross_count in inter_cluster_edges.items():
            if meta_G.has_node(m1) and meta_G.has_node(m2):
                meta_G.add_edge(
                    m1, m2,
                    type="Pathway-CrossTalk",
                    weight=cross_count,
                    interaction="cross_talk",
                    color="#95a5a6",
                    alpha=0.6
                )

        return meta_G
