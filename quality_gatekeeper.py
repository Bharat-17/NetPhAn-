"""
Quality and Confidence Filtering Gatekeeper
===========================================
Programmatic gateways that enforce strict confidence and quality thresholds
to prevent "garbage in, garbage out" before biological networks render.

Capabilities:
- Target Probability Gateway (filters low-probability / promiscuous binding noise)
- STRING Interaction Confidence Gateway (filters low-confidence PPI interactions)
- Functional Efficacy Confidence Gateway (filters ambiguous directionality calls)
- Disconnected Isolate Pruning
- Comprehensive Quality Audit Metrics & Signal-to-Noise Ratio (SNR) calculation
"""

from typing import Dict, List, Tuple, Set, Any, Optional
import networkx as nx
import pandas as pd


class QualityConfidenceGatekeeper:
    """Enforces programmatic confidence gateways on pharmacological networks."""

    # Standard confidence tiers for STRING database interactions
    STRING_CONFIDENCE_TIERS = {
        "Low Confidence (0.150+)": 150,
        "Medium Confidence (0.400+)": 400,
        "High Confidence (0.700+) [Recommended]": 700,
        "Highest Confidence (0.900+) [Gold Standard]": 900
    }

    # Standard probability tiers for target reverse screening
    TARGET_PROBABILITY_TIERS = {
        "Exploratory (0.40+)": 0.40,
        "Moderate Confidence (0.55+)": 0.55,
        "High Confidence (0.70+) [Recommended]": 0.70,
        "Strict (0.85+) [Gold Standard]": 0.85
    }

    @classmethod
    def audit_network(
        cls,
        G: nx.Graph,
        raw_targets: List[dict],
        min_probability: float = 0.60,
        min_string_score: int = 700,
        min_efficacy_confidence: float = 0.55,
        remove_isolates: bool = True
    ) -> Dict[str, Any]:
        """
        Performs a pre-render quality audit calculating noise levels,
        filtering efficiency, and signal-to-noise ratio.
        """
        raw_target_count = len(raw_targets)
        raw_nodes_count = G.number_of_nodes()
        raw_edges_count = G.number_of_edges()

        # 1. Filter targets by probability score
        passed_targets = []
        rejected_targets_prob = 0
        rejected_targets_eff = 0

        for tgt in raw_targets:
            prob = tgt.get("Probability_Score", tgt.get("Probability", 0.0))
            if prob < min_probability:
                rejected_targets_prob += 1
                continue

            # Efficacy confidence check
            ag_prob = tgt.get("Agonist_Probability", 0.5)
            ant_prob = tgt.get("Antagonist_Probability", 0.5)
            max_eff_prob = max(ag_prob, ant_prob)
            if max_eff_prob < min_efficacy_confidence:
                rejected_targets_eff += 1
                continue

            passed_targets.append(tgt)

        # Fallback: if raw_targets was provided but ALL were pruned by strict cutoff,
        # retain top targets by probability so graph and visualizer never collapse to 0 nodes.
        fallback_applied = False
        if raw_targets and not passed_targets:
            fallback_applied = True
            sorted_raw = sorted(raw_targets, key=lambda t: t.get("Probability_Score", t.get("Probability", 0.0)), reverse=True)
            top_retain = min(len(sorted_raw), 25)
            passed_targets = sorted_raw[:top_retain]
            rejected_targets_prob = max(0, len(raw_targets) - len(passed_targets))

        passed_target_genes = {t.get("Gene_Symbol", t.get("Gene", "")) for t in passed_targets}

        # 2. Audit PPI Edges by STRING Confidence
        raw_ppi_count = 0
        passed_ppi_count = 0
        raw_lt_count = 0
        passed_lt_count = 0

        for u, v, d in G.edges(data=True):
            e_type = d.get("type", "")
            if e_type == "PPI":
                raw_ppi_count += 1
                score = d.get("weight", 0.0)
                # Convert 0-1 scale to 0-1000 if needed
                if score <= 1.0:
                    score = score * 1000
                if score >= min_string_score:
                    passed_ppi_count += 1
            elif e_type == "Ligand-Target":
                raw_lt_count += 1
                tgt_node = v if u in G.nodes and G.nodes[u].get("type") == "Ligand" else u
                if tgt_node in passed_target_genes:
                    passed_lt_count += 1

        # 3. Simulate filtered graph
        sim_G = nx.Graph()
        # Add ligands
        for n, d in G.nodes(data=True):
            if d.get("type") == "Ligand":
                sim_G.add_node(n, **d)

        # Add passed targets
        for tgt in passed_targets:
            g = tgt.get("Gene_Symbol", "")
            if g and g in G.nodes:
                sim_G.add_node(g, **G.nodes[g])

        # Add passed Ligand-Target edges
        for u, v, d in G.edges(data=True):
            if d.get("type") == "Ligand-Target":
                tgt_node = v if sim_G.has_node(u) and sim_G.nodes[u].get("type") == "Ligand" else u
                if sim_G.has_node(u) and sim_G.has_node(v) and tgt_node in passed_target_genes:
                    sim_G.add_edge(u, v, **d)

        # Add passed PPI edges
        for u, v, d in G.edges(data=True):
            if d.get("type") == "PPI":
                score = d.get("weight", 0.0)
                if score <= 1.0:
                    score = score * 1000
                if score >= min_string_score and sim_G.has_node(u) and sim_G.has_node(v):
                    sim_G.add_edge(u, v, **d)

        # Disconnected isolates count
        isolated_nodes = list(nx.isolates(sim_G))
        isolated_count = len(isolated_nodes)

        final_nodes = sim_G.number_of_nodes() - (isolated_count if (remove_isolates and isolated_count < sim_G.number_of_nodes()) else 0)
        final_edges = sim_G.number_of_edges()

        # Quality metrics
        node_pruning_pct = round(((raw_nodes_count - final_nodes) / max(1, raw_nodes_count)) * 100, 1)
        edge_pruning_pct = round(((raw_edges_count - final_edges) / max(1, raw_edges_count)) * 100, 1)

        # Signal to Noise Ratio (SNR): High confidence edges / low confidence edges
        noise_edges = raw_edges_count - final_edges
        snr = round(final_edges / max(1, noise_edges), 2)

        quality_score = min(100, int(30 * (min_probability / 0.70) + 40 * (min_string_score / 700) + 30 * min_efficacy_confidence))

        # Status interpretation
        if fallback_applied:
            status_text = f"🟡 Permissive Fallback (Auto-retained {len(passed_targets)} top targets to prevent network collapse)"
            status_color = "#f39c12"
        elif min_probability >= 0.70 and min_string_score >= 700:
            status_text = "🟢 High-Quality Gate (Low Noise, Publication Grade)"
            status_color = "#27ae60"
        elif min_probability >= 0.55 and min_string_score >= 400:
            status_text = "🟡 Balanced Gate (Moderate Rigor, Medium Noise)"
            status_color = "#f39c12"
        else:
            status_text = "🔴 Permissive Gate (High Noise / Potential False Positives)"
            status_color = "#e74c3c"

        return {
            "status_text": status_text,
            "status_color": status_color,
            "quality_score": quality_score,
            "min_probability": min_probability,
            "min_string_score": min_string_score,
            "min_efficacy_confidence": min_efficacy_confidence,
            "remove_isolates": remove_isolates,
            "raw_targets_count": raw_target_count,
            "passed_targets_count": len(passed_targets),
            "rejected_targets_prob": rejected_targets_prob,
            "rejected_targets_eff": rejected_targets_eff,
            "raw_nodes": raw_nodes_count,
            "passed_nodes": max(0, final_nodes),
            "pruned_nodes": max(0, raw_nodes_count - final_nodes),
            "node_pruning_pct": max(0.0, node_pruning_pct),
            "raw_edges": raw_edges_count,
            "passed_edges": final_edges,
            "pruned_edges": max(0, raw_edges_count - final_edges),
            "edge_pruning_pct": max(0.0, edge_pruning_pct),
            "isolated_nodes_count": isolated_count,
            "signal_to_noise_ratio": snr
        }

    @classmethod
    def apply_gatekeeper_filters(
        cls,
        G: nx.Graph,
        raw_targets: List[dict],
        min_probability: float = 0.60,
        min_string_score: int = 700,
        min_efficacy_confidence: float = 0.55,
        remove_isolates: bool = True
    ) -> Tuple[nx.Graph, List[dict], Dict[str, Any]]:
        """
        Executes strict filtering on the input graph and targets dataset.
        Returns a clean high-confidence NetworkX graph, filtered target records,
        and audit diagnostics.
        """
        audit = cls.audit_network(
            G, raw_targets,
            min_probability=min_probability,
            min_string_score=min_string_score,
            min_efficacy_confidence=min_efficacy_confidence,
            remove_isolates=remove_isolates
        )

        filtered_targets = []
        for tgt in raw_targets:
            prob = tgt.get("Probability_Score", tgt.get("Probability", 0.0))
            if prob < min_probability:
                continue

            ag_prob = tgt.get("Agonist_Probability", 0.5)
            ant_prob = tgt.get("Antagonist_Probability", 0.5)
            if max(ag_prob, ant_prob) < min_efficacy_confidence:
                continue

            filtered_targets.append(tgt)

        # Fallback if strict filter eliminated all targets
        if raw_targets and not filtered_targets:
            sorted_raw = sorted(raw_targets, key=lambda t: t.get("Probability_Score", t.get("Probability", 0.0)), reverse=True)
            top_retain = min(len(sorted_raw), 25)
            filtered_targets = sorted_raw[:top_retain]
            audit["fallback_applied"] = True
            audit["status_text"] = f"🟡 Permissive Fallback (Auto-retained {len(filtered_targets)} top targets to prevent network collapse)"

        valid_genes = {t.get("Gene_Symbol", t.get("Gene", "")) for t in filtered_targets}

        # Build clean filtered graph
        filtered_G = nx.Graph()

        # Add Ligands
        for n, d in G.nodes(data=True):
            if d.get("type") == "Ligand":
                filtered_G.add_node(n, **d)

        # Add Valid Targets
        for tgt in filtered_targets:
            g = tgt.get("Gene_Symbol", "")
            if g:
                if g in G.nodes:
                    filtered_G.add_node(g, **G.nodes[g])
                else:
                    t_attrs = dict(tgt)
                    t_attrs.setdefault("type", "Target")
                    filtered_G.add_node(g, **t_attrs)

        # Add Valid Ligand-Target Edges
        for u, v, d in G.edges(data=True):
            if d.get("type") == "Ligand-Target":
                tgt_node = v if filtered_G.has_node(u) and filtered_G.nodes[u].get("type") == "Ligand" else u
                if filtered_G.has_node(u) and filtered_G.has_node(v) and tgt_node in valid_genes:
                    filtered_G.add_edge(u, v, **d)

        # Ensure every target node has an edge to its parent ligand
        for tgt in filtered_targets:
            lig = tgt.get("Ligand", "")
            g = tgt.get("Gene_Symbol", "")
            if lig and g and filtered_G.has_node(lig) and filtered_G.has_node(g):
                if not filtered_G.has_edge(lig, g):
                    filtered_G.add_edge(lig, g, type="Ligand-Target", weight=float(tgt.get("Probability_Score", tgt.get("Probability", 0.5))), directionality=tgt.get("Directionality_Sign", "+"))

        # Add Valid High-Confidence PPI Edges
        for u, v, d in G.edges(data=True):
            if d.get("type") == "PPI":
                score = d.get("weight", 0.0)
                if score <= 1.0:
                    score = score * 1000
                if score >= min_string_score and filtered_G.has_node(u) and filtered_G.has_node(v):
                    filtered_G.add_edge(u, v, **d)

        # Prune isolated nodes if specified, but do not wipe out all nodes if the whole graph is isolates
        if remove_isolates:
            isolates = list(nx.isolates(filtered_G))
            if len(isolates) < filtered_G.number_of_nodes():
                filtered_G.remove_nodes_from(isolates)
                surviving_nodes = set(filtered_G.nodes())
                filtered_targets = [t for t in filtered_targets if t.get("Gene_Symbol", "") in surviving_nodes]

        # Deduplicate targets per ligand (keep highest probability score) to eliminate redundant calls
        seen_pairs = set()
        dedup_targets = []
        for t in sorted(filtered_targets, key=lambda x: float(x.get("Probability_Score", x.get("Probability", 0.0))), reverse=True):
            pair = (str(t.get("Ligand", "")).strip().lower(), str(t.get("Gene_Symbol", "")).strip().upper())
            if pair not in seen_pairs:
                seen_pairs.add(pair)
                dedup_targets.append(t)
        filtered_targets = dedup_targets

        return filtered_G, filtered_targets, audit
