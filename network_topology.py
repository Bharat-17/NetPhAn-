"""
Network Topology, CytoHubba & Graph Centrality Analysis Engine
==============================================================
Calculates topological graph parameters, basic network statistics (NetworkAnalyzer),
and identifies key hub targets using CytoHubba's 11 topological algorithms.

Features:
- CytoHubba 11 Algorithms: Degree, Betweenness, Closeness, MCC, MNC, DMNC, Bottleneck, EPC, Stress, Radiality, EcCentricity
- NetworkAnalyzer: Degree distributions, Shortest path distributions, Clustering coefficients, Network centralization
- Identification and Ranking of Core Pharmacological Hub Targets
- Community and Functional Module Detection
"""

from typing import Dict, List, Set, Tuple, Any, Optional
import networkx as nx
import pandas as pd

from cytohubba_engine import CytoHubbaEngine
from network_analyzer import NetworkAnalyzer
from network_layouts import NetworkVisualLayouts


class NetworkTopologyAnalyzer:
    """Core topological analysis engine for biological and pharmacological networks."""

    @classmethod
    def calculate_network_metrics(cls, G: nx.Graph) -> dict:
        """
        Calculates topological centrality and graph structural parameters.
        Returns a dictionary containing nodal centralities and summary metrics.
        """
        if G.number_of_nodes() == 0:
            return {
                "degree": {},
                "degree_centrality": {},
                "betweenness": {},
                "closeness": {},
                "eigenvector": {},
                "clustering": {},
                "mcc": {},
                "hub_nodes": set(),
                "summary": {
                    "total_nodes": 0,
                    "total_edges": 0,
                    "number_of_nodes": 0,
                    "number_of_edges": 0,
                    "average_degree": 0.0,
                    "avg_degree": 0.0,
                    "network_density": 0.0,
                    "connected_components": 0,
                    "connected_components_count": 0,
                    "largest_component_size": 0,
                    "giant_component_nodes": 0,
                    "diameter": "N/A",
                    "network_diameter": "N/A",
                    "radius": "N/A",
                    "network_radius": "N/A",
                    "avg_shortest_path_length": "N/A",
                    "characteristic_path_length": "N/A",
                    "hub_node_count": 0
                }
            }

        degree_dict = dict(G.degree())
        deg_centrality = nx.degree_centrality(G)
        betweenness = nx.betweenness_centrality(G)
        closeness = nx.closeness_centrality(G)

        try:
            eigenvector = nx.eigenvector_centrality(G, max_iter=500)
        except Exception:
            eigenvector = {n: 0.0 for n in G.nodes()}

        clustering = nx.clustering(G)
        mcc_scores = CytoHubbaEngine.calculate_mcc(G)

        # NetworkAnalyzer summary metrics
        analyzer_res = NetworkAnalyzer.analyze_network(G)
        summary = analyzer_res["summary"]

        # Hub identification rule:
        # Degree >= max(3, 2 * mean_degree) OR Betweenness > 0.10 OR Top MCC
        mean_deg = summary.get("avg_degree", 0.0)
        mcc_thresh = sorted(mcc_scores.values(), reverse=True)[:max(5, int(G.number_of_nodes() * 0.15))]
        min_top_mcc = min(mcc_thresh) if mcc_thresh else 0.0

        hub_nodes = set()
        for n, deg in degree_dict.items():
            if deg >= max(3, 2 * mean_deg) or betweenness.get(n, 0) > 0.10 or (min_top_mcc > 0 and mcc_scores.get(str(n), 0) >= min_top_mcc):
                hub_nodes.add(n)

        summary["hub_node_count"] = len(hub_nodes)

        # Standard alias keys for backward compatibility across UI & export tools
        summary["total_nodes"] = summary.get("number_of_nodes", G.number_of_nodes())
        summary["total_edges"] = summary.get("number_of_edges", G.number_of_edges())
        summary["average_degree"] = summary.get("avg_degree", 0.0)
        summary["connected_components"] = summary.get("connected_components_count", 0)
        summary["largest_component_size"] = summary.get("giant_component_nodes", 0)
        summary["diameter"] = summary.get("network_diameter", "N/A")
        summary["radius"] = summary.get("network_radius", "N/A")
        summary["avg_shortest_path_length"] = summary.get("characteristic_path_length", "N/A")

        return {
            "degree": degree_dict,
            "degree_centrality": deg_centrality,
            "betweenness": betweenness,
            "closeness": closeness,
            "eigenvector": eigenvector,
            "clustering": clustering,
            "mcc": mcc_scores,
            "hub_nodes": hub_nodes,
            "summary": summary,
            "network_analyzer": analyzer_res
        }

    @classmethod
    def get_top_hub_targets(
        cls,
        G: nx.Graph,
        top_n: int = 15,
        algorithm: str = "MCC",
        target_only: bool = True
    ) -> List[dict]:
        """
        Identifies and ranks top key target hubs for pharmacological intervention
        using cytoHubba algorithms (e.g. MCC, Degree, Betweenness, Consensus).
        """
        return CytoHubbaEngine.screen_core_therapeutic_targets(
            G, primary_algorithm=algorithm, top_n=top_n, target_only=target_only
        )

    @classmethod
    def get_cytohubba_rankings(cls, G: nx.Graph, target_only: bool = True) -> pd.DataFrame:
        """Returns the full 11-algorithm cytoHubba ranking dataframe."""
        return CytoHubbaEngine.build_cytohubba_dataframe(G, target_only=target_only)

    @classmethod
    def get_network_statistics(cls, G: nx.Graph) -> Dict[str, Any]:
        """Runs NetworkAnalyzer on G and returns full statistical breakdown."""
        return NetworkAnalyzer.analyze_network(G)

    @classmethod
    def detect_communities(cls, G: nx.Graph) -> Dict[str, int]:
        """Detects functional network modules / clusters using community modularity."""
        try:
            from networkx.algorithms.community import greedy_modularity_communities
            communities = greedy_modularity_communities(G)
            community_map = {}
            for i, comm in enumerate(communities):
                for node in comm:
                    community_map[node] = i + 1
            return community_map
        except Exception:
            return {n: 1 for n in G.nodes()}
