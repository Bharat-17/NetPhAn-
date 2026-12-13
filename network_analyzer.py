"""
NetworkAnalyzer Engine for Basic Network Statistics
==================================================
Implements comprehensive topological and statistical analysis matching
the NetworkAnalyzer engine for network pharmacology graphs:

- Node Degree Distributions (Degree counts, probabilities, power-law evaluation)
- Shortest Path Length Distributions (Average shortest path / characteristic path length, diameter, radius)
- Clustering Coefficients (Local clustering, average clustering coefficient, C(k) distribution)
- Network Centralization & Network Heterogeneity
- Network Density, Connected Components, Giant Component Ratio
- Isolated Nodes and Structural Connectivity Diagnostics
"""

from typing import Dict, List, Set, Tuple, Any, Optional
import math
from collections import Counter
import networkx as nx
import pandas as pd


class NetworkAnalyzer:
    """
    Computes standard topological network statistics conforming to NetworkAnalyzer standards.
    """

    @classmethod
    def analyze_network(cls, G: nx.Graph) -> Dict[str, Any]:
        """
        Calculates all basic network statistics and distribution profiles.
        Returns a structured dictionary with scalar metrics and distribution tables.
        """
        num_nodes = G.number_of_nodes()
        num_edges = G.number_of_edges()

        if num_nodes == 0:
            return {
                "summary": {
                    "number_of_nodes": 0,
                    "number_of_edges": 0,
                    "avg_degree": 0.0,
                    "max_degree": 0,
                    "min_degree": 0,
                    "network_density": 0.0,
                    "network_heterogeneity": 0.0,
                    "network_centralization": 0.0,
                    "avg_clustering_coeff": 0.0,
                    "characteristic_path_length": 0.0,
                    "network_diameter": 0,
                    "network_radius": 0,
                    "connected_components_count": 0,
                    "giant_component_nodes": 0,
                    "giant_component_ratio": 0.0,
                    "isolated_nodes_count": 0,
                    "self_loops_count": 0
                },
                "degree_distribution": [],
                "shortest_path_distribution": [],
                "clustering_by_degree": [],
                "node_metrics_df": pd.DataFrame()
            }

        # 1. Degrees & Centralization / Heterogeneity
        degrees = dict(G.degree())
        deg_values = list(degrees.values())
        avg_degree = sum(deg_values) / float(num_nodes)
        max_deg = max(deg_values) if deg_values else 0
        min_deg = min(deg_values) if deg_values else 0

        # Degree Heterogeneity = std_dev(degree) / avg_degree
        if num_nodes > 1 and avg_degree > 0:
            variance = sum((d - avg_degree) ** 2 for d in deg_values) / float(num_nodes)
            std_deg = math.sqrt(variance)
            heterogeneity = std_deg / avg_degree
        else:
            heterogeneity = 0.0

        # Degree Centralization: sum(max_deg - d_i) / ((N-1)(N-2))
        if num_nodes > 2:
            num_factor = float((num_nodes - 1) * (num_nodes - 2))
            deg_centralization = sum(max_deg - d for d in deg_values) / num_factor
        else:
            deg_centralization = 0.0

        # Network Density
        density = nx.density(G)

        # 2. Degree Distribution Table
        deg_counts = Counter(deg_values)
        deg_dist_list = []
        for k in sorted(deg_counts.keys()):
            count = deg_counts[k]
            prob = count / float(num_nodes)
            deg_dist_list.append({
                "Degree": int(k),
                "Count": int(count),
                "Frequency": round(prob, 4),
                "Cumulative_Probability": 0.0 # set below
            })

        # Calculate cumulative probability
        cum = 0.0
        for item in deg_dist_list:
            cum += item["Frequency"]
            item["Cumulative_Probability"] = round(cum, 4)

        # 3. Clustering Coefficients
        clustering_dict = nx.clustering(G)
        avg_clustering = sum(clustering_dict.values()) / float(num_nodes) if num_nodes > 0 else 0.0

        # Clustering coefficient vs degree C(k)
        deg_to_clusterings = {}
        for n, deg in degrees.items():
            deg_to_clusterings.setdefault(deg, []).append(clustering_dict[n])

        clustering_by_deg_list = []
        for k in sorted(deg_to_clusterings.keys()):
            vals = deg_to_clusterings[k]
            clustering_by_deg_list.append({
                "Degree": int(k),
                "Node_Count": len(vals),
                "Avg_Clustering_Coefficient": round(sum(vals) / float(len(vals)), 4)
            })

        # 4. Connected Components & Shortest Paths
        components = list(nx.connected_components(G))
        comp_count = len(components)
        giant_comp = max(components, key=len) if components else set()
        giant_size = len(giant_comp)
        giant_ratio = giant_size / float(num_nodes) if num_nodes > 0 else 0.0
        isolated_nodes = [n for n, d in degrees.items() if d == 0]

        # Calculate all shortest paths within connected components
        path_lengths_counter = Counter()
        total_paths = 0
        total_path_length_sum = 0
        diameter = 0
        radius = 0

        # On giant component
        if giant_size > 1:
            giant_subgraph = G.subgraph(giant_comp)
            try:
                diameter = nx.diameter(giant_subgraph)
                radius = nx.radius(giant_subgraph)
            except Exception:
                diameter = 0
                radius = 0

        # Shortest path distribution across all reachable pairs
        for comp in components:
            if len(comp) > 1:
                sub = G.subgraph(comp)
                for source in sub.nodes():
                    lengths = nx.single_source_shortest_path_length(sub, source)
                    for target, dist in lengths.items():
                        if source < target: # avoid double counting undirected
                            path_lengths_counter[dist] += 1
                            total_paths += 1
                            total_path_length_sum += dist

        avg_path_length = (total_path_length_sum / float(total_paths)) if total_paths > 0 else 0.0

        shortest_path_dist_list = []
        for d in sorted(path_lengths_counter.keys()):
            cnt = path_lengths_counter[d]
            shortest_path_dist_list.append({
                "Shortest_Path_Length": int(d),
                "Pair_Count": int(cnt),
                "Frequency": round(cnt / float(total_paths), 4) if total_paths > 0 else 0.0
            })

        # Self-loops
        self_loops = list(nx.selfloop_edges(G))

        # Node level table
        node_records = []
        for n in G.nodes():
            node_records.append({
                "Node": str(n),
                "Type": G.nodes[n].get("type", "Unknown"),
                "Degree": degrees.get(n, 0),
                "Clustering_Coefficient": round(clustering_dict.get(n, 0.0), 4),
                "Neighborhood_Connectivity": round(
                    sum(degrees.get(nbr, 0) for nbr in G.neighbors(n)) / float(max(1, degrees.get(n, 0))), 2
                )
            })
        node_metrics_df = pd.DataFrame(node_records)

        summary = {
            "number_of_nodes": num_nodes,
            "number_of_edges": num_edges,
            "avg_degree": round(avg_degree, 2),
            "max_degree": max_deg,
            "min_degree": min_deg,
            "network_density": round(density, 4),
            "network_heterogeneity": round(heterogeneity, 3),
            "network_centralization": round(deg_centralization, 4),
            "avg_clustering_coeff": round(avg_clustering, 4),
            "characteristic_path_length": round(avg_path_length, 3),
            "network_diameter": diameter,
            "network_radius": radius,
            "connected_components_count": comp_count,
            "giant_component_nodes": giant_size,
            "giant_component_ratio": round(giant_ratio * 100, 1),
            "isolated_nodes_count": len(isolated_nodes),
            "self_loops_count": len(self_loops)
        }

        return {
            "summary": summary,
            "degree_distribution": deg_dist_list,
            "shortest_path_distribution": shortest_path_dist_list,
            "clustering_by_degree": clustering_by_deg_list,
            "node_metrics_df": node_metrics_df
        }

    @classmethod
    def get_summary_dataframe(cls, G: nx.Graph) -> pd.DataFrame:
        """Returns a clean 2-column DataFrame of network statistics for display."""
        metrics = cls.analyze_network(G)["summary"]
        friendly_names = {
            "number_of_nodes": "Number of Nodes",
            "number_of_edges": "Number of Edges",
            "avg_degree": "Average Node Degree",
            "max_degree": "Maximum Node Degree",
            "min_degree": "Minimum Node Degree",
            "network_density": "Network Density",
            "network_heterogeneity": "Network Heterogeneity",
            "network_centralization": "Network Centralization",
            "avg_clustering_coeff": "Avg. Clustering Coefficient",
            "characteristic_path_length": "Characteristic Path Length",
            "network_diameter": "Network Diameter",
            "network_radius": "Network Radius",
            "connected_components_count": "Connected Components",
            "giant_component_nodes": "Giant Component Nodes",
            "giant_component_ratio": "Giant Component Ratio (%)",
            "isolated_nodes_count": "Isolated Nodes",
            "self_loops_count": "Self-Loops"
        }
        rows = [{"Statistic Parameter": friendly_names.get(k, k), "Value": str(v)} for k, v in metrics.items()]
        return pd.DataFrame(rows)
