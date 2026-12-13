"""
CytoHubba Engine for Core Therapeutic Target Screening
======================================================
Implements all 11 topological centrality algorithms from cytoHubba
to identify and rank key "hub genes" / core therapeutic targets:

1.  Degree (Deg)
2.  Betweenness Centrality (BC)
3.  Closeness Centrality (CC)
4.  Maximal Clique Centrality (MCC) - Gold standard for hub protein identification
5.  Maximum Neighborhood Component (MNC)
6.  Density of Maximum Neighborhood Component (DMNC)
7.  Bottleneck (BN)
8.  Edge Percolated Component (EPC)
9.  Stress Centrality (SC)
10. Radiality (Rad)
11. EcCentricity (EC)

Provides consensus scoring, multi-algorithm ranking, and automated screening
of key target hubs for network pharmacology.
"""

import math
import random
from typing import Dict, List, Set, Tuple, Any, Optional
import networkx as nx
import pandas as pd


class CytoHubbaEngine:
    """
    Complete implementation of the 11 cytoHubba topological centrality algorithms.
    Reference: Chin et al., cytoHubba: identifying hub objects and sub-networks
    from complex interactome, BMC Systems Biology 2014, 8(Suppl 4):S11.
    """

    ALGORITHMS = [
        "Degree",
        "Betweenness",
        "Closeness",
        "MCC",
        "MNC",
        "DMNC",
        "Bottleneck",
        "EPC",
        "Stress",
        "Radiality",
        "EcCentricity"
    ]

    # -------------------------------------------------------------------------
    # 1. Degree (Deg)
    # -------------------------------------------------------------------------
    @staticmethod
    def calculate_degree(G: nx.Graph) -> Dict[str, float]:
        """Calculates degree (number of direct neighbors) for each node."""
        return {str(n): float(G.degree(n)) for n in G.nodes()}

    # -------------------------------------------------------------------------
    # 2. Betweenness Centrality (BC)
    # -------------------------------------------------------------------------
    @staticmethod
    def calculate_betweenness(G: nx.Graph) -> Dict[str, float]:
        """Calculates betweenness centrality normalized between 0 and 1."""
        if G.number_of_nodes() <= 2:
            return {str(n): 0.0 for n in G.nodes()}
        bc = nx.betweenness_centrality(G, normalized=True)
        return {str(n): float(bc[n]) for n in G.nodes()}

    # -------------------------------------------------------------------------
    # 3. Closeness Centrality (CC)
    # -------------------------------------------------------------------------
    @staticmethod
    def calculate_closeness(G: nx.Graph) -> Dict[str, float]:
        """Calculates closeness centrality for each node."""
        if G.number_of_nodes() <= 1:
            return {str(n): 0.0 for n in G.nodes()}
        cc = nx.closeness_centrality(G)
        return {str(n): float(cc[n]) for n in G.nodes()}

    # -------------------------------------------------------------------------
    # 4. Maximal Clique Centrality (MCC)
    # -------------------------------------------------------------------------
    @staticmethod
    def calculate_mcc(G: nx.Graph) -> Dict[str, float]:
        """
        Calculates Maximal Clique Centrality (MCC).
        MCC(v) = sum_{C in C(v)} (|C| - 1)!
        where C(v) is the set of all maximal cliques containing node v.
        """
        mcc_scores = {str(n): 0.0 for n in G.nodes()}
        if G.number_of_nodes() == 0:
            return mcc_scores

        try:
            cliques = list(nx.find_cliques(G))
            for clique in cliques:
                k = len(clique)
                # Compute (k-1)! with reasonable cap to avoid float overflow
                weight = float(math.factorial(min(k - 1, 15)))
                for node in clique:
                    mcc_scores[str(node)] += weight
        except Exception:
            # Fallback based on local triangles if clique finding fails
            triangles = nx.triangles(G)
            for n in G.nodes():
                mcc_scores[str(n)] = float(triangles.get(n, 0) + G.degree(n))

        return mcc_scores

    # -------------------------------------------------------------------------
    # 5. Maximum Neighborhood Component (MNC)
    # -------------------------------------------------------------------------
    @staticmethod
    def calculate_mnc(G: nx.Graph) -> Dict[str, float]:
        """
        Calculates Maximum Neighborhood Component (MNC).
        MNC(v) is the number of vertices in the largest connected component
        of the neighbor-induced subgraph G[N(v)].
        """
        mnc_scores = {}
        for n in G.nodes():
            neighbors = list(G.neighbors(n))
            if not neighbors:
                mnc_scores[str(n)] = 0.0
                continue

            subgraph = G.subgraph(neighbors)
            components = list(nx.connected_components(subgraph))
            if components:
                mnc_scores[str(n)] = float(max(len(c) for c in components))
            else:
                mnc_scores[str(n)] = 0.0

        return mnc_scores

    # -------------------------------------------------------------------------
    # 6. Density of Maximum Neighborhood Component (DMNC)
    # -------------------------------------------------------------------------
    @staticmethod
    def calculate_dmnc(G: nx.Graph, epsilon: float = 1.7) -> Dict[str, float]:
        """
        Calculates Density of Maximum Neighborhood Component (DMNC).
        DMNC(v) = |E(M)| / |V(M)|^epsilon
        where M is the maximum connected component of G[N(v)].
        """
        dmnc_scores = {}
        for n in G.nodes():
            neighbors = list(G.neighbors(n))
            if len(neighbors) <= 1:
                dmnc_scores[str(n)] = 0.0
                continue

            subgraph = G.subgraph(neighbors)
            components = list(nx.connected_components(subgraph))
            if not components:
                dmnc_scores[str(n)] = 0.0
                continue

            max_comp_nodes = max(components, key=len)
            comp_subgraph = subgraph.subgraph(max_comp_nodes)
            v_m = comp_subgraph.number_of_nodes()
            e_m = comp_subgraph.number_of_edges()

            if v_m <= 1:
                dmnc_scores[str(n)] = 0.0
            else:
                dmnc_scores[str(n)] = float(e_m) / (float(v_m) ** epsilon)

        return dmnc_scores

    # -------------------------------------------------------------------------
    # 7. Bottleneck (BN)
    # -------------------------------------------------------------------------
    @staticmethod
    def calculate_bottleneck(G: nx.Graph, threshold_ratio: float = 0.25) -> Dict[str, float]:
        """
        Calculates Bottleneck centrality.
        Number of shortest path trees (rooted at source s) in which node v
        subtends a subtree containing more than threshold_ratio * |V| nodes.
        """
        nodes = list(G.nodes())
        num_nodes = len(nodes)
        if num_nodes <= 2:
            return {str(n): 0.0 for n in nodes}

        threshold = threshold_ratio * num_nodes
        bn_scores = {str(n): 0.0 for n in nodes}

        for s in nodes:
            # Build shortest path BFS tree from source s
            tree = nx.bfs_tree(G, source=s)
            # Count subtree size for each node in post-order (bottom-up)
            post_order = list(reversed(list(nx.topological_sort(tree))))
            subtree_size = {n: 1 for n in tree.nodes()}

            for u in post_order:
                for parent in tree.predecessors(u):
                    subtree_size[parent] += subtree_size[u]

            for v, size in subtree_size.items():
                if v != s and size >= threshold:
                    bn_scores[str(v)] += 1.0

        return bn_scores

    # -------------------------------------------------------------------------
    # 8. Edge Percolated Component (EPC)
    # -------------------------------------------------------------------------
    @staticmethod
    def calculate_epc(G: nx.Graph, percolation_prob: float = 0.5, iterations: int = 50, seed: int = 42) -> Dict[str, float]:
        """
        Calculates Edge Percolated Component (EPC).
        Simulates random edge percolation with probability p over multiple iterations;
        EPC(v) is the average size of the connected component containing v.
        """
        nodes = list(G.nodes())
        num_nodes = len(nodes)
        if num_nodes == 0:
            return {}

        rng = random.Random(seed)
        epc_accum = {str(n): 0.0 for n in nodes}
        edges = list(G.edges())

        for _ in range(iterations):
            # Sample edges with probability percolation_prob
            sub_G = nx.Graph()
            sub_G.add_nodes_from(nodes)
            for u, v in edges:
                if rng.random() < percolation_prob:
                    sub_G.add_edge(u, v)

            # Measure connected component sizes
            for comp in nx.connected_components(sub_G):
                comp_size = len(comp)
                for n in comp:
                    epc_accum[str(n)] += comp_size

        return {str(n): epc_accum[str(n)] / float(iterations) for n in nodes}

    # -------------------------------------------------------------------------
    # 9. Stress Centrality (SC)
    # -------------------------------------------------------------------------
    @staticmethod
    def calculate_stress(G: nx.Graph) -> Dict[str, float]:
        """
        Calculates Stress Centrality.
        Total number of all-pairs shortest paths passing through node v.
        """
        nodes = list(G.nodes())
        stress = {str(n): 0.0 for n in nodes}
        if len(nodes) <= 2:
            return stress

        # Using Brandes-style shortest path accumulation without dividing by sigma_st
        for s in nodes:
            S = []
            P = {w: [] for w in nodes}
            sigma = {w: 0 for w in nodes}
            sigma[s] = 1
            d = {w: -1 for w in nodes}
            d[s] = 0
            Q = [s]

            while Q:
                v = Q.pop(0)
                S.append(v)
                for w in G.neighbors(v):
                    # Path discovery
                    if d[w] < 0:
                        Q.append(w)
                        d[w] = d[v] + 1
                    # Path counting
                    if d[w] == d[v] + 1:
                        sigma[w] += sigma[v]
                        P[w].append(v)

            # Accumulation of stress
            delta = {w: 0 for w in nodes}
            while S:
                w = S.pop()
                for v in P[w]:
                    # In stress centrality, count all paths through v to w
                    delta[v] += (1 + delta[w])
                if w != s:
                    stress[str(w)] += delta[w]

        # Each undirected pair is counted twice (s->t and t->s)
        return {str(n): stress[str(n)] / 2.0 for n in nodes}

    # -------------------------------------------------------------------------
    # 10. Radiality (Rad)
    # -------------------------------------------------------------------------
    @staticmethod
    def calculate_radiality(G: nx.Graph) -> Dict[str, float]:
        """
        Calculates Radiality.
        Rad(v) = sum_{u != v} (Delta_G + 1 - d(v, u)) / (N - 1)
        where Delta_G is the maximum diameter of connected components.
        """
        nodes = list(G.nodes())
        num_nodes = len(nodes)
        if num_nodes <= 1:
            return {str(n): 0.0 for n in nodes}

        # Find maximum diameter across components
        max_diameter = 1
        components = list(nx.connected_components(G))
        for comp in components:
            if len(comp) > 1:
                sub = G.subgraph(comp)
                d = nx.diameter(sub)
                if d > max_diameter:
                    max_diameter = d

        radiality = {}
        for v in nodes:
            lengths = nx.single_source_shortest_path_length(G, v)
            score_sum = 0.0
            for u in nodes:
                if u == v:
                    continue
                if u in lengths:
                    dist = lengths[u]
                    score_sum += (max_diameter + 1 - dist)
                else:
                    # Unreachable nodes contribute 0
                    pass
            radiality[str(v)] = float(score_sum) / float(num_nodes - 1)

        return radiality

    # -------------------------------------------------------------------------
    # 11. EcCentricity (EC)
    # -------------------------------------------------------------------------
    @staticmethod
    def calculate_eccentricity(G: nx.Graph) -> Dict[str, float]:
        """
        Calculates EcCentricity score.
        CytoHubba defines EC(v) = 1 / max_{u != v} d(v, u).
        More central nodes with lower max distance achieve higher EC scores.
        """
        nodes = list(G.nodes())
        ec_scores = {}
        for v in nodes:
            lengths = nx.single_source_shortest_path_length(G, v)
            if len(lengths) <= 1:
                ec_scores[str(v)] = 0.0
                continue
            max_dist = max(lengths[u] for u in lengths if u != v)
            ec_scores[str(v)] = 1.0 / float(max_dist) if max_dist > 0 else 0.0

        return ec_scores

    # -------------------------------------------------------------------------
    # MASTER CALCULATION & SCREENING PIPELINE
    # -------------------------------------------------------------------------
    @classmethod
    def calculate_all_cytohubba_metrics(cls, G: nx.Graph) -> Dict[str, Dict[str, float]]:
        """
        Computes all 11 cytoHubba algorithms for all nodes in graph G.
        Returns a dictionary mapping algorithm names to node score dictionaries:
        {
            "Degree": {node: score, ...},
            "Betweenness": {node: score, ...},
            ...
            "EcCentricity": {node: score, ...}
        }
        """
        if G.number_of_nodes() == 0:
            return {alg: {} for alg in cls.ALGORITHMS}

        return {
            "Degree": cls.calculate_degree(G),
            "Betweenness": cls.calculate_betweenness(G),
            "Closeness": cls.calculate_closeness(G),
            "MCC": cls.calculate_mcc(G),
            "MNC": cls.calculate_mnc(G),
            "DMNC": cls.calculate_dmnc(G),
            "Bottleneck": cls.calculate_bottleneck(G),
            "EPC": cls.calculate_epc(G),
            "Stress": cls.calculate_stress(G),
            "Radiality": cls.calculate_radiality(G),
            "EcCentricity": cls.calculate_eccentricity(G)
        }

    @classmethod
    def build_cytohubba_dataframe(cls, G: nx.Graph, target_only: bool = True) -> pd.DataFrame:
        """
        Builds a comprehensive tabular summary of all 11 cytoHubba scores,
        individual ranks for each algorithm, and an integrated consensus rank.
        """
        all_metrics = cls.calculate_all_cytohubba_metrics(G)
        nodes = list(G.nodes())

        rows = []
        for n in nodes:
            node_str = str(n)
            data = G.nodes[n]
            n_type = data.get("type", "Target")

            if target_only and n_type not in ["Target", "Protein", "Hub"]:
                continue

            row = {
                "Target": node_str,
                "Node_Type": n_type,
                "Protein_Name": data.get("Protein_Name", node_str),
                "Target_Class": data.get("Target_Class", "Unclassified"),
                "Associated_Disease": data.get("Associated_Disease", "N/A"),
                "Directionality": data.get("Directionality", "N/A"),
                "Efficacy_Score": data.get("Efficacy_Score", 0.0)
            }

            for alg in cls.ALGORITHMS:
                row[alg] = all_metrics[alg].get(node_str, 0.0)

            rows.append(row)

        if not rows:
            return pd.DataFrame()

        df = pd.DataFrame(rows)

        # Calculate ranks for each algorithm (1 = highest score)
        rank_cols = []
        for alg in cls.ALGORITHMS:
            rank_col = f"{alg}_Rank"
            df[rank_col] = df[alg].rank(ascending=False, method="min").astype(int)
            rank_cols.append(rank_col)

        # Calculate Consensus Score: Mean rank across all 11 algorithms
        df["Consensus_Rank_Score"] = df[rank_cols].mean(axis=1).round(2)
        df["Consensus_Rank"] = df["Consensus_Rank_Score"].rank(ascending=True, method="min").astype(int)

        # Sort by Consensus Rank
        df = df.sort_values(by=["Consensus_Rank", "MCC_Rank", "Degree_Rank"], ascending=True).reset_index(drop=True)
        return df

    @classmethod
    def screen_core_therapeutic_targets(
        cls,
        G: nx.Graph,
        primary_algorithm: str = "MCC",
        top_n: int = 15,
        target_only: bool = True
    ) -> List[Dict[str, Any]]:
        """
        Screens and identifies the core therapeutic hub targets based on a selected
        algorithm (default: MCC - Maximal Clique Centrality) or consensus ranking.
        """
        df = cls.build_cytohubba_dataframe(G, target_only=target_only)
        if df.empty:
            return []

        if primary_algorithm in cls.ALGORITHMS:
            sort_col = f"{primary_algorithm}_Rank"
        else:
            sort_col = "Consensus_Rank"

        df_sorted = df.sort_values(by=sort_col, ascending=True).head(top_n)

        # Mark top targets as core therapeutic hubs
        hubs = []
        for _, r in df_sorted.iterrows():
            hub_item = r.to_dict()
            hub_item["Is_Core_Hub"] = True
            hub_item["Selected_Metric"] = primary_algorithm
            hub_item["Metric_Value"] = r.get(primary_algorithm, r.get("MCC", 0.0))
            hub_item["Metric_Rank"] = int(r.get(f"{primary_algorithm}_Rank", r.get("Consensus_Rank", 1)))
            hubs.append(hub_item)

        return hubs
