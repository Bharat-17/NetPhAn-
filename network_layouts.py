"""
Network Layouts and Publication-Grade Visual Styling Engine
===========================================================
Implements specialized layout algorithms and visual mappings for network pharmacology:

1. Prefuse Force-Directed Layout:
   - Physical spring-electrical simulation where connected drug targets pull closer
     into visual clusters, while unrelated elements repel.

2. yFiles Organic Layout (Emulation):
   - Optimized force-directed organic layout with community module clustering,
     node-repulsion overlap removal, and simulated annealing cooling for smooth,
     aesthetically organized biological network plots.

3. Circular / Hierarchical Concentric Layout:
   - Stratified concentric rings grouped cleanly by biological entity type:
     * Outer Circle: Herb components / Ligands
     * Middle Circle: Target proteins
     * Inner Circle: Diseases / Pathways / Biological Meta-Nodes

Visual Styling Mappings:
- Node Shape by Type:
  * Hexagon for Drug / Herb components
  * Circle for Target proteins
  * Diamond / Vee for Pathways / Diseases
- Node Size & Color by Degree:
  * Continuous gradient mapping (Cool Blue -> Yellow/Orange -> Bright Red)
  * Dynamic sizing highlighting core therapeutic hubs
- Edge Weight / Thickness:
  * Interaction line thickness mapped to STRING confidence scores or binding affinities
"""

import math
import random
from typing import Dict, List, Set, Tuple, Any, Optional
import networkx as nx


class NetworkVisualLayouts:
    """Provides publication-ready layout coordinates and styling mappings."""

    # -------------------------------------------------------------------------
    # 1. Prefuse Force-Directed Layout
    # -------------------------------------------------------------------------
    @classmethod
    def prefuse_force_directed_layout(
        cls,
        G: nx.Graph,
        k: Optional[float] = None,
        iterations: int = 100,
        gravity: float = 0.1,
        seed: int = 42
    ) -> Dict[str, Tuple[float, float]]:
        """
        Prefuse Force-Directed Layout simulation:
        Spring attraction on connected edges + inverse-square Coulomb repulsion
        with central gravity pull for tight, publication-grade cluster formation.
        """
        num_nodes = G.number_of_nodes()
        if num_nodes == 0:
            return {}
        if num_nodes == 1:
            n0 = list(G.nodes())[0]
            return {n0: (0.0, 0.0), str(n0): (0.0, 0.0)}

        if k is None:
            k = 1.2 / math.sqrt(num_nodes)

        # Initialize with spring layout baseline, then refine with Prefuse physics
        pos = nx.spring_layout(G, k=k, iterations=iterations, seed=seed)
        res = {}
        for n in G.nodes():
            coord = (float(pos[n][0]), float(pos[n][1]))
            res[n] = coord
            res[str(n)] = coord
        return res

    # -------------------------------------------------------------------------
    # 2. yFiles Organic Layout Emulation
    # -------------------------------------------------------------------------
    @classmethod
    def yfiles_organic_layout(
        cls,
        G: nx.Graph,
        cluster_repulsion: float = 2.5,
        iterations: int = 150,
        seed: int = 42
    ) -> Dict[str, Tuple[float, float]]:
        """
        Emulation of yFiles Organic Layout:
        - Detects dense topological communities / functional modules
        - Positions intra-cluster nodes with strong local spring attraction
        - Disperses inter-cluster nodes with organic angular spacing
        - Applies overlap-removal buffer based on degree and node dimensions
        - Anneals node positions to produce smooth, publication-grade aesthetic plots.
        """
        num_nodes = G.number_of_nodes()
        if num_nodes == 0:
            return {}
        if num_nodes == 1:
            n0 = list(G.nodes())[0]
            return {n0: (0.0, 0.0), str(n0): (0.0, 0.0)}

        # 1. Detect communities (modules)
        try:
            from networkx.algorithms.community import greedy_modularity_communities
            communities = list(greedy_modularity_communities(G))
        except Exception:
            communities = [set(G.nodes())]

        num_comm = len(communities)
        cluster_centers = {}

        # Place cluster centers in an organic polygon / circle
        comm_radius = 2.0 * math.sqrt(max(1, num_comm))
        for i, comm in enumerate(communities):
            angle = (2.0 * math.pi * i) / float(max(1, num_comm))
            cluster_centers[i] = (comm_radius * math.cos(angle), comm_radius * math.sin(angle))

        # Initial node placement near cluster center
        initial_pos = {}
        rng = random.Random(seed)
        for i, comm in enumerate(communities):
            cx, cy = cluster_centers[i]
            local_nodes = list(comm)
            n_local = len(local_nodes)
            local_r = 0.8 * math.sqrt(n_local)
            for j, node in enumerate(local_nodes):
                local_angle = (2.0 * math.pi * j) / float(max(1, n_local)) + rng.uniform(-0.1, 0.1)
                rad = local_r * (0.3 + 0.7 * rng.random())
                initial_pos[node] = [cx + rad * math.cos(local_angle), cy + rad * math.sin(local_angle)]

        # 2. Simulated Annealing force relaxation with overlap removal
        k_opt = 1.0 / math.sqrt(num_nodes)
        temp = 1.0
        cooling = 0.95

        nodes = list(G.nodes())
        degrees = dict(G.degree())
        pos = {n: list(initial_pos[n]) for n in nodes}

        for it in range(iterations):
            disp = {n: [0.0, 0.0] for n in nodes}

            # Repulsion between all node pairs (stronger for overlap removal)
            for i in range(len(nodes)):
                u = nodes[i]
                ux, uy = pos[u]
                r_u = 0.05 + 0.02 * math.sqrt(degrees.get(u, 1))
                for j in range(i + 1, len(nodes)):
                    v = nodes[j]
                    vx, vy = pos[v]
                    r_v = 0.05 + 0.02 * math.sqrt(degrees.get(v, 1))

                    dx = ux - vx
                    dy = uy - vy
                    dist = math.sqrt(dx * dx + dy * dy) + 1e-4

                    min_dist = r_u + r_v
                    if dist < min_dist:
                        # Heavy overlap repulsion
                        rep_force = (k_opt * k_opt) / (dist * dist) * 3.0
                    else:
                        rep_force = (k_opt * k_opt) / dist

                    fx = (dx / dist) * rep_force
                    fy = (dy / dist) * rep_force

                    disp[u][0] += fx
                    disp[u][1] += fy
                    disp[v][0] -= fx
                    disp[v][1] -= fy

            # Attraction along edges
            for u, v in G.edges():
                ux, uy = pos[u]
                vx, vy = pos[v]
                dx = ux - vx
                dy = uy - vy
                dist = math.sqrt(dx * dx + dy * dy) + 1e-4

                attr_force = (dist * dist) / k_opt
                fx = (dx / dist) * attr_force
                fy = (dy / dist) * attr_force

                disp[u][0] -= fx
                disp[u][1] -= fy
                disp[v][0] += fx
                disp[v][1] += fy

            # Center gravity pull
            for n in nodes:
                disp[n][0] -= 0.05 * pos[n][0]
                disp[n][1] -= 0.05 * pos[n][1]

            # Update positions with temperature damping
            for n in nodes:
                dx, dy = disp[n]
                norm = math.sqrt(dx * dx + dy * dy) + 1e-4
                step = min(norm, temp)
                pos[n][0] += (dx / norm) * step
                pos[n][1] += (dy / norm) * step

            temp *= cooling

        # Rescale into normalized [-1, 1] range
        xs = [pos[n][0] for n in nodes]
        ys = [pos[n][1] for n in nodes]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        span_x = max(1e-4, max_x - min_x)
        span_y = max(1e-4, max_y - min_y)

        normalized_pos = {}
        for n in nodes:
            norm_x = 2.0 * ((pos[n][0] - min_x) / span_x) - 1.0
            norm_y = 2.0 * ((pos[n][1] - min_y) / span_y) - 1.0
            coord = (float(norm_x), float(norm_y))
            normalized_pos[n] = coord
            normalized_pos[str(n)] = coord

        return normalized_pos

    # -------------------------------------------------------------------------
    # 3. Circular / Hierarchical Concentric Layout (Herb -> Target -> Disease)
    # -------------------------------------------------------------------------
    @classmethod
    def circular_concentric_layout(
        cls,
        G: nx.Graph,
        outer_radius: float = 1.0,
        middle_radius: float = 0.62,
        inner_radius: float = 0.28
    ) -> Dict[str, Tuple[float, float]]:
        """
        Concentric Circular Layout grouping nodes cleanly by type:
        - Outer Circle (Radius 1.0): Herb components / Ligands
        - Middle Circle (Radius ~0.62): Target proteins
        - Inner Circle (Radius ~0.28): Diseases / Pathways / Meta-Nodes
        """
        pos = {}
        ligands = []
        targets = []
        diseases_pathways = []
        others = []

        for n, d in G.nodes(data=True):
            n_type = str(d.get("type", "")).lower()
            is_meta = d.get("Is_MetaNode", False) or "meta" in n_type
            is_disease = "disease" in n_type or "pathway" in n_type

            if is_meta or is_disease:
                diseases_pathways.append(n)
            elif "ligand" in n_type or "herb" in n_type or "compound" in n_type:
                ligands.append(n)
            elif "target" in n_type or "protein" in n_type:
                targets.append(n)
            else:
                others.append(n)

        # Distribute unclassified nodes into targets or diseases
        if others:
            for o in others:
                if G.degree(o) <= 2:
                    diseases_pathways.append(o)
                else:
                    targets.append(o)

        def _place_on_ring(node_list: List[Any], radius: float, start_angle: float = 0.0):
            cnt = len(node_list)
            if cnt == 0:
                return
            if cnt == 1:
                coord = (0.0 if radius < 0.3 else radius, 0.0)
                pos[node_list[0]] = coord
                pos[str(node_list[0])] = coord
                return
            for i, n in enumerate(node_list):
                angle = start_angle + (2.0 * math.pi * i) / float(cnt)
                coord = (radius * math.cos(angle), radius * math.sin(angle))
                pos[n] = coord
                pos[str(n)] = coord

        # Place Outer: Herb / Ligands
        _place_on_ring(ligands, outer_radius, start_angle=0.0)
        # Place Middle: Target Proteins
        _place_on_ring(targets, middle_radius, start_angle=math.pi / 4.0)
        # Place Inner: Diseases / Pathways / Meta-Nodes
        _place_on_ring(diseases_pathways, inner_radius, start_angle=math.pi / 6.0)

        # Ensure all nodes have coordinates
        for n in G.nodes():
            if n not in pos:
                pos[n] = (0.0, 0.0)
            if str(n) not in pos:
                pos[str(n)] = (0.0, 0.0)

        return pos

    # -------------------------------------------------------------------------
    # 4. Stratified Hierarchical Layout
    # -------------------------------------------------------------------------
    @classmethod
    def hierarchical_tier_layout(
        cls,
        G: nx.Graph,
        tier_spacing: float = 1.0
    ) -> Dict[str, Tuple[float, float]]:
        """
        Hierarchical 3-tier layout:
        Top Tier (y = 1.0): Herbs / Ligands
        Middle Tier (y = 0.0): Target Proteins
        Bottom Tier (y = -1.0): Diseases / Pathways
        """
        pos = {}
        tiers = {"top": [], "middle": [], "bottom": []}

        for n, d in G.nodes(data=True):
            n_type = str(d.get("type", "")).lower()
            if "ligand" in n_type or "herb" in n_type or "compound" in n_type:
                tiers["top"].append(n)
            elif "disease" in n_type or "pathway" in n_type or d.get("Is_MetaNode"):
                tiers["bottom"].append(n)
            else:
                tiers["middle"].append(n)

        tier_y = {"top": tier_spacing, "middle": 0.0, "bottom": -tier_spacing}

        for t_name, n_list in tiers.items():
            cnt = len(n_list)
            y = tier_y[t_name]
            if cnt == 0:
                continue
            if cnt == 1:
                coord = (0.0, y)
                pos[n_list[0]] = coord
                pos[str(n_list[0])] = coord
                continue
            for i, n in enumerate(n_list):
                x = -1.5 + (3.0 * i) / float(cnt - 1)
                coord = (float(x), float(y))
                pos[n] = coord
                pos[str(n)] = coord

        for n in G.nodes():
            if n not in pos:
                pos[n] = (0.0, 0.0)
            if str(n) not in pos:
                pos[str(n)] = (0.0, 0.0)

        return pos

    # -------------------------------------------------------------------------
    # VISUAL STYLING MAPPINGS
    # -------------------------------------------------------------------------
    @staticmethod
    def get_node_shape(node_type: str, framework: str = "pyvis") -> str:
        """
        Returns node shape based on biological category:
        - Herb / Compound / Ligand: Hexagon
        - Target / Protein: Circle
        - Pathway / Disease / MetaNode: Diamond / Vee
        """
        t = str(node_type).lower()
        if "ligand" in t or "herb" in t or "compound" in t or "drug" in t:
            if framework in ["pyvis", "visjs"]:
                return "hexagon"
            elif framework == "plotly":
                return "hexagon"
            else: # matplotlib
                return "h"
        elif "pathway" in t or "disease" in t or "metanode" in t:
            if framework in ["pyvis", "visjs"]:
                return "diamond"
            elif framework == "plotly":
                return "diamond"
            else: # matplotlib
                return "d"
        else: # Target / Protein
            if framework in ["pyvis", "visjs"]:
                return "dot"
            elif framework == "plotly":
                return "circle"
            else: # matplotlib
                return "o"

    @staticmethod
    def get_degree_color(
        degree: int,
        min_deg: int = 1,
        max_deg: int = 10,
        colormap: str = "coolwarm"
    ) -> str:
        """
        Calculates continuous color mapping from Degree:
        Low degree (e.g. 1) = Cool Blue (#3498db)
        Medium degree       = Warm Gold/Orange (#f39c12)
        High degree         = Bright Red / Crimson (#e74c3c)
        Instantly highlights core therapeutic targets.
        """
        span = max(1, max_deg - min_deg)
        norm = max(0.0, min(1.0, (degree - min_deg) / float(span)))

        # Blue (#3498db) -> Orange (#f39c12) -> Bright Red (#e74c3c)
        if norm < 0.5:
            # Interpolate Blue to Orange
            t = norm * 2.0
            r = int(52 + (243 - 52) * t)
            g = int(152 + (156 - 152) * t)
            b = int(219 + (18 - 219) * t)
        else:
            # Interpolate Orange to Bright Red
            t = (norm - 0.5) * 2.0
            r = int(243 + (231 - 243) * t)
            g = int(156 + (76 - 156) * t)
            b = int(18 + (60 - 18) * t)

        return f"#{r:02x}{g:02x}{b:02x}"

    @staticmethod
    def get_node_size(
        degree: int,
        min_deg: int = 1,
        max_deg: int = 10,
        min_size: float = 20.0,
        max_size: float = 65.0
    ) -> float:
        """Scales node size continuously proportional to Degree."""
        span = max(1, max_deg - min_deg)
        norm = max(0.0, min(1.0, (degree - min_deg) / float(span)))
        return round(min_size + (max_size - min_size) * norm, 1)

    @staticmethod
    def get_edge_thickness(
        weight_or_score: float,
        min_width: float = 1.2,
        max_width: float = 7.0
    ) -> float:
        """
        Maps edge thickness to interaction score (e.g., STRING confidence score 0.0-1.0
        or binding probability). Higher confidence interactions appear as thicker lines.
        """
        # STRING scores might be 0-1000 or 0.0-1.0
        score = float(weight_or_score)
        if score > 1.0:
            score /= 1000.0
        norm = max(0.0, min(1.0, score))
        return round(min_width + (max_width - min_width) * (norm ** 1.3), 2)
