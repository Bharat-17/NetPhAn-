"""
STRING Database Integration Module
==================================
Directly imports and integrates Protein-Protein Interaction (PPI) data from
the STRING database (https://string-db.org/) for network pharmacology analysis.

Supported Species:
- 9606: Homo sapiens (Human)
- 10090: Mus musculus (Mouse)
- 10116: Rattus norvegicus (Rat)

Capabilities:
- Direct PPI query for target genes with customizable confidence thresholds (150-900)
- Detailed sub-score decomposition (Experimental, Database, Coexpression, Textmining)
- Interactor expansion to discover novel secondary drug target interactors
- Automated graph integration mapping confidence scores to edge weights
"""

from typing import Dict, List, Set, Tuple, Any, Optional
import threading
import requests
import networkx as nx


class StringDBPredictor:
    """Integration module for STRING Database API v11.5 / v12.0."""
    _cache = {}
    _cache_lock = threading.Lock()

    BASE_URL = "https://string-db.org/api/json/network"
    INTERACTION_PARTNERS_URL = "https://string-db.org/api/json/interaction_partners"
    ENRICHMENT_URL = "https://string-db.org/api/json/enrichment"

    SPECIES_TAXIDS = {
        "homo sapiens": 9606,
        "human": 9606,
        "mus musculus": 10090,
        "mouse": 10090,
        "rattus norvegicus": 10116,
        "rat": 10116
    }

    @classmethod
    def resolve_taxid(cls, species: Any) -> int:
        """Resolves species name or taxid to an integer NCBI taxonomy identifier."""
        if isinstance(species, int):
            return species
        if isinstance(species, str):
            clean = species.strip().lower()
            for k, tax in cls.SPECIES_TAXIDS.items():
                if k in clean:
                    return tax
        return 9606  # default human

    @classmethod
    def get_ppi_network(
        cls,
        target_genes: List[str],
        species: Any = 9606,
        required_score: int = 400,
        add_nodes: int = 0,
        timeout: int = 25
    ) -> List[Dict[str, Any]]:
        """
        Query STRING DB for interactions among the provided target genes.

        Args:
            target_genes: List of gene symbols (e.g. ['EGFR', 'AKT1', 'TP53'])
            species: NCBI taxonomy identifier or name
            required_score: Minimum interaction confidence score (150 to 900)
            add_nodes: Additional interactors to add (0 for closed network)
            timeout: HTTP request timeout in seconds

        Returns:
            List of interaction dictionaries with evidence channels and combined score.
        """
        if not target_genes:
            return []

        # Remove empty or duplicate gene symbols
        clean_genes = sorted(list(set(str(g).strip().upper() for g in target_genes if g and str(g).strip())))
        if not clean_genes:
            return []

        taxid = cls.resolve_taxid(species)
        cache_key = (tuple(clean_genes), taxid, required_score, add_nodes)
        with cls._cache_lock:
            if cache_key in cls._cache:
                return list(cls._cache[cache_key])

        try:
            identifiers = "%0d".join(clean_genes)
            payload = {
                "identifiers": identifiers,
                "species": taxid,
                "required_score": required_score,
                "add_nodes": add_nodes,
                "caller_identity": "NetworkPharmacologyPlatform_AI"
            }

            response = requests.post(cls.BASE_URL, data=payload, timeout=min(timeout, 10))

            if response.status_code == 200:
                data = response.json()
                interactions = []
                seen_pairs = set()

                for edge in data:
                    src = edge.get("preferredName_A")
                    tgt = edge.get("preferredName_B")
                    if not src or not tgt or src == tgt:
                        continue

                    pair = tuple(sorted([src, tgt]))
                    if pair in seen_pairs:
                        continue
                    seen_pairs.add(pair)

                    score = float(edge.get("score", 0.0))
                    # Extract evidence subscores (0.0 - 1.0)
                    escore = float(edge.get("escore", 0.0)) # Experimental
                    dscore = float(edge.get("dscore", 0.0)) # Curated Databases
                    tscore = float(edge.get("tscore", 0.0)) # Textmining
                    ascore = float(edge.get("ascore", 0.0)) # Coexpression

                    interactions.append({
                        "Source": src,
                        "Target": tgt,
                        "Score": score,
                        "Combined_Score": round(score, 3),
                        "Experimental_Score": round(escore, 3),
                        "Database_Score": round(dscore, 3),
                        "Textmining_Score": round(tscore, 3),
                        "Coexpression_Score": round(ascore, 3),
                        "Type": "PPI",
                        "Species_TaxID": taxid
                    })
                with cls._cache_lock:
                    cls._cache[cache_key] = interactions
                return interactions
            else:
                return []

        except Exception:
            return []

    @classmethod
    def get_interaction_partners(
        cls,
        target_genes: List[str],
        species: Any = 9606,
        required_score: int = 700,
        limit_per_target: int = 5,
        timeout: int = 25
    ) -> List[Dict[str, Any]]:
        """
        Fetches secondary interacting protein partners from STRING DB
        to expand the core target interactome.
        """
        clean_genes = sorted(list(set(str(g).strip().upper() for g in target_genes if g and str(g).strip())))
        if not clean_genes:
            return []

        taxid = cls.resolve_taxid(species)
        try:
            identifiers = "%0d".join(clean_genes)
            payload = {
                "identifiers": identifiers,
                "species": taxid,
                "required_score": required_score,
                "limit": limit_per_target,
                "caller_identity": "NetworkPharmacologyPlatform_AI"
            }

            response = requests.post(cls.INTERACTION_PARTNERS_URL, data=payload, timeout=timeout)
            if response.status_code == 200:
                data = response.json()
                partners = []
                for edge in data:
                    partners.append({
                        "Source": edge.get("preferredName_A"),
                        "Target": edge.get("preferredName_B"),
                        "Score": float(edge.get("score", 0.0)),
                        "Type": "PPI_Expanded",
                        "Species_TaxID": taxid
                    })
                return partners
            return []
        except Exception:
            return []

    @classmethod
    def integrate_ppi_into_graph(
        cls,
        G: nx.Graph,
        target_genes: List[str],
        species: Any = 9606,
        required_score: int = 400,
        expand_interactors: int = 0
    ) -> Tuple[nx.Graph, List[Dict[str, Any]]]:
        """
        Directly imports STRING DB PPIs into graph G.
        Nodes and edges are automatically created and annotated with STRING metrics.
        Returns the updated graph and the list of imported interactions.
        """
        interactions = cls.get_ppi_network(
            target_genes=target_genes,
            species=species,
            required_score=required_score,
            add_nodes=expand_interactors
        )

        for ppi in interactions:
            s = ppi["Source"]
            t = ppi["Target"]
            sc = ppi["Score"]

            if not G.has_node(s):
                G.add_node(s, type="Target", Target_Class="STRING Interactor", Protein_Name=f"{s} Protein")
            if not G.has_node(t):
                G.add_node(t, type="Target", Target_Class="STRING Interactor", Protein_Name=f"{t} Protein")

            G.add_edge(
                s, t,
                type="PPI",
                weight=sc,
                string_score=sc,
                directionality="neutral",
                interaction="Protein-Protein Interaction",
                color="#95a5a6",
                experimental_score=ppi.get("Experimental_Score", 0.0),
                database_score=ppi.get("Database_Score", 0.0)
            )

        return G, interactions
