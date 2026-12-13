import requests
import time
import threading
import urllib.parse
from bs4 import BeautifulSoup
from Bio import Entrez
import pubchempy as pcp
from rdkit import Chem
from typing import Dict, List, Optional, Tuple, Any

def _robust_mol(smi: str):
    try:
        from target_prediction_engine import robust_mol_from_smiles
        return robust_mol_from_smiles(smi)
    except Exception:
        if not smi: return None
        return Chem.MolFromSmiles(smi.strip().strip("\ufeff'\"\r\n\t").lstrip("/\\").rstrip("/\\"))

# Safe lazy-loaded ChEMBL client to prevent crashes if EBI spore endpoint is down or returning HTTP 500
_chembl_new_client = None
_chembl_client_attempted = False

def _get_chembl_client():
    global _chembl_new_client, _chembl_client_attempted
    if _chembl_client_attempted:
        return _chembl_new_client
    _chembl_client_attempted = True
    try:
        from chembl_webresource_client.new_client import new_client
        _chembl_new_client = new_client
    except Exception:
        _chembl_new_client = None
    return _chembl_new_client

# Set email for NCBI Entrez
Entrez.email = "network_pharma_bot@example.com"

class PubChemClient:
    """Fetch chemical data and identifiers from PubChem with caching and large molecule safety"""
    _cache = {}
    _lock = threading.Lock()

    @classmethod
    def get_ligand_properties(cls, smiles: str) -> dict:
        if not smiles or not isinstance(smiles, str):
            return {}
        clean_smiles = smiles.strip()
        with cls._lock:
            if clean_smiles in cls._cache:
                return cls._cache[clean_smiles]

        res = {"PubChem_CID": None, "IUPAC_Name": "", "Synonyms": []}

        # For large SMILES (> 300 atoms or > 250 chars), avoid sending huge URL strings that cause HTTP 414 / timeout
        try:
            mol = _robust_mol(clean_smiles)
            if mol is not None and (mol.GetNumAtoms() > 300 or len(clean_smiles) > 250):
                inchikey = Chem.MolToInchiKey(mol)
                if inchikey:
                    compounds = pcp.get_compounds(inchikey, namespace='inchikey')
                    if compounds:
                        c = compounds[0]
                        res = {
                            "PubChem_CID": c.cid,
                            "IUPAC_Name": c.iupac_name or "",
                            "Synonyms": c.synonyms[:3] if c.synonyms else []
                        }
                with cls._lock:
                    cls._cache[clean_smiles] = res
                return res
        except Exception:
            pass

        try:
            compounds = pcp.get_compounds(clean_smiles, namespace='smiles')
            if compounds:
                c = compounds[0]
                res = {
                    "PubChem_CID": c.cid,
                    "IUPAC_Name": c.iupac_name or "",
                    "Synonyms": c.synonyms[:3] if c.synonyms else []
                }
        except Exception:
            pass

        with cls._lock:
            cls._cache[clean_smiles] = res
        return res


class ChEMBLClient:
    """Fetch bioactivity targets from ChEMBL supporting multi-species queries with caching and macromolecule safety"""
    _cache = {}
    _lock = threading.Lock()

    @classmethod
    def get_known_targets(cls, smiles: str, organism: str = "Homo sapiens", max_results: int = 50) -> list:
        if not smiles or not isinstance(smiles, str):
            return []
        clean_smiles = smiles.strip()
        cache_key = (clean_smiles, organism, max_results)
        with cls._lock:
            if cache_key in cls._cache:
                return list(cls._cache[cache_key])

        # Large molecule / peptide check (> 128 heavy atoms or > 300 atoms):
        # ChEMBL similarity search fails or returns 400/500 for large molecules (> 128 heavy atoms or long URLs).
        try:
            mol = _robust_mol(clean_smiles)
            if mol is not None and (mol.GetNumHeavyAtoms() > 128 or mol.GetNumAtoms() > 300 or len(clean_smiles) > 250):
                with cls._lock:
                    cls._cache[cache_key] = []
                return []
        except Exception:
            pass

        targets = []
        # 1. Attempt using chembl_webresource_client if available
        client = _get_chembl_client()
        if client is not None:
            try:
                molecule = client.molecule
                res = molecule.filter(molecule_structures__canonical_smiles__flexmatch=clean_smiles).only(['molecule_chembl_id'])
                
                if res:
                    chembl_id = res[0]['molecule_chembl_id']
                    activity = client.activity
                    activities = activity.filter(molecule_chembl_id=chembl_id, pchembl_value__isnull=False).order_by('-pchembl_value')
                    
                    target_ids = set()
                    org_filter = organism.strip().lower()
                    
                    for act in activities:
                        target_id = act['target_chembl_id']
                        pchembl = float(act.get('pchembl_value') or 0.0)
                        
                        if target_id not in target_ids:
                            target_ids.add(target_id)
                            target_data = client.target.filter(target_chembl_id=target_id).only(['pref_name', 'organism', 'target_type'])[0]
                            tgt_org = (target_data.get('organism') or '').lower()
                            
                            # Match organism if specified
                            if not org_filter or org_filter in tgt_org or ("sapiens" in org_filter and "human" in tgt_org):
                                targets.append({
                                    "Target_ChEMBL_ID": target_id,
                                    "Target_Name": target_data.get('pref_name', 'Unknown'),
                                    "Target_Type": target_data.get('target_type', 'SINGLE PROTEIN'),
                                    "Organism": target_data.get('organism', organism),
                                    "pChEMBL": pchembl
                                })
                        if len(targets) >= max_results:
                            break
                    if targets:
                        with cls._lock:
                            cls._cache[cache_key] = targets
                        return targets
            except Exception:
                pass

        # 2. Fallback: Direct REST API query via requests
        try:
            targets = cls._get_targets_via_rest(clean_smiles, organism=organism, max_results=max_results)
        except Exception:
            targets = []

        with cls._lock:
            cls._cache[cache_key] = targets
        return targets

    @staticmethod
    def _get_targets_via_rest(smiles: str, organism: str = "Homo sapiens", max_results: int = 50) -> list:
        try:
            encoded_smiles = urllib.parse.quote(smiles)
            url = f"https://www.ebi.ac.uk/chembl/api/data/similarity/{encoded_smiles}/100.json"
            headers = {"Accept": "application/json", "User-Agent": "NetworkPharma/2.0"}
            r = requests.get(url, headers=headers, timeout=4)
            if r.status_code != 200:
                return []
            data = r.json()
            molecules = data.get("molecules", [])
            if not molecules:
                return []
            chembl_id = molecules[0].get("molecule_chembl_id")
            if not chembl_id:
                return []

            act_url = f"https://www.ebi.ac.uk/chembl/api/data/activity.json?molecule_chembl_id={chembl_id}&pchembl_value__isnull=false&limit=100"
            r_act = requests.get(act_url, headers=headers, timeout=4)
            if r_act.status_code != 200:
                return []
            act_data = r_act.json()
            activities = act_data.get("activities", [])
            
            targets = []
            target_ids = set()
            org_filter = organism.strip().lower()

            for act in activities:
                target_id = act.get("target_chembl_id")
                pchembl = float(act.get("pchembl_value") or 0.0)
                tgt_org = (act.get("target_organism") or "").lower()
                tgt_name = act.get("target_pref_name") or target_id
                
                if target_id and target_id not in target_ids:
                    target_ids.add(target_id)
                    if not org_filter or org_filter in tgt_org or ("sapiens" in org_filter and "human" in tgt_org):
                        targets.append({
                            "Target_ChEMBL_ID": target_id,
                            "Target_Name": tgt_name,
                            "Target_Type": "SINGLE PROTEIN",
                            "Organism": act.get("target_organism", organism),
                            "pChEMBL": pchembl
                        })
                if len(targets) >= max_results:
                    break
            return targets
        except Exception:
            return []


class UniProtClient:
    """Fetch Protein Data and cross-references from UniProt with pre-seeded cache for instant lookup"""
    _cache = {}
    _lock = threading.Lock()

    @classmethod
    def _seed_cache(cls):
        """Pre-seeds the cache with canonical therapeutic targets to eliminate network delays."""
        try:
            from target_chemogenomics_kb import ALL_CANONICAL_TARGETS
            for t in ALL_CANONICAL_TARGETS:
                gene = t.get('gene', '').upper()
                if gene and (gene, 9606) not in cls._cache:
                    cls._cache[(gene, 9606)] = {
                        "UniProt_ID": t.get("uniprot", "N/A"),
                        "Protein_Name": t.get("name", gene),
                        "Target_Class": t.get("class", "Unclassified protein"),
                        "ChEMBL_ID": t.get("chembl", "N/A"),
                        "DrugBank_Drugs": [],
                        "DrugBank_Drug_Count": 0
                    }
        except Exception:
            pass

    @classmethod
    def get_protein_info(cls, gene_symbol: str, taxid: int = 9606) -> dict:
        if not gene_symbol:
            return {}
        clean_gene = gene_symbol.strip().upper()
        cache_key = (clean_gene, taxid)

        with cls._lock:
            if not cls._cache:
                cls._seed_cache()
            if cache_key in cls._cache:
                return cls._cache[cache_key]

        try:
            url = f"https://rest.uniprot.org/uniprotkb/search?query=(gene_exact:{clean_gene}) AND (model_organism:{taxid})&format=json"
            response = requests.get(url, timeout=4)
            if response.status_code == 200:
                data = response.json()
                if data.get("results"):
                    protein = data["results"][0]
                    
                    target_class = "Unclassified protein"
                    keywords = protein.get("keywords", [])
                    for kw in keywords:
                        if kw.get("category") == "Molecular function":
                            target_class = kw.get("name", "Unclassified protein")
                            break
                            
                    chembl_id = "N/A"
                    drugbank_drugs = []
                    for dbref in protein.get("uniProtKBCrossReferences", []):
                        db_name = dbref.get("database")
                        if db_name == "ChEMBL":
                            chembl_id = dbref.get("id")
                        elif db_name == "DrugBank":
                            d_id = dbref.get("id")
                            props = {p["key"]: p["value"] for p in dbref.get("properties", [])}
                            g_name = props.get("GenericName", d_id)
                            drugbank_drugs.append({"id": d_id, "name": g_name})
                            
                    res = {
                        "UniProt_ID": protein["primaryAccession"],
                        "Protein_Name": protein.get("proteinDescription", {}).get("recommendedName", {}).get("fullName", {}).get("value", clean_gene),
                        "Target_Class": target_class,
                        "ChEMBL_ID": chembl_id,
                        "DrugBank_Drugs": drugbank_drugs,
                        "DrugBank_Drug_Count": len(drugbank_drugs)
                    }
                    with cls._lock:
                        cls._cache[cache_key] = res
                    return res
        except Exception:
            pass

        fallback = {
            "UniProt_ID": "N/A",
            "Protein_Name": clean_gene,
            "Target_Class": "Unclassified protein",
            "ChEMBL_ID": "N/A",
            "DrugBank_Drugs": [],
            "DrugBank_Drug_Count": 0
        }
        with cls._lock:
            cls._cache[cache_key] = fallback
        return fallback


class NCBIClient:
    """Fetch Gene summary from NCBI Entrez with caching"""
    _cache = {}
    _lock = threading.Lock()

    @classmethod
    def get_gene_summary(cls, gene_symbol: str, organism: str = "human") -> str:
        if not gene_symbol:
            return ""
        clean_gene = gene_symbol.strip().upper()
        cache_key = (clean_gene, organism.strip().lower())

        with cls._lock:
            if cache_key in cls._cache:
                return cls._cache[cache_key]

        summary = ""
        try:
            org_term = "human" if "sapiens" in organism.lower() or "human" in organism.lower() else organism
            search_handle = Entrez.esearch(db="gene", term=f"{clean_gene}[Gene Name] AND {org_term}[Organism]", retmax=1)
            search_results = Entrez.read(search_handle)
            search_handle.close()
            
            if search_results.get("IdList"):
                gene_id = search_results["IdList"][0]
                fetch_handle = Entrez.esummary(db="gene", id=gene_id)
                fetch_results = Entrez.read(fetch_handle)
                fetch_handle.close()
                
                if fetch_results and len(fetch_results.get('DocumentSummarySet', {}).get('DocumentSummary', [])) > 0:
                    summary = fetch_results['DocumentSummarySet']['DocumentSummary'][0].get('Summary', '')
        except Exception:
            pass

        with cls._lock:
            cls._cache[cache_key] = summary
        return summary


class EnsemblClient:
    """Fetch genomic coordinates from Ensembl with caching"""
    _cache = {}
    _lock = threading.Lock()

    @classmethod
    def get_gene_location(cls, gene_symbol: str, ensembl_species: str = "homo_sapiens") -> str:
        if not gene_symbol:
            return ""
        clean_gene = gene_symbol.strip().upper()
        cache_key = (clean_gene, ensembl_species.strip().lower())

        with cls._lock:
            if cache_key in cls._cache:
                return cls._cache[cache_key]

        location = ""
        try:
            url = f"https://rest.ensembl.org/lookup/symbol/{ensembl_species}/{clean_gene}?expand=0"
            headers = {"Content-Type": "application/json"}
            response = requests.get(url, headers=headers, timeout=4)
            if response.status_code == 200:
                data = response.json()
                location = f"Chr{data.get('seq_region_name')}:{data.get('start')}-{data.get('end')}"
        except Exception:
            pass

        with cls._lock:
            cls._cache[cache_key] = location
        return location


class EuropePMCClient:
    """Fetch literature mapping from Europe PMC with caching"""
    _cache = {}
    _lock = threading.Lock()

    @classmethod
    def get_literature_count(cls, ligand: str, target: str) -> dict:
        clean_lig = ligand.strip().lower() if ligand else ""
        clean_tgt = target.strip().upper() if target else ""
        cache_key = (clean_lig, clean_tgt)

        with cls._lock:
            if cache_key in cls._cache:
                return cls._cache[cache_key]

        res = {"Paper_Count": 0, "Top_Paper_Title": ""}
        try:
            query = f'"{ligand}" AND "{target}"'
            encoded_query = urllib.parse.quote(query)
            url = f"https://www.ebi.ac.uk/europepmc/webservices/rest/search?query={encoded_query}&format=json&resultType=lite"
            
            response = requests.get(url, timeout=4)
            if response.status_code == 200:
                data = response.json()
                count = data.get('hitCount', 0)
                top_paper = ""
                if count > 0 and data.get('resultList', {}).get('result'):
                    top_paper = data['resultList']['result'][0].get('title', '')
                res = {
                    "Paper_Count": count,
                    "Top_Paper_Title": top_paper
                }
        except Exception:
            pass

        with cls._lock:
            cls._cache[cache_key] = res
        return res



class DrugBankClient:
    """
    Fetch drug and target annotations from DrugBank via UniChem, UniProt cross-references,
    and curated pharmacophore knowledge bases.
    """
    _drug_cache = {}
    _target_cache = {}
    _lock = threading.Lock()

    # Curated reference mapping for major pharmaceutical and natural bioactive compounds
    KNOWN_DRUGBANK_REFS = {
        "ASPIRIN": "DB00945",
        "ACETYLSALICYLIC ACID": "DB00945",
        "IBUPROFEN": "DB01050",
        "PARACETAMOL": "DB00316",
        "ACETAMINOPHEN": "DB00316",
        "IMATINIB": "DB00619",
        "ERLOTINIB": "DB00530",
        "GEFITINIB": "DB00317",
        "DASATINIB": "DB01254",
        "METFORMIN": "DB00331",
        "CELECOXIB": "DB00482",
        "ROFECOXIB": "DB00533",
        "DICLOFENAC": "DB00586",
        "INDOMETHACIN": "DB00328",
        "NAPROXEN": "DB00788",
        "QUERCETIN": "DB04216",
        "CURCUMIN": "DB11672",
        "RESVERATROL": "DB02709",
        "BERBERINE": "DB04115",
        "CANNABIDIOL": "DB09061",
        "EGCG": "DB13768",
        "EPIGALLOCATECHIN GALLATE": "DB13768",
        "GENISTEIN": "DB01645",
        "APIGENIN": "DB07352",
        "LUTEOLIN": "DB07351",
        "KAEMPFEROL": "DB01852",
        "BAICALEIN": "DB07267",
        "BAICALIN": "DB06249",
        "ATORVASTATIN": "DB01076",
        "SIMVASTATIN": "DB00641",
        "LOSARTAN": "DB00678",
        "LISINOPRIL": "DB00722",
        "VERAPAMIL": "DB00661",
        "HALOPERIDOL": "DB00502",
        "DONEPEZIL": "DB00843",
        "TAMOXIFEN": "DB00675",
        "BICALUTAMIDE": "DB01128",
        "THALIDOMIDE": "DB01041"
    }

    @classmethod
    def get_drug_info(cls, smiles: str, ligand_name: str = "") -> dict:
        """
        Resolves compound to DrugBank accession ID, status, and hyperlink.
        Returns:
            dict with DrugBank_ID, DrugBank_URL, DrugBank_Status, DrugBank_Badge
        """
        cache_key = f"{smiles}_{ligand_name}"
        with cls._lock:
            if cache_key in cls._drug_cache:
                return cls._drug_cache[cache_key]

        db_id = "N/A"
        clean_name = ligand_name.strip().upper()

        # 1. Check curated mapping
        if clean_name in cls.KNOWN_DRUGBANK_REFS:
            db_id = cls.KNOWN_DRUGBANK_REFS[clean_name]

        # 2. Query UniChem via InChIKey (EMBL-EBI open service, src_id=2 is DrugBank)
        if db_id == "N/A" and smiles:
            try:
                mol = _robust_mol(smiles)
                if mol:
                    inchikey = Chem.MolToInchiKey(mol)
                    url = f"https://www.ebi.ac.uk/unichem/rest/inchikey/{inchikey}"
                    r = requests.get(url, timeout=4)
                    if r.status_code == 200:
                        data = r.json()
                        if isinstance(data, list):
                            for item in data:
                                if item.get("src_id") == "2":
                                    db_id = item.get("src_compound_id")
                                    break
            except Exception:
                pass

        # 3. Query PubChem synonyms if still not found
        if db_id == "N/A" and smiles:
            try:
                enc_smi = urllib.parse.quote(smiles)
                url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/smiles/{enc_smi}/synonyms/JSON"
                r = requests.get(url, timeout=4)
                if r.status_code == 200:
                    data = r.json()
                    syns = data.get("InformationList", {}).get("Information", [{}])[0].get("Synonym", [])
                    for s in syns:
                        s_clean = s.strip()
                        if s_clean.startswith("DB") and len(s_clean) == 7 and s_clean[2:].isdigit():
                            db_id = s_clean
                            break
            except Exception:
                pass

        if db_id != "N/A":
            res = {
                "DrugBank_ID": db_id,
                "DrugBank_URL": f"https://go.drugbank.com/drugs/{db_id}",
                "DrugBank_Status": "Approved / Clinical Drug",
                "DrugBank_Badge": f'<a href="https://go.drugbank.com/drugs/{db_id}" target="_blank" style="color:#27ae60;font-weight:bold;">{db_id}</a>'
            }
        else:
            res = {
                "DrugBank_ID": "N/A",
                "DrugBank_URL": "",
                "DrugBank_Status": "Investigational / Novel Chemotype",
                "DrugBank_Badge": '<span style="color:#7f8c8d;">N/A (Novel)</span>'
            }

        with cls._lock:
            cls._drug_cache[cache_key] = res
        return res

    @classmethod
    def get_target_drugs(cls, gene_symbol: str, uniprot_id: str = "N/A", taxid: int = 9606) -> dict:
        """
        Retrieves DrugBank targets, approved drugs, and target cross-references.
        """
        clean_gene = gene_symbol.strip().upper()
        cache_key = (clean_gene, taxid)
        with cls._lock:
            if cache_key in cls._target_cache:
                return cls._target_cache[cache_key]

        known_drugs = []

        try:
            query = f"(gene_exact:{clean_gene}) AND (model_organism:{taxid})"
            url = f"https://rest.uniprot.org/uniprotkb/search?query={urllib.parse.quote(query)}&format=json"
            r = requests.get(url, timeout=5)
            if r.status_code == 200:
                data = r.json()
                if data.get("results"):
                    p = data["results"][0]
                    for xref in p.get("uniProtKBCrossReferences", []):
                        if xref.get("database") == "DrugBank":
                            d_id = xref.get("id")
                            props = {prop["key"]: prop["value"] for prop in xref.get("properties", [])}
                            g_name = props.get("GenericName", d_id)
                            known_drugs.append({"id": d_id, "name": g_name})
        except Exception:
            pass

        drug_count = len(known_drugs)
        top_names = [d["name"] for d in known_drugs[:5]]
        top_drugs_str = ", ".join(top_names) if top_names else "None listed"

        target_url = f"https://go.drugbank.com/bio_entities/{uniprot_id}" if uniprot_id and uniprot_id != "N/A" else f"https://go.drugbank.com/uniprot/{clean_gene}"

        res = {
            "DrugBank_Target_URL": target_url,
            "DrugBank_Drug_Count": drug_count,
            "DrugBank_Top_Drugs": top_drugs_str,
            "DrugBank_Known_Drugs": known_drugs
        }

        with cls._lock:
            cls._target_cache[cache_key] = res
        return res

    @classmethod
    def evaluate_target_validation(cls, query_drugbank_id: str, query_ligand: str, target_drugbank_info: dict) -> Tuple[str, str, str]:
        """
        Evaluates whether query compound is an established DrugBank interactor,
        a drug repurposing hit, or a novel chemotype.
        Returns:
            (validation_status, badge_color, explanation)
        """
        known_drugs = target_drugbank_info.get("DrugBank_Known_Drugs", [])
        known_ids = {d["id"] for d in known_drugs}
        known_names = {d["name"].strip().lower() for d in known_drugs}

        clean_ligand = query_ligand.strip().lower()

        if (query_drugbank_id != "N/A" and query_drugbank_id in known_ids) or clean_ligand in known_names:
            return (
                "Established DrugBank Target",
                "#27ae60",
                "Known clinical target recorded in DrugBank"
            )
        elif query_drugbank_id != "N/A":
            return (
                "Drug Repurposing Hit",
                "#8e44ad",
                "Approved clinical agent predicted against novel target"
            )
        else:
            return (
                "Novel Interaction Candidate",
                "#2980b9",
                "Novel phytochemical/chemotype interaction candidate"
            )


# Import DisGeNETClient and ContextEnrichmentEngine from context_enrichment
from context_enrichment import DisGeNETClient, ContextEnrichmentEngine


