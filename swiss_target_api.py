import requests
import urllib.parse
from bs4 import BeautifulSoup
import time
from typing import List, Dict, Optional
import threading

class SwissTargetPredictor:
    """
    Integration module for SwissTargetPrediction and SIB Companion Tools.
    Supports multi-species reverse screening:
    - Homo sapiens (Human)
    - Mus musculus (Mouse)
    - Rattus norvegicus (Rat)
    """
    
    BASE_URL = "http://www.swisstargetprediction.ch/"
    SWISSADME_URL = "http://www.swissadme.ch/"
    SWISSSIMILARITY_URL = "http://www.swisssimilarity.ch/"
    
    @staticmethod
    def get_submission_url(smiles: str, species: str = "Homo sapiens") -> str:
        """
        Generates a direct URL that the user can open in their browser to 
        run SwissTargetPrediction for a given SMILES string and target organism.
        """
        encoded_smiles = urllib.parse.quote(smiles)
        encoded_species = urllib.parse.quote(species)
        return f"{SwissTargetPredictor.BASE_URL}predict.php?smiles={encoded_smiles}&organism={encoded_species}"
    
    @staticmethod
    def get_swissadme_url(smiles: str) -> str:
        """Generates direct URL to forward molecule to SwissADME."""
        encoded_smiles = urllib.parse.quote(smiles)
        return f"{SwissTargetPredictor.SWISSADME_URL}index.php?smiles={encoded_smiles}"

    @staticmethod
    def get_swisssimilarity_url(smiles: str) -> str:
        """Generates direct URL to forward molecule to SwissSimilarity."""
        encoded_smiles = urllib.parse.quote(smiles)
        return f"{SwissTargetPredictor.SWISSSIMILARITY_URL}index.php?smiles={encoded_smiles}"

    _cache = {}
    _cache_lock = threading.Lock()

    @classmethod
    def predict_targets_api(cls, smiles: str, species: str = "Homo sapiens", timeout: int = 5) -> list:
        """
        Attempts to scrape SwissTargetPrediction programmatically with species restriction.
        Extracts target names, protein classes, probabilities, and IDs.
        Includes fast caching and bypass for molecules with > 128 heavy atoms or > 300 atoms.
        """
        if not smiles or not isinstance(smiles, str):
            return []

        clean_smiles = smiles.strip()
        cache_key = (clean_smiles, species)
        with cls._cache_lock:
            if cache_key in cls._cache:
                return list(cls._cache[cache_key])

        # SwissTargetPrediction strictly refuses molecules with > 128 heavy atoms.
        # Bypass immediately to prevent 20+ second web timeouts on large SMILES / peptides / polymers (> 300 atoms).
        try:
            from target_prediction_engine import robust_mol_from_smiles
            mol = robust_mol_from_smiles(clean_smiles)
            if mol is not None:
                if mol.GetNumHeavyAtoms() > 128 or mol.GetNumAtoms() > 300:
                    with cls._cache_lock:
                        cls._cache[cache_key] = []
                    return []
        except Exception:
            pass

        results = []
        try:
            session = requests.Session()
            session.headers.update({
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
            })
            payload = {
                'smiles': clean_smiles,
                'species': species,
                'submit': 'Predict targets'
            }
            
            response = session.post(f"{cls.BASE_URL}predict.php", data=payload, allow_redirects=True, timeout=timeout)
            
            if response.status_code == 200:
                soup = BeautifulSoup(response.text, 'html.parser')
                table = soup.find('table', {'id': 'resultTable'})
                if table:
                    rows = table.find('tbody').find_all('tr')
                    for row in rows:
                        cols = row.find_all('td')
                        if len(cols) >= 5:
                            target_name = cols[0].text.strip()
                            common_name = cols[1].text.strip() if len(cols) > 1 else target_name
                            uniprot_id = cols[2].text.strip() if len(cols) > 2 else "N/A"
                            chembl_id = cols[3].text.strip() if len(cols) > 3 else "N/A"
                            target_class = cols[4].text.strip() if len(cols) > 4 else "Unclassified"
                            probability = cols[5].text.strip() if len(cols) > 5 else "0.0"
                            
                            try:
                                prob_val = float(probability)
                            except ValueError:
                                prob_val = 0.5
                                
                            results.append({
                                "Target": target_name,
                                "Gene_Symbol": common_name,
                                "UniProt_ID": uniprot_id,
                                "Target_ChEMBL_ID": chembl_id,
                                "Target_Class": target_class,
                                "Probability": prob_val,
                                "Probability_Pct": int(round(prob_val * 100)),
                                "Species": species,
                                "Source": "SwissTargetPrediction"
                            })
        except Exception:
            # Non-blocking graceful fallback
            pass

        with cls._cache_lock:
            cls._cache[cache_key] = results
            
        return results
