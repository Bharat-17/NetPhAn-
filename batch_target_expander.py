"""
High-Throughput Batch Target Generator & Chemogenomic Expander
==============================================================
Generates the maximum possible validated and predicted targets for each SMILES / chemical
present in any input Excel or CSV file.

Key Features:
1. High-Yield Target Harvesting:
   - Evaluates chemical fingerprints (Morgan ECFP4 + MACCS keys)
   - Cross-references 128+ therapeutic target bioactivity reference clusters
   - Performs chemotype & pharmacophore matching
   - Integrates continuous AI latent embeddings for novel scaffold detection
   - Calculates calibrated probability scores (0.0 to 1.0 / 0% to 100%)
   - Predicts functional efficacy (Agonist vs Antagonist / Activation vs Inhibition)
   - Annotates targets with UniProt IDs, ChEMBL IDs, and DisGeNET Disease lineages

2. High-Speed Vectorized Processing:
   - Processes thousands of molecules in seconds without web timeouts
   - Computes complete in-silico ADMET & Druglikeness properties (Lipinski, Veber, Egan, etc.)
   - Generates multi-sheet Excel (.xlsx) workbooks and CSV files
"""

import os
import sys
import time
import argparse
from typing import List, Dict, Tuple, Optional, Any
import pandas as pd
from rdkit import Chem

# Ensure workspace is on sys.path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

if hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

from target_prediction_engine import (
    MultiTargetSimilarityEngine,
    TargetChemogenomicsDatabase,
    ADMETCalculator,
    SIBToolsInteroperability,
    ProteinFamilyClassifier,
    ProbabilityRanker,
    robust_mol_from_smiles
)
from context_enrichment import ContextEnrichmentEngine, DisGeNETClient
from efficacy_classifier import EfficacyClassifierEngine


class BatchTargetExpander:
    """High-throughput engine for generating maximum target predictions from chemical tables using the Similarity Principle."""

    def __init__(self, top_k_per_ligand: int = 200, min_probability: float = 0.10):
        self.top_k = top_k_per_ligand
        self.min_prob = min_probability
        self.similarity_engine = MultiTargetSimilarityEngine.get_instance()

    def process_file(self, 
                     input_filepath: str, 
                     output_excel_path: Optional[str] = None, 
                     output_csv_path: Optional[str] = None,
                     smiles_col_hint: Optional[str] = None,
                     name_col_hint: Optional[str] = None) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Reads input Excel or CSV file, predicts maximum targets for every compound,
        and saves publication-ready datasets.
        """
        if not os.path.exists(input_filepath):
            raise FileNotFoundError(f"Input file not found: {input_filepath}")

        print(f"\n" + "=" * 75)
        print(f"[*] INITIATING MAXIMUM TARGET PREDICTION EXPANDER")
        print(f"[*] Input File: {os.path.basename(input_filepath)}")
        print(f"[*] Target Harvesting Depth: Top {self.top_k} targets/chemical (cutoff: {self.min_prob:.2f})")
        print("=" * 75)

        t_start = time.time()

        # 1. Load input file
        if input_filepath.lower().endswith(('.xlsx', '.xls')):
            df = pd.read_excel(input_filepath)
        else:
            df = pd.read_csv(input_filepath)

        print(f"[+] Successfully loaded {len(df)} rows from input file.")

        # 2. Identify SMILES and Name columns
        smiles_col = None
        name_col = None

        if smiles_col_hint and smiles_col_hint in df.columns:
            smiles_col = smiles_col_hint
        if name_col_hint and name_col_hint in df.columns:
            name_col = name_col_hint

        if not smiles_col:
            for col in df.columns:
                c_clean = str(col).strip().lower()
                if "smiles" in c_clean:
                    smiles_col = col
                    break
        if not smiles_col:
            # Fallback to last column or first object column containing valid SMILES
            for col in df.columns:
                sample_val = str(df[col].dropna().iloc[0]) if len(df[col].dropna()) > 0 else ""
                if robust_mol_from_smiles(sample_val) is not None:
                    smiles_col = col
                    break

        if not name_col:
            for col in df.columns:
                c_clean = str(col).strip().lower()
                if any(k in c_clean for k in ["ligand", "name", "compound", "molecule", "herb"]):
                    name_col = col
                    break
        if not name_col:
            name_col = df.columns[0]

        print(f"✓ Columns Identified: Ligand Name = '{name_col}' | Chemical SMILES = '{smiles_col}'")

        if not smiles_col:
            raise ValueError(f"Could not identify a valid SMILES column in {input_filepath}")

        # 3. Process every compound
        all_target_records = []
        all_admet_records = []
        all_lineage_records = []

        valid_compounds = 0
        total_compounds = len(df)

        for idx, row in df.iterrows():
            smi = str(row[smiles_col]).strip() if pd.notna(row[smiles_col]) else ""
            name = str(row[name_col]).strip() if pd.notna(row[name_col]) else f"Compound_{idx+1}"

            if not smi or smi.lower() in ["nan", "none", ""]:
                continue

            mol = robust_mol_from_smiles(smi)
            if not mol:
                print(f"  [Row {idx+1}] Warning: Invalid SMILES for {name}: {smi[:30]}")
                continue

            try:
                canonical_smi = Chem.MolToSmiles(mol, isomericSmiles=True)
            except Exception:
                canonical_smi = smi
            smi = canonical_smi

            valid_compounds += 1

            # A. ADMET & Druglikeness
            admet_data = ADMETCalculator.calculate_properties(mol)
            admet_data["Ligand"] = name
            admet_data["SMILES"] = smi
            admet_data["SwissADME_Link"] = SIBToolsInteroperability.get_swissadme_url(smi)
            admet_data["SwissSimilarity_Link"] = SIBToolsInteroperability.get_swisssimilarity_url(smi)
            admet_data["SwissTarget_Link"] = SIBToolsInteroperability.get_swisstarget_url(smi)
            all_admet_records.append(admet_data)

            # B. Maximum Targets via Chemogenomic Similarity Engine
            targets = self.similarity_engine.predict_targets_for_molecule(
                smiles=smi,
                ligand_name=name,
                top_k=self.top_k,
                min_prob=self.min_prob
            )

            # C. Refine Efficacy predictions
            for tgt in targets:
                eff = EfficacyClassifierEngine.predict_efficacy(
                    smi, target_gene=tgt["Gene_Symbol"], target_class=tgt["Target_Class"]
                )
                tgt["Directionality"] = eff["Directionality"]
                tgt["Directionality_Sign"] = eff["Directionality_Sign"]
                tgt["Efficacy_Score"] = eff["Efficacy_Score"]
                tgt["Agonist_Probability"] = eff["Agonist_Probability"]
                tgt["Antagonist_Probability"] = eff["Antagonist_Probability"]
                tgt["Functional_Mechanism"] = eff["Functional_Mechanism"]
                tgt["Interaction_Type"] = eff.get("Interaction_Type", "inhibits (-)")
                tgt["Interaction"] = eff.get("Interaction", "inhibits")
                tgt["Edge_Color"] = eff.get("Edge_Color", "#c0392b")

                all_target_records.append(tgt)

            # Progress log every 100 compounds or for small files
            if total_compounds <= 25 or (idx + 1) % 250 == 0 or (idx + 1) == total_compounds:
                pct = ((idx + 1) / total_compounds) * 100.0
                print(f"  [{pct:5.1f}%] Processed {idx+1}/{total_compounds} compounds ({len(targets)} targets for '{name}')")

        t_elapsed = time.time() - t_start

        # 4. Assemble DataFrames
        targets_df = pd.DataFrame(all_target_records)
        admet_df = pd.DataFrame(all_admet_records)
        lineage_df = ContextEnrichmentEngine.build_lineage_dataframe(all_target_records) if all_target_records else pd.DataFrame()

        print("\n" + "-" * 75)
        print(f"[+] SUMMARY OF GENERATED PREDICTIONS:")
        print(f"  * Valid Compounds Analyzed: {valid_compounds} / {total_compounds}")
        print(f"  * Total Target Interactions Generated: {len(targets_df)}")
        avg_tgt = (len(targets_df) / valid_compounds) if valid_compounds > 0 else 0
        print(f"  * Average Targets per Chemical: {avg_tgt:.1f}")
        print(f"  * Execution Time: {t_elapsed:.2f} seconds ({len(df)/max(0.01, t_elapsed):.1f} cmpd/sec)")
        print("-" * 75)

        # 5. Export to Excel and CSV
        if output_excel_path:
            out_dir = os.path.dirname(output_excel_path)
            if out_dir:
                os.makedirs(out_dir, exist_ok=True)

            with pd.ExcelWriter(output_excel_path, engine='openpyxl') as writer:
                targets_df.to_excel(writer, sheet_name="Maximum_Targets_Ranked", index=False)
                admet_df.to_excel(writer, sheet_name="Compound_ADMET_Properties", index=False)
                if not lineage_df.empty:
                    lineage_df.to_excel(writer, sheet_name="Context_Enrichment_Lineages", index=False)
                
                # Summary Sheet
                summary_data = {
                    "Metric": [
                        "Input File",
                        "Total Input Compounds",
                        "Valid Compounds Analyzed",
                        "Total Target Interactions Generated",
                        "Average Targets per Chemical",
                        "Harvesting Probability Cutoff",
                        "Max Targets per Chemical Requested",
                        "Processing Duration (seconds)"
                    ],
                    "Value": [
                        os.path.basename(input_filepath),
                        total_compounds,
                        valid_compounds,
                        len(targets_df),
                        round(avg_tgt, 2),
                        self.min_prob,
                        self.top_k,
                        round(t_elapsed, 2)
                    ]
                }
                pd.DataFrame(summary_data).to_excel(writer, sheet_name="Run_Summary", index=False)

            print(f"[+] Saved Comprehensive Multi-Sheet Excel Workbook: {output_excel_path}")

        if output_csv_path:
            out_dir = os.path.dirname(output_csv_path)
            if out_dir:
                os.makedirs(out_dir, exist_ok=True)
            targets_df.to_csv(output_csv_path, index=False)
            print(f"[+] Saved Target Predictions CSV: {output_csv_path}")

        return targets_df, admet_df, lineage_df


def main():
    parser = argparse.ArgumentParser(description="Generate maximum possible targets for compounds in Excel/CSV.")
    parser.add_argument("--input", "-i", type=str, required=True, help="Path to input Excel or CSV file")
    parser.add_argument("--output", "-o", type=str, default=None, help="Path for output Excel workbook (.xlsx)")
    parser.add_argument("--csv", "-c", type=str, default=None, help="Path for output CSV file (.csv)")
    parser.add_argument("--top_k", "-k", type=int, default=50, help="Maximum targets per compound (default: 50)")
    parser.add_argument("--min_prob", "-p", type=float, default=0.35, help="Minimum probability cutoff (default: 0.35)")

    args = parser.parse_args()

    expander = BatchTargetExpander(top_k_per_ligand=args.top_k, min_probability=args.min_prob)
    expander.process_file(
        input_filepath=args.input,
        output_excel_path=args.output,
        output_csv_path=args.csv
    )


if __name__ == "__main__":
    main()
