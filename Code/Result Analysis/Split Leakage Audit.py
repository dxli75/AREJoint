from pathlib import Path as _PackagePath
_PACKAGE_ROOT = _PackagePath('D:\\AREJointPrediction project')

from pathlib import Path
import json
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit import RDLogger
from rdkit.Chem import AllChem, DataStructs

ROOT = _PACKAGE_ROOT / 'output_result'
CONTROL_RUN = _PACKAGE_ROOT / 'output_result/Primary Training Model/RUN_Primary Training Model'
DATA_FILE = _PackagePath('D:\\AREJointPrediction project\\data\\ARE_curated_data.csv')
SAVE_DIR = _PackagePath('D:\\AREJointPrediction project\\output_result\\Result Analysis\\RUN_Split Leakage Audit')

RDLogger.DisableLog("rdApp.warning")
RDLogger.DisableLog("rdApp.info")

def canonicalize(smiles):
    mol = Chem.MolFromSmiles(str(smiles))
    return Chem.MolToSmiles(mol, canonical=True) if mol is not None else None

def fp_from_smiles(smiles):
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return None
    return AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)

def main():
    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    split_path = CONTROL_RUN / "split_assignment_common.csv"
    norm_path = CONTROL_RUN / "normalization_params.json"
    if not split_path.exists():
        raise FileNotFoundError(f"Missing split assignment: {split_path}")
    split = pd.read_csv(split_path)
    data = pd.read_csv(DATA_FILE, low_memory=False)
    split["canonical_smiles_audit"] = split["SMILES"].map(canonicalize)

    duplicate_rows = []
    for key in ["canonical_smiles_audit", "Compound_ID"]:
        if key not in split.columns:
            continue
        for value, group in split.dropna(subset=[key]).groupby(key):
            splits = sorted(group["split"].astype(str).unique())
            if len(splits) > 1:
                duplicate_rows.append({
                    "key_type": key,
                    "key": value,
                    "splits": ";".join(splits),
                    "n_rows": int(len(group)),
                    "smiles_examples": ";".join(group["SMILES"].astype(str).head(5)),
                })
    pd.DataFrame(duplicate_rows).to_csv(SAVE_DIR / "split_duplicate_check.csv", index=False, encoding="utf-8-sig")

    norm_summary = {
        "normalization_params_exists": norm_path.exists(),
        "n_split_rows": int(len(split)),
        "n_data_rows": int(len(data)),
        "n_cross_split_duplicate_keys": int(len(duplicate_rows)),
    }
    if norm_path.exists():
        norm = json.loads(norm_path.read_text(encoding="utf-8"))
        for key in ["descriptor_selection_fitted_on", "efficacy_normalization", "assay_family_used_as_model_input"]:
            norm_summary[key] = norm.get(key)
        norm_summary["descriptor_filter_rules"] = json.dumps(norm.get("descriptor_filter_rules"), ensure_ascii=False)
        norm_summary["has_global_mean"] = "global_mean" in norm
        norm_summary["has_global_std"] = "global_std" in norm
        norm_summary["has_selected_global_feature_indices"] = "selected_global_feature_indices" in norm
    pd.DataFrame([norm_summary]).to_csv(SAVE_DIR / "split_leakage_audit_summary.csv", index=False, encoding="utf-8-sig")

    train = split[split["split"].astype(str).eq("train")].copy()
    train_fps = [(row.SMILES, fp_from_smiles(row.SMILES)) for row in train.itertuples()]
    train_fps = [(s, fp) for s, fp in train_fps if fp is not None]
    nn_rows = []
    for row in split.itertuples():
        fp = fp_from_smiles(row.SMILES)
        if fp is None or not train_fps:
            sim = np.nan
            nn = None
        elif row.split == "train":
            sim = 1.0
            nn = row.SMILES
        else:
            sims = [DataStructs.TanimotoSimilarity(fp, tfp) for _, tfp in train_fps]
            idx = int(np.argmax(sims))
            sim = float(sims[idx])
            nn = train_fps[idx][0]
        nn_rows.append({
            "Compound_ID": getattr(row, "Compound_ID", None),
            "SMILES": row.SMILES,
            "split": row.split,
            "nearest_train_smiles": nn,
            "nearest_train_tanimoto": sim,
        })
    nn_df = pd.DataFrame(nn_rows)
    nn_df.to_csv(SAVE_DIR / "nearest_train_similarity_by_split.csv", index=False, encoding="utf-8-sig")
    nn_df.groupby("split")["nearest_train_tanimoto"].agg(["count", "mean", "median", "min", "max"]).reset_index().to_csv(
        SAVE_DIR / "nearest_train_similarity_summary.csv", index=False, encoding="utf-8-sig"
    )
    print(f"Saved leakage audit to {SAVE_DIR}")
    print(f"Cross-split duplicate keys: {len(duplicate_rows)}")

if __name__ == "__main__":
    main()
