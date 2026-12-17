from pathlib import Path as _PackagePath
_PACKAGE_ROOT = _PackagePath('D:\\AREJointPrediction project')

import argparse
import json
import math
import os
import random
import time
from collections import defaultdict

import joblib
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, DataStructs, Descriptors
from scipy.stats import spearmanr
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error

# ===============================================================
TRAIN_SEEDS = [42, 98, 236, 1196, 3407]

DATA_FILE = 'D:\\AREJointPrediction project\\data\\ARE_curated_data.csv'
REFERENCE_SPLIT_FILE = 'D:\\AREJointPrediction project\\data\\fixed_split.csv'
SAVE_DIR_ROOT = 'D:\\AREJointPrediction project\\output_result\\Traditional Baselines'
RUN_NAME = "RUN_Tabular and Fingerprint Baseline Training"

PEC50_COL = "pEC50_median"
EFFICACY_LOG_COL = "Efficacy_log_median"
POTENCY_COL = "Potency_uM_median"
EFFICACY_COL = "Efficacy_median"
SAMPLE_WEIGHT_COL = "sample_weight"

DESCRIPTOR_VARIANCE_EPS = 1e-8
DESCRIPTOR_CORR_THRESHOLD = 0.95
MORGAN_RADIUS = 2
MORGAN_N_BITS = 2048

PEC50_SCORE_SPEARMAN_WEIGHT = 0.5
PEC50_SCORE_CCC_WEIGHT = 0.5
EFF_SCORE_SPEARMAN_WEIGHT = 0.7
EFF_SCORE_CCC_WEIGHT = 0.3
COMBINED_PEC50_WEIGHT = 0.5
COMBINED_EFFICACY_WEIGHT = 0.5

DEFAULT_FEATURE_SETS = ["descriptors", "morgan2048", "descriptors_morgan2048"]
DEFAULT_MODELS = [
    "ExtraTrees",
    "RandomForest",
    "HistGradientBoosting",
    "XGBoost",
    "LightGBM",
    "CatBoost",
    "Ridge",
    "ElasticNet",
]
SAVE_MODELS = False
MAX_IMPORTANCE_ROWS_PER_TARGET = 100

RDLogger.DisableLog("rdApp.*")

# ===============================================================
def set_all_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)

def safe_float(value, default=np.nan):
    try:
        value = float(value)
    except Exception:
        return default
    return value if np.isfinite(value) else default

def safe_metric_value(value):
    value = safe_float(value, default=0.0)
    return value if np.isfinite(value) else 0.0

def safe_spearman(y_true, y_pred):
    if len(y_true) < 2 or len(y_pred) < 2:
        return 0.0
    return safe_metric_value(spearmanr(y_true, y_pred)[0])

def concordance_correlation_coefficient(y_true, y_pred):
    if len(y_true) < 2 or len(y_pred) < 2:
        return 0.0
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    sd_true = np.std(y_true)
    sd_pred = np.std(y_pred)
    if sd_true < 1e-12 or sd_pred < 1e-12:
        return 0.0
    rho = np.corrcoef(y_true, y_pred)[0][1]
    if not np.isfinite(rho):
        return 0.0
    denominator = np.var(y_true) + np.var(y_pred) + (np.mean(y_true) - np.mean(y_pred)) ** 2
    if denominator < 1e-12:
        return 0.0
    return safe_metric_value(2.0 * rho * sd_true * sd_pred / denominator)

def pec50_score_from_metrics(metrics):
    return safe_metric_value(
        PEC50_SCORE_SPEARMAN_WEIGHT * metrics["pec50_spear"]
        + PEC50_SCORE_CCC_WEIGHT * metrics["pec50_ccc"]
    )

def eff_score_from_metrics(metrics):
    return safe_metric_value(
        EFF_SCORE_SPEARMAN_WEIGHT * metrics["eff_spear"]
        + EFF_SCORE_CCC_WEIGHT * metrics["eff_ccc"]
    )

def combined_from_metrics(metrics):
    return safe_metric_value(
        COMBINED_PEC50_WEIGHT * pec50_score_from_metrics(metrics)
        + COMBINED_EFFICACY_WEIGHT * eff_score_from_metrics(metrics)
    )

def canonical_smiles(smiles):
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return ""
    return Chem.MolToSmiles(mol, canonical=True)

# ===============================================================
def count_phenol_groups(mol):
    count = 0
    for atom in mol.GetAtoms():
        if atom.GetSymbol() == "O" and atom.GetDegree() == 1 and atom.GetTotalNumHs() > 0:
            neigh = atom.GetNeighbors()
            if neigh and neigh[0].GetIsAromatic() and neigh[0].GetSymbol() == "C":
                count += 1
    return float(count)

def get_phenolic_carbon_indices(mol):
    indices = set()
    for atom in mol.GetAtoms():
        if atom.GetSymbol() == "O" and atom.GetDegree() == 1 and atom.GetTotalNumHs() > 0:
            neigh = atom.GetNeighbors()
            if neigh and neigh[0].GetIsAromatic() and neigh[0].GetSymbol() == "C":
                indices.add(neigh[0].GetIdx())
    return indices

def count_catechol_groups(mol):
    phenolic_carbons = get_phenolic_carbon_indices(mol)
    count = 0
    for bond in mol.GetBonds():
        if (
            bond.GetIsAromatic()
            and bond.GetBeginAtomIdx() in phenolic_carbons
            and bond.GetEndAtomIdx() in phenolic_carbons
        ):
            count += 1
    return float(count)

def count_smarts_matches(mol, smarts_list):
    total = 0
    for smarts in smarts_list:
        pattern = Chem.MolFromSmarts(smarts)
        if pattern is None:
            return np.nan
        total += len(mol.GetSubstructMatches(pattern))
    return float(total)

def calc_conjugated_ratio(mol):
    n_atoms = mol.GetNumAtoms()
    conjugated_atoms = set()
    for bond in mol.GetBonds():
        if bond.GetIsConjugated():
            conjugated_atoms.add(bond.GetBeginAtomIdx())
            conjugated_atoms.add(bond.GetEndAtomIdx())
    return float(len(conjugated_atoms) / n_atoms) if n_atoms > 0 else 0.0

def calc_aromatic_atom_ratio(mol):
    n_atoms = mol.GetNumAtoms()
    aromatic_atom_count = sum(1 for atom in mol.GetAtoms() if atom.GetIsAromatic())
    return float(aromatic_atom_count / n_atoms) if n_atoms > 0 else 0.0

MICHAEL_ACCEPTOR_SMARTS = [
    "[C;!R]=[C;!R]-[C,S](=O)[#6,#7,#8]",
    "[C;!R]=[C;!R]-C#N",
    "[C;!R]=[C;!R]-[N+](=O)[O-]",
]
QUINONE_LIKE_SMARTS = [
    "O=C1C=CC(=O)C=C1",
    "O=C1C=CC=CC1=O",
    "O=C1C=CC2=CC=CC(=O)C2=C1",
]
EPOXIDE_SMARTS = ["[OX2r3]1[#6r3][#6r3]1"]
ISOTHIOCYANATE_SMARTS = ["[NX2]=[CX2]=[SX1]"]
ALDEHYDE_SMARTS = ["[CX3H1](=O)[#6,#1]"]

def count_michael_acceptor_groups(mol):
    return count_smarts_matches(mol, MICHAEL_ACCEPTOR_SMARTS)

def count_quinone_like_groups(mol):
    return count_smarts_matches(mol, QUINONE_LIKE_SMARTS)

def count_epoxide_groups(mol):
    return count_smarts_matches(mol, EPOXIDE_SMARTS)

def count_isothiocyanate_groups(mol):
    return count_smarts_matches(mol, ISOTHIOCYANATE_SMARTS)

def count_aldehyde_groups(mol):
    return count_smarts_matches(mol, ALDEHYDE_SMARTS)

def count_reactive_electrophile_groups(mol):
    values = [
        count_michael_acceptor_groups(mol),
        count_quinone_like_groups(mol),
        count_epoxide_groups(mol),
        count_isothiocyanate_groups(mol),
        count_aldehyde_groups(mol),
    ]
    if any(not np.isfinite(value) for value in values):
        return np.nan
    return float(sum(values))

ARE_DESCRIPTOR_FUNCTIONS = {
    "ARE_phenol_count": lambda mol: count_phenol_groups(mol),
    "ARE_catechol_count": lambda mol: count_catechol_groups(mol),
    "ARE_conjugated_ratio": lambda mol: calc_conjugated_ratio(mol),
    "ARE_aromatic_atom_ratio": lambda mol: calc_aromatic_atom_ratio(mol),
    "ARE_michael_acceptor_count": lambda mol: count_michael_acceptor_groups(mol),
    "ARE_quinone_like_count": lambda mol: count_quinone_like_groups(mol),
    "ARE_epoxide_count": lambda mol: count_epoxide_groups(mol),
    "ARE_isothiocyanate_count": lambda mol: count_isothiocyanate_groups(mol),
    "ARE_aldehyde_count": lambda mol: count_aldehyde_groups(mol),
    "ARE_reactive_electrophile_count": lambda mol: count_reactive_electrophile_groups(mol),
}

def rdkit_descriptor_functions():
    return [(name, fn) for name, fn in Descriptors._descList] + list(ARE_DESCRIPTOR_FUNCTIONS.items())

def safe_descriptor_value(fn, mol):
    try:
        value = fn(mol)
    except Exception:
        value = np.nan
    return safe_float(value, default=np.nan)

def morgan_fp_2048(mol):
    bitvect = AllChem.GetMorganFingerprintAsBitVect(mol, MORGAN_RADIUS, nBits=MORGAN_N_BITS)
    arr = np.zeros((MORGAN_N_BITS,), dtype=np.float32)
    DataStructs.ConvertToNumpyArray(bitvect, arr)
    return arr

# ===============================================================
def load_records():
    df = pd.read_csv(DATA_FILE)
    required = ["SMILES", PEC50_COL, EFFICACY_LOG_COL, POTENCY_COL, EFFICACY_COL]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"DATA_FILE 缂哄皯蹇呰鍒? {missing}")

    df = df.dropna(subset=["SMILES", PEC50_COL, EFFICACY_LOG_COL, POTENCY_COL, EFFICACY_COL]).reset_index(drop=True)
    has_sample_weight = SAMPLE_WEIGHT_COL in df.columns
    descriptor_fns = rdkit_descriptor_functions()
    descriptor_names = [name for name, _ in descriptor_fns]

    records = []
    skipped = []
    for row_idx, row in df.iterrows():
        smiles = str(row["SMILES"])
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            skipped.append({"row_idx": row_idx, "SMILES": smiles, "reason": "invalid_smiles"})
            continue
        mol_h = Chem.AddHs(mol)
        if mol_h.GetNumBonds() == 0:
            skipped.append({"row_idx": row_idx, "SMILES": smiles, "reason": "no_bonds_after_add_hs"})
            continue

        descriptor_values = np.asarray([safe_descriptor_value(fn, mol) for _, fn in descriptor_fns], dtype=np.float32)
        fingerprint = morgan_fp_2048(mol)
        compound_id = str(row["Compound_ID"]) if "Compound_ID" in df.columns and pd.notna(row["Compound_ID"]) else str(row_idx)
        sample_weight = safe_float(row[SAMPLE_WEIGHT_COL], default=1.0) if has_sample_weight else 1.0

        records.append(
            {
                "row_idx": int(row_idx),
                "compound_id": compound_id,
                "smiles": smiles,
                "canonical_smiles": canonical_smiles(smiles),
                "assay_family": "",
                "potency": float(row[POTENCY_COL]),
                "efficacy": float(row[EFFICACY_COL]),
                "pec50": float(row[PEC50_COL]),
                "eff_log": float(row[EFFICACY_LOG_COL]),
                "sample_weight": float(sample_weight),
                "descriptors_raw": descriptor_values,
                "morgan2048": fingerprint,
            }
        )
    if not records:
        raise RuntimeError("没有可用于 baseline 的有效分子。")
    return records, descriptor_names, skipped

def split_match_key_from_values(smiles, assay_family, potency, efficacy, pec50, pec50_digits=5):
    return (
        str(smiles),
        str(assay_family) if not pd.isna(assay_family) else "",
        round(float(potency), 5),
        round(float(efficacy), 5),
        round(float(pec50), int(pec50_digits)),
    )

def split_match_key_from_record(record, pec50_digits=5):
    return split_match_key_from_values(
        record["smiles"],
        record["assay_family"],
        record["potency"],
        record["efficacy"],
        record["pec50"],
        pec50_digits=pec50_digits,
    )

def split_by_reference_assignment(records):
    if not os.path.exists(REFERENCE_SPLIT_FILE):
        raise FileNotFoundError(f"固定 split 文件不存在，停止运行: {REFERENCE_SPLIT_FILE}")
    reference_df = pd.read_csv(REFERENCE_SPLIT_FILE)
    required = ["SMILES", "assay_family", "Potency_average", "Efficacy_average", "pEC50", "split"]
    missing = [col for col in required if col not in reference_df.columns]
    if missing:
        raise ValueError(f"固定 split 文件缺少必要列: {missing}")

    split_by_key = defaultdict(list)
    split_by_relaxed_key = defaultdict(list)
    for _, row in reference_df.iterrows():
        key = split_match_key_from_values(
            row["SMILES"],
            row["assay_family"],
            row["Potency_average"],
            row["Efficacy_average"],
            row["pEC50"],
            pec50_digits=5,
        )
        relaxed_key = split_match_key_from_values(
            row["SMILES"],
            row["assay_family"],
            row["Potency_average"],
            row["Efficacy_average"],
            row["pEC50"],
            pec50_digits=3,
        )
        split_name = str(row["split"])
        split_by_key[key].append(split_name)
        split_by_relaxed_key[relaxed_key].append(split_name)

    split_records = {"train": [], "val": [], "test": []}
    missing_records = []
    relaxed_match_count = 0
    for record in records:
        key = split_match_key_from_record(record, pec50_digits=5)
        split_queue = split_by_key.get(key)
        if not split_queue:
            relaxed_key = split_match_key_from_record(record, pec50_digits=3)
            relaxed_queue = split_by_relaxed_key.get(relaxed_key)
            if relaxed_queue:
                split_name = relaxed_queue.pop(0)
                relaxed_match_count += 1

                for strict_key, strict_queue in split_by_key.items():
                    if strict_queue and split_match_key_from_values(
                        strict_key[0], strict_key[1], strict_key[2], strict_key[3], strict_key[4], pec50_digits=3
                    ) == relaxed_key:
                        try:
                            strict_queue.remove(split_name)
                        except ValueError:
                            strict_queue.pop(0)
                        break
            else:
                missing_records.append({k: record[k] for k in ["row_idx", "smiles", "potency", "efficacy", "pec50"]})
                continue
        else:
            split_name = split_queue.pop(0)
            relaxed_key = split_match_key_from_record(record, pec50_digits=3)
            relaxed_queue = split_by_relaxed_key.get(relaxed_key)
            if relaxed_queue:
                try:
                    relaxed_queue.remove(split_name)
                except ValueError:
                    relaxed_queue.pop(0)
        if split_name not in split_records:
            raise ValueError(f"固定 split 文件中出现未知 split: {split_name}")
        split_records[split_name].append(record)

    unused_reference_rows = sum(len(values) for values in split_by_key.values())
    if missing_records or unused_reference_rows:
        raise RuntimeError(
            "固定 split 与当前数据无法一一对齐: "
            f"missing_records={len(missing_records)}, unused_reference_rows={unused_reference_rows}, "
            f"relaxed_match_count={relaxed_match_count}, missing_preview={missing_records[:3]}"
        )
    return split_records["train"], split_records["val"], split_records["test"]

def fit_descriptor_selection(train_records, descriptor_names):

    train_matrix = np.vstack([record["descriptors_raw"] for record in train_records]).astype(np.float64)
    finite_mask = np.all(np.isfinite(train_matrix), axis=0)
    finite_indices = np.where(finite_mask)[0]
    finite_matrix = train_matrix[:, finite_indices]

    variances = np.var(finite_matrix, axis=0)
    variance_mask = variances > DESCRIPTOR_VARIANCE_EPS
    variance_indices = finite_indices[variance_mask]
    filtered_matrix = train_matrix[:, variance_indices]

    kept_local = []
    removed_correlated = []
    if filtered_matrix.shape[1] > 0:
        corr = np.corrcoef(filtered_matrix, rowvar=False)
        corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
        for local_idx in range(filtered_matrix.shape[1]):
            keep = True
            for kept_idx in kept_local:
                if abs(corr[local_idx, kept_idx]) >= DESCRIPTOR_CORR_THRESHOLD:
                    keep = False
                    removed_correlated.append(
                        {
                            "name": descriptor_names[int(variance_indices[local_idx])],
                            "kept_with": descriptor_names[int(variance_indices[kept_idx])],
                            "abs_corr": float(abs(corr[local_idx, kept_idx])),
                        }
                    )
                    break
            if keep:
                kept_local.append(local_idx)

    selected_indices = variance_indices[np.asarray(kept_local, dtype=int)] if kept_local else np.asarray([], dtype=int)
    selected_names = [descriptor_names[int(i)] for i in selected_indices]
    summary = {
        "n_input": int(len(descriptor_names)),
        "n_after_finite": int(len(finite_indices)),
        "n_after_variance": int(len(variance_indices)),
        "n_after_corr": int(len(selected_indices)),
        "variance_threshold": float(DESCRIPTOR_VARIANCE_EPS),
        "correlation_threshold": float(DESCRIPTOR_CORR_THRESHOLD),
        "removed_nonfinite": [descriptor_names[i] for i in range(len(descriptor_names)) if not finite_mask[i]],
        "removed_low_variance": [
            descriptor_names[int(i)] for i, keep in zip(finite_indices, variance_mask) if not bool(keep)
        ],
        "removed_correlated_preview": removed_correlated[:200],
    }
    if len(selected_indices) == 0:
        raise RuntimeError("描述符 train-only 筛选后为空。")
    return selected_indices, selected_names, summary

def stack_targets(records):
    return np.asarray([[record["pec50"], record["eff_log"]] for record in records], dtype=np.float32)

def stack_sample_weight(records):
    return np.asarray([record["sample_weight"] for record in records], dtype=np.float32)

def build_feature_matrix(records, feature_set, selected_descriptor_indices):
    blocks = []
    names = []
    if feature_set in {"descriptors", "descriptors_morgan2048"}:
        descriptors = np.vstack([record["descriptors_raw"][selected_descriptor_indices] for record in records])
        blocks.append(np.nan_to_num(descriptors, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32))
        names.extend([f"DESC::{i}" for i in range(descriptors.shape[1])])
    if feature_set in {"morgan2048", "descriptors_morgan2048"}:
        fp = np.vstack([record["morgan2048"] for record in records]).astype(np.float32)
        blocks.append(fp)
        names.extend([f"MorganFP_{i}" for i in range(MORGAN_N_BITS)])
    if not blocks:
        raise ValueError(f"鏈煡 feature_set: {feature_set}")
    return np.concatenate(blocks, axis=1).astype(np.float32), names

def fit_feature_scaler(x_train):

    x_train64 = np.asarray(x_train, dtype=np.float64)
    return {
        "mean": x_train64.mean(axis=0, keepdims=True).astype(np.float32),
        "std": (x_train64.std(axis=0, keepdims=True) + 1e-8).astype(np.float32),
    }

def transform_x(x, scaler, standardize):
    if not standardize:
        return x
    return ((x - scaler["mean"]) / scaler["std"]).astype(np.float32)

def fit_target_normalization(y_train_raw):
    y_mean = y_train_raw.mean(axis=0)
    y_std = y_train_raw.std(axis=0) + 1e-8
    return {
        "mean_pec50": float(y_mean[0]),
        "std_pec50": float(y_std[0]),
        "mean_eff": float(y_mean[1]),
        "std_eff": float(y_std[1]),
    }

def transform_y(y_raw, params):
    y = y_raw.copy().astype(np.float32)
    y[:, 0] = (y[:, 0] - params["mean_pec50"]) / params["std_pec50"]
    y[:, 1] = (y[:, 1] - params["mean_eff"]) / params["std_eff"]
    return y

def inverse_predictions(pred_norm, params):
    pred_norm = np.asarray(pred_norm, dtype=np.float32)
    pred_pec50 = pred_norm[:, 0] * params["std_pec50"] + params["mean_pec50"]
    pred_eff_log = pred_norm[:, 1] * params["std_eff"] + params["mean_eff"]
    pred_eff = np.maximum(np.expm1(pred_eff_log), 0.0)
    return pred_pec50.astype(float), pred_eff.astype(float), pred_eff_log.astype(float)

def truth_arrays(y_raw):
    true_pec50 = y_raw[:, 0].astype(float)
    true_eff_log = y_raw[:, 1].astype(float)
    true_eff = np.expm1(true_eff_log)
    return true_pec50, true_eff, true_eff_log

def calculate_metrics(y_raw, pred_norm, params):
    true_pec50, true_eff, _ = truth_arrays(y_raw)
    pred_pec50, pred_eff, _ = inverse_predictions(pred_norm, params)
    metrics = {
        "pec50_mae": float(mean_absolute_error(true_pec50, pred_pec50)),
        "pec50_rmse": float(math.sqrt(mean_squared_error(true_pec50, pred_pec50))),
        "pec50_spear": float(safe_spearman(true_pec50, pred_pec50)),
        "pec50_ccc": float(concordance_correlation_coefficient(true_pec50, pred_pec50)),
        "eff_mae": float(mean_absolute_error(true_eff, pred_eff)),
        "eff_rmse": float(math.sqrt(mean_squared_error(true_eff, pred_eff))),
        "eff_spear": float(safe_spearman(true_eff, pred_eff)),
        "eff_ccc": float(concordance_correlation_coefficient(true_eff, pred_eff)),
    }
    metrics["pec50_score"] = pec50_score_from_metrics(metrics)
    metrics["eff_score"] = eff_score_from_metrics(metrics)
    metrics["combined_score"] = combined_from_metrics(metrics)
    return metrics

# ===============================================================
def build_model_registry(seed):
    registry = {}
    registry["ExtraTrees"] = {
        "standardize": False,
        "pec50": ExtraTreesRegressor(
            n_estimators=800, min_samples_leaf=1, max_features="sqrt", random_state=seed, n_jobs=-1
        ),
        "eff": ExtraTreesRegressor(
            n_estimators=800, min_samples_leaf=1, max_features="sqrt", random_state=seed + 17, n_jobs=-1
        ),
    }
    registry["RandomForest"] = {
        "standardize": False,
        "pec50": RandomForestRegressor(
            n_estimators=800, min_samples_leaf=1, max_features="sqrt", random_state=seed, n_jobs=-1
        ),
        "eff": RandomForestRegressor(
            n_estimators=800, min_samples_leaf=1, max_features="sqrt", random_state=seed + 17, n_jobs=-1
        ),
    }
    registry["HistGradientBoosting"] = {
        "standardize": False,
        "pec50": HistGradientBoostingRegressor(
            max_iter=500, learning_rate=0.04, l2_regularization=0.02, random_state=seed
        ),
        "eff": HistGradientBoostingRegressor(
            max_iter=500, learning_rate=0.04, l2_regularization=0.02, random_state=seed + 17
        ),
    }
    registry["Ridge"] = {
        "standardize": True,
        "pec50": Ridge(alpha=8.0, random_state=seed),
        "eff": Ridge(alpha=8.0, random_state=seed + 17),
    }
    registry["ElasticNet"] = {
        "standardize": True,
        "pec50": ElasticNet(alpha=0.002, l1_ratio=0.15, max_iter=20000, random_state=seed),
        "eff": ElasticNet(alpha=0.002, l1_ratio=0.15, max_iter=20000, random_state=seed + 17),
    }

    try:
        from xgboost import XGBRegressor

        registry["XGBoost"] = {
            "standardize": False,
            "pec50": XGBRegressor(
                objective="reg:squarederror",
                n_estimators=800,
                learning_rate=0.03,
                max_depth=4,
                min_child_weight=2,
                subsample=0.85,
                colsample_bytree=0.75,
                reg_lambda=2.0,
                reg_alpha=0.05,
                random_state=seed,
                n_jobs=-1,
                tree_method="hist",
            ),
            "eff": XGBRegressor(
                objective="reg:squarederror",
                n_estimators=800,
                learning_rate=0.03,
                max_depth=4,
                min_child_weight=2,
                subsample=0.85,
                colsample_bytree=0.75,
                reg_lambda=2.0,
                reg_alpha=0.05,
                random_state=seed + 17,
                n_jobs=-1,
                tree_method="hist",
            ),
        }
    except ImportError:
        pass

    try:
        from lightgbm import LGBMRegressor

        registry["LightGBM"] = {
            "standardize": False,
            "pec50": LGBMRegressor(
                n_estimators=900,
                learning_rate=0.025,
                num_leaves=31,
                min_child_samples=12,
                subsample=0.85,
                colsample_bytree=0.75,
                reg_lambda=2.0,
                reg_alpha=0.05,
                random_state=seed,
                n_jobs=-1,
                verbose=-1,
            ),
            "eff": LGBMRegressor(
                n_estimators=900,
                learning_rate=0.025,
                num_leaves=31,
                min_child_samples=12,
                subsample=0.85,
                colsample_bytree=0.75,
                reg_lambda=2.0,
                reg_alpha=0.05,
                random_state=seed + 17,
                n_jobs=-1,
                verbose=-1,
            ),
        }
    except ImportError:
        pass

    try:
        from catboost import CatBoostRegressor

        registry["CatBoost"] = {
            "standardize": False,
            "pec50": CatBoostRegressor(
                iterations=900,
                learning_rate=0.025,
                depth=6,
                l2_leaf_reg=5.0,
                loss_function="RMSE",
                random_seed=seed,
                verbose=False,
                allow_writing_files=False,
                thread_count=-1,
            ),
            "eff": CatBoostRegressor(
                iterations=900,
                learning_rate=0.025,
                depth=6,
                l2_leaf_reg=5.0,
                loss_function="RMSE",
                random_seed=seed + 17,
                verbose=False,
                allow_writing_files=False,
                thread_count=-1,
            ),
        }
    except ImportError:
        pass

    return registry

def fit_single_model(model, x, y, sample_weight):
    try:
        model.fit(x, y, sample_weight=sample_weight)
    except TypeError:
        model.fit(x, y)
    return model

def extract_importance(model, feature_names):
    values = None
    if hasattr(model, "feature_importances_"):
        values = np.asarray(model.feature_importances_, dtype=float)
    elif hasattr(model, "coef_"):
        values = np.abs(np.asarray(model.coef_, dtype=float).reshape(-1))
    if values is None or values.size != len(feature_names):
        return []
    order = np.argsort(-np.abs(values))[:MAX_IMPORTANCE_ROWS_PER_TARGET]
    return [
        {
            "rank": int(rank + 1),
            "feature_name": str(feature_names[int(idx)]),
            "importance": float(values[int(idx)]),
        }
        for rank, idx in enumerate(order)
        if np.isfinite(values[int(idx)]) and abs(values[int(idx)]) > 0.0
    ]

# ===============================================================
def prediction_rows(records, pred_norm, params, split, feature_set, model_name, seed, prediction_kind, pred_std=None):
    pred_pec50, pred_eff, pred_eff_log = inverse_predictions(pred_norm, params)
    rows = []
    pred_std = pred_std or {}
    for idx, (record, pred_p, pred_e, pred_e_log) in enumerate(zip(records, pred_pec50, pred_eff, pred_eff_log)):
        rows.append(
            {
                "feature_set": feature_set,
                "model_name": model_name,
                "seed": seed,
                "prediction_kind": prediction_kind,
                "split": split,
                "row_idx": record["row_idx"],
                "Compound_ID": record["compound_id"],
                "SMILES": record["smiles"],
                "pEC50_true": record["pec50"],
                "Efficacy_log_true": record["eff_log"],
                "Efficacy_true": record["efficacy"],
                "sample_weight": record["sample_weight"],
                "pred_pEC50": float(pred_p),
                "pred_Efficacy_log": float(pred_e_log),
                "pred_Efficacy": float(pred_e),
                "pred_pEC50_std": float(pred_std.get("pec50", [np.nan] * len(records))[idx]),
                "pred_Efficacy_log_std": float(pred_std.get("eff_log", [np.nan] * len(records))[idx]),
            }
        )
    return rows

def metrics_rows_for_predictions(split_to_records, split_to_y, split_to_pred, params, feature_set, model_name, seed):
    rows = []
    for split, y_raw in split_to_y.items():
        metrics = calculate_metrics(y_raw, split_to_pred[split], params)
        rows.append(
            {
                "feature_set": feature_set,
                "model_name": model_name,
                "seed": seed,
                "split": split,
                **metrics,
                "n": int(len(split_to_records[split])),
            }
        )
    return rows

def train_one(seed, feature_set, model_name, model_spec, data_pack, result_dir, save_models):
    set_all_seeds(seed)
    train_records = data_pack["train_records"]
    split_to_records = data_pack["split_to_records"]
    selected_descriptor_indices = data_pack["selected_descriptor_indices"]
    selected_descriptor_names = data_pack["selected_descriptor_names"]
    target_params = data_pack["target_params"]

    x_train_raw, feature_names_raw = build_feature_matrix(train_records, feature_set, selected_descriptor_indices)
    feature_names = []
    desc_cursor = 0
    for raw_name in feature_names_raw:
        if raw_name.startswith("DESC::"):
            feature_names.append(selected_descriptor_names[desc_cursor])
            desc_cursor += 1
        else:
            feature_names.append(raw_name)

    feature_scaler = fit_feature_scaler(x_train_raw)
    standardize = bool(model_spec["standardize"])
    split_to_x = {}
    split_to_y = {}
    for split, records in split_to_records.items():
        x_raw, _ = build_feature_matrix(records, feature_set, selected_descriptor_indices)
        split_to_x[split] = transform_x(x_raw, feature_scaler, standardize)
        split_to_y[split] = stack_targets(records)

    y_train_norm = transform_y(split_to_y["train"], target_params)
    w_train = stack_sample_weight(train_records)
    p_weights = np.ones_like(w_train, dtype=np.float32)

    model_pec50 = clone(model_spec["pec50"])
    model_eff = clone(model_spec["eff"])
    start_time = time.time()
    model_pec50 = fit_single_model(model_pec50, split_to_x["train"], y_train_norm[:, 0], p_weights)
    model_eff = fit_single_model(model_eff, split_to_x["train"], y_train_norm[:, 1], w_train)
    elapsed = time.time() - start_time

    split_to_pred = {}
    for split, x in split_to_x.items():
        pred_pec50_norm = np.asarray(model_pec50.predict(x), dtype=np.float32).reshape(-1)
        pred_eff_norm = np.asarray(model_eff.predict(x), dtype=np.float32).reshape(-1)
        split_to_pred[split] = np.column_stack([pred_pec50_norm, pred_eff_norm]).astype(np.float32)

    metric_rows = metrics_rows_for_predictions(
        split_to_records, split_to_y, split_to_pred, target_params, feature_set, model_name, seed
    )
    for row in metric_rows:
        row["fit_seconds"] = float(elapsed)
        row["n_features"] = int(len(feature_names))
        row["standardize_features"] = bool(standardize)

    pred_rows = []
    for split, records in split_to_records.items():
        pred_rows.extend(
            prediction_rows(records, split_to_pred[split], target_params, split, feature_set, model_name, seed, "seed")
        )

    importance_rows = []
    for target_name, model in [("pEC50", model_pec50), ("Efficacy_log", model_eff)]:
        for item in extract_importance(model, feature_names):
            importance_rows.append(
                {
                    "feature_set": feature_set,
                    "model_name": model_name,
                    "seed": seed,
                    "target": target_name,
                    **item,
                }
            )

    if save_models:
        model_dir = os.path.join(result_dir, "models", feature_set, model_name, f"seed{seed}")
        os.makedirs(model_dir, exist_ok=True)
        joblib.dump({"pEC50": model_pec50, "Efficacy_log": model_eff}, os.path.join(model_dir, "models.joblib"))
        with open(os.path.join(model_dir, "feature_names.json"), "w", encoding="utf-8") as f:
            json.dump(feature_names, f, ensure_ascii=False, indent=2)

    return {
        "metric_rows": metric_rows,
        "prediction_rows": pred_rows,
        "importance_rows": importance_rows,
        "split_to_pred": split_to_pred,
        "split_to_y": split_to_y,
        "split_to_records": split_to_records,
    }

def summarize_mean_std(metric_df):
    metric_cols = [
        "pec50_mae",
        "pec50_rmse",
        "pec50_spear",
        "pec50_ccc",
        "eff_mae",
        "eff_rmse",
        "eff_spear",
        "eff_ccc",
        "pec50_score",
        "eff_score",
        "combined_score",
        "fit_seconds",
        "n_features",
    ]
    rows = []
    for keys, group in metric_df.groupby(["feature_set", "model_name", "split"], dropna=False):
        feature_set, model_name, split = keys
        row = {
            "feature_set": feature_set,
            "model_name": model_name,
            "split": split,
            "n_seeds": int(group["seed"].nunique()),
            "n": int(group["n"].iloc[0]),
        }
        for col in metric_cols:
            row[f"{col}_mean"] = float(group[col].mean())
            row[f"{col}_std"] = float(group[col].std(ddof=0))
        rows.append(row)
    return pd.DataFrame(rows)

def build_ensemble_outputs(all_seed_outputs, target_params):
    ensemble_metric_rows = []
    ensemble_prediction_rows = []
    grouped = defaultdict(list)
    for key, output in all_seed_outputs.items():
        feature_set, model_name, seed = key
        grouped[(feature_set, model_name)].append((seed, output))

    for (feature_set, model_name), seed_outputs in grouped.items():
        split_to_records = seed_outputs[0][1]["split_to_records"]
        split_to_y = seed_outputs[0][1]["split_to_y"]
        split_to_ensemble_pred = {}
        split_to_std = {}
        for split in ["train", "val", "test"]:
            pred_stack = np.stack([output["split_to_pred"][split] for _, output in seed_outputs], axis=0)
            split_to_ensemble_pred[split] = pred_stack.mean(axis=0)
            split_to_std[split] = {
                "pec50": pred_stack[:, :, 0].std(axis=0),
                "eff_log": pred_stack[:, :, 1].std(axis=0),
            }
        for row in metrics_rows_for_predictions(
            split_to_records, split_to_y, split_to_ensemble_pred, target_params, feature_set, model_name, "ensemble"
        ):
            row["n_seed_models"] = int(len(seed_outputs))
            ensemble_metric_rows.append(row)
        for split, records in split_to_records.items():
            ensemble_prediction_rows.extend(
                prediction_rows(
                    records,
                    split_to_ensemble_pred[split],
                    target_params,
                    split,
                    feature_set,
                    model_name,
                    "ensemble",
                    "ensemble_mean",
                    pred_std=split_to_std[split],
                )
            )
    return ensemble_metric_rows, ensemble_prediction_rows

def parse_args():
    parser = argparse.ArgumentParser(description="simulation tabular baseline runner")
    parser.add_argument("--quick", action="store_true", help="只跑 seed42 + descriptors + ExtraTrees，用于快速验收。")
    parser.add_argument("--result-name", default=RUN_NAME, help="Run directory name under output_result/Traditional Baselines.")
    parser.add_argument("--save-models", action="store_true", default=SAVE_MODELS, help="保存每个模型的 joblib 文件。")

    parser.add_argument("--seeds", nargs="*", type=int, default=TRAIN_SEEDS)
    parser.add_argument("--feature-sets", nargs="*", default=DEFAULT_FEATURE_SETS)
    parser.add_argument("--models", nargs="*", default=DEFAULT_MODELS)
    return parser.parse_args()

def main():
    args = parse_args()
    if args.quick:
        args.seeds = [42]
        args.feature_sets = ["descriptors"]
        args.models = ["ExtraTrees"]

    result_dir = os.path.join(SAVE_DIR_ROOT, args.result_name)
    os.makedirs(result_dir, exist_ok=True)

    records, descriptor_names, skipped = load_records()
    train_records, val_records, test_records = split_by_reference_assignment(records)
    split_to_records = {"train": train_records, "val": val_records, "test": test_records}
    selected_descriptor_indices, selected_descriptor_names, descriptor_summary = fit_descriptor_selection(
        train_records, descriptor_names
    )
    target_params = fit_target_normalization(stack_targets(train_records))

    data_pack = {
        "train_records": train_records,
        "split_to_records": split_to_records,
        "selected_descriptor_indices": selected_descriptor_indices,
        "selected_descriptor_names": selected_descriptor_names,
        "target_params": target_params,
    }

    run_config = {
        "data_file": DATA_FILE,
        "reference_split_file": REFERENCE_SPLIT_FILE,
        "result_dir": result_dir,
        "seeds": args.seeds,
        "feature_sets": args.feature_sets,
        "models": args.models,
        "quick": bool(args.quick),
        "save_models": bool(args.save_models),
        "n_records": int(len(records)),
        "n_skipped": int(len(skipped)),
        "n_train": int(len(train_records)),
        "n_val": int(len(val_records)),
        "n_test": int(len(test_records)),
        "target_normalization": target_params,
        "score_weights": {
            "pec50_score": {
                "spearman": PEC50_SCORE_SPEARMAN_WEIGHT,
                "ccc": PEC50_SCORE_CCC_WEIGHT,
            },
            "eff_score": {
                "spearman": EFF_SCORE_SPEARMAN_WEIGHT,
                "ccc": EFF_SCORE_CCC_WEIGHT,
            },
            "combined": {
                "pec50_score": COMBINED_PEC50_WEIGHT,
                "eff_score": COMBINED_EFFICACY_WEIGHT,
            },
        },
        "descriptor_selection": descriptor_summary,
        "selected_descriptor_names": selected_descriptor_names,
        "custom_are_descriptor_names": list(ARE_DESCRIPTOR_FUNCTIONS.keys()),
    }
    with open(os.path.join(result_dir, "baseline_run_config.json"), "w", encoding="utf-8") as f:
        json.dump(run_config, f, ensure_ascii=False, indent=2)

    all_metric_rows = []
    all_prediction_rows = []
    all_importance_rows = []
    all_seed_outputs = {}

    for seed in args.seeds:
        registry = build_model_registry(seed)
        for feature_set in args.feature_sets:
            for model_name in args.models:
                if model_name not in registry:
                    print(f"[Skip] model={model_name} is unavailable in current environment.")
                    continue
                print(f"\n=== seed={seed} feature_set={feature_set} model={model_name} ===")
                output = train_one(
                    seed,
                    feature_set,
                    model_name,
                    registry[model_name],
                    data_pack,
                    result_dir,
                    args.save_models,
                )
                all_metric_rows.extend(output["metric_rows"])
                all_prediction_rows.extend(output["prediction_rows"])
                all_importance_rows.extend(output["importance_rows"])
                all_seed_outputs[(feature_set, model_name, seed)] = output

    ensemble_metric_rows, ensemble_prediction_rows = build_ensemble_outputs(all_seed_outputs, target_params)
    all_prediction_rows.extend(ensemble_prediction_rows)

    metric_df = pd.DataFrame(all_metric_rows)
    metric_df.to_csv(os.path.join(result_dir, "baseline_model_comparison_by_seed.csv"), index=False, encoding="utf-8-sig")
    summarize_mean_std(metric_df).to_csv(
        os.path.join(result_dir, "baseline_model_comparison_mean_std.csv"), index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(all_prediction_rows).to_csv(
        os.path.join(result_dir, "baseline_predictions_by_split.csv"), index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(ensemble_metric_rows).to_csv(
        os.path.join(result_dir, "baseline_ensemble_metrics_summary.csv"), index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(all_importance_rows).to_csv(
        os.path.join(result_dir, "baseline_feature_importance.csv"), index=False, encoding="utf-8-sig"
    )

    print("\nDone.")
    print(f"Result dir: {result_dir}")
    print(
        f"Split counts: train={len(train_records)}, val={len(val_records)}, test={len(test_records)}, "
        f"selected_descriptors={len(selected_descriptor_names)}"
    )

if __name__ == "__main__":
    main()
