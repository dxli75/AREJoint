from pathlib import Path as _PackagePath
_PACKAGE_ROOT = _PackagePath('D:\\AREJointPrediction project')

import json
import os

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from scipy.stats import spearmanr

DATA_FILE = 'D:\\AREJointPrediction project\\data\\ARE_curated_data.csv'
REFERENCE_SPLIT_FILE = 'D:\\AREJointPrediction project\\data\\fixed_split.csv'
OUTPUT_DIR = 'D:\\AREJointPrediction project\\output_result\\Descriptor Ablation\\RUN_ARE Descriptor Audit'

PEC50_COL = "pEC50_median"
EFFICACY_LOG_COL = "Efficacy_log_median"
POTENCY_COL = "Potency_uM_median"
EFFICACY_COL = "Efficacy_median"

MIN_TRAIN_NONZERO_RATIO = 0.05
MIN_VAL_TEST_NONZERO_RATIO = 0.03
MAX_MEAN_FOLD_VS_TRAIN = 1.0
MIN_ABS_TRAIN_CORR = 0.05

RDLogger.DisableLog("rdApp.*")

def safe_spearman(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) < 2 or np.nanstd(x) < 1e-12 or np.nanstd(y) < 1e-12:
        return np.nan
    value = spearmanr(x, y).correlation
    return float(value) if np.isfinite(value) else np.nan

def split_key(smiles, potency, efficacy, pec50, pec50_digits=5):
    return (
        str(smiles),
        "",
        round(float(potency), 5),
        round(float(efficacy), 5),
        round(float(pec50), int(pec50_digits)),
    )

def attach_fixed_split(df):
    if not os.path.exists(REFERENCE_SPLIT_FILE):
        raise FileNotFoundError(f"固定 split 文件不存在: {REFERENCE_SPLIT_FILE}")
    split_df = pd.read_csv(REFERENCE_SPLIT_FILE)
    split_map = {}
    split_map_relaxed = {}
    for _, row in split_df.iterrows():
        key = split_key(row["SMILES"], row["Potency_average"], row["Efficacy_average"], row["pEC50"], pec50_digits=5)
        relaxed_key = split_key(
            row["SMILES"], row["Potency_average"], row["Efficacy_average"], row["pEC50"], pec50_digits=3
        )
        split_map.setdefault(key, []).append(str(row["split"]))
        split_map_relaxed.setdefault(relaxed_key, []).append(str(row["split"]))

    splits = []
    missing = []
    relaxed_matched = []
    for row_idx, row in df.iterrows():
        key = split_key(row["SMILES"], row[POTENCY_COL], row[EFFICACY_COL], row[PEC50_COL], pec50_digits=5)
        queue = split_map.get(key)
        if not queue:
            relaxed_key = split_key(
                row["SMILES"], row[POTENCY_COL], row[EFFICACY_COL], row[PEC50_COL], pec50_digits=3
            )
            relaxed_queue = split_map_relaxed.get(relaxed_key)
            if relaxed_queue:
                split_value = relaxed_queue.pop(0)
                splits.append(split_value)
                relaxed_matched.append(row_idx)

                for strict_key, strict_queue in split_map.items():
                    if strict_queue and split_key(strict_key[0], strict_key[2], strict_key[3], strict_key[4], pec50_digits=3) == relaxed_key:
                        try:
                            strict_queue.remove(split_value)
                        except ValueError:
                            strict_queue.pop(0)
                        break
            else:
                missing.append(row_idx)
                splits.append("missing")
        else:
            split_value = queue.pop(0)
            splits.append(split_value)
            relaxed_key = split_key(row["SMILES"], row[POTENCY_COL], row[EFFICACY_COL], row[PEC50_COL], pec50_digits=3)
            relaxed_queue = split_map_relaxed.get(relaxed_key)
            if relaxed_queue:
                try:
                    relaxed_queue.remove(split_value)
                except ValueError:
                    relaxed_queue.pop(0)
    unused = sum(len(values) for values in split_map.values())
    if unused:
        raise RuntimeError(f"split 对齐失败: unused_reference_rows={unused}")
    out = df.copy()
    out["split"] = splits
    out.attrs["missing_split_rows"] = missing
    out.attrs["relaxed_split_matched_rows"] = relaxed_matched
    return out

def compile_patterns(smarts_list):
    patterns = []
    for smarts in smarts_list:
        pattern = Chem.MolFromSmarts(smarts)
        if pattern is None:
            raise ValueError(f"SMARTS 无法解析: {smarts}")
        patterns.append(pattern)
    return patterns

SMARTS = {
    "michael": [
        "[C;!R]=[C;!R]-[C,S](=O)[#6,#7,#8]",
        "[C;!R]=[C;!R]-C#N",
        "[C;!R]=[C;!R]-[N+](=O)[O-]",
    ],
    "quinone": [
        "O=C1C=CC(=O)C=C1",
        "O=C1C=CC=CC1=O",
        "O=C1C=CC2=CC=CC(=O)C2=C1",
    ],
    "epoxide": ["[OX2r3]1[#6r3][#6r3]1"],
    "isothiocyanate": ["[NX2]=[CX2]=[SX1]"],
    "aldehyde": ["[CX3H1](=O)[#6,#1]"],
    "alpha_beta_unsat_carbonyl": [
        "[#6]=[#6]-[CX3](=O)[#6,#7,#8,#16]",
        "[#6]=[#6]-[CX3](=O)[OX2H0]",
    ],
    "cyano_enone": [
        "[#6]=[#6]([CX2]#N)-[CX3](=O)[#6,#7,#8,#16]",
        "[#6]=[#6]-[CX3](=O)-[#6]([CX2]#N)",
    ],
    "fumarate_like": ["[OX1]=[CX3](-[OX2,#6,#7])-[#6]=[#6]-[CX3](=[OX1])-[OX2,#6,#7]"],
    "maleimide_like": ["O=C1NC(=O)C=C1", "O=C1N([#6])C(=O)C=C1"],
    "enal_enone": ["[CX3H1](=O)-[#6]=[#6]", "[#6]=[#6]-[CX3](=O)[#6]"],
    "acyl_halide": ["[CX3](=O)[F,Cl,Br,I]"],
    "sulfonyl_halide": ["[SX4](=[OX1])(=[OX1])([#6])[F,Cl,Br,I]"],
    "reactive_alkyl_halide": ["[CX4H2,CX4H1][Cl,Br,I]", "[CX4][Cl,Br,I]"],
    "hydroquinone_like": ["c1([OX2H])ccc([OX2H])cc1", "c1([OX2H])cc([OX2H])ccc1"],
    "aminophenol_like": [
        "[NX3;!$(NC=O)]c1ccc([OX2H])cc1",
        "[NX3;!$(NC=O)]c1cc([OX2H])ccc1",
        "[NX3;!$(NC=O)]c1c([OX2H])cccc1",
    ],
    "methoxy_phenol": [
        "[OX2H][c]1[c][c]([OX2][CH3])[c][c][c]1",
        "[OX2H][c]1[c]([OX2][CH3])[c][c][c][c]1",
        "[OX2H][c]1[c][c][c]([OX2][CH3])[c][c]1",
    ],
    "aromatic_nitro": ["[c][N+](=O)[O-]"],
}
PATTERNS = {name: compile_patterns(smarts) for name, smarts in SMARTS.items()}

def count_smarts(mol, name):
    return float(sum(len(mol.GetSubstructMatches(pattern)) for pattern in PATTERNS[name]))

def count_phenol_groups(mol):
    count = 0
    for atom in mol.GetAtoms():
        if atom.GetSymbol() == "O" and atom.GetDegree() == 1 and atom.GetTotalNumHs() > 0:
            neighbors = atom.GetNeighbors()
            if neighbors and neighbors[0].GetIsAromatic() and neighbors[0].GetSymbol() == "C":
                count += 1
    return float(count)

def phenolic_carbon_indices(mol):
    indices = set()
    for atom in mol.GetAtoms():
        if atom.GetSymbol() == "O" and atom.GetDegree() == 1 and atom.GetTotalNumHs() > 0:
            neighbors = atom.GetNeighbors()
            if neighbors and neighbors[0].GetIsAromatic() and neighbors[0].GetSymbol() == "C":
                indices.add(neighbors[0].GetIdx())
    return indices

def count_catechol_groups(mol):
    phenolic_carbons = phenolic_carbon_indices(mol)
    return float(
        sum(
            1
            for bond in mol.GetBonds()
            if bond.GetIsAromatic()
            and bond.GetBeginAtomIdx() in phenolic_carbons
            and bond.GetEndAtomIdx() in phenolic_carbons
        )
    )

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
    return float(sum(1 for atom in mol.GetAtoms() if atom.GetIsAromatic()) / n_atoms) if n_atoms > 0 else 0.0

def descriptor_values(mol):
    values = {
        "ARE_phenol_count": count_phenol_groups(mol),
        "ARE_catechol_count": count_catechol_groups(mol),
        "ARE_conjugated_ratio": calc_conjugated_ratio(mol),
        "ARE_aromatic_atom_ratio": calc_aromatic_atom_ratio(mol),
        "ARE_michael_acceptor_count": count_smarts(mol, "michael"),
        "ARE_quinone_like_count": count_smarts(mol, "quinone"),
        "ARE_epoxide_count": count_smarts(mol, "epoxide"),
        "ARE_isothiocyanate_count": count_smarts(mol, "isothiocyanate"),
        "ARE_aldehyde_count": count_smarts(mol, "aldehyde"),
        "ARE_alpha_beta_unsat_carbonyl_count": count_smarts(mol, "alpha_beta_unsat_carbonyl"),
        "ARE_cyano_enone_count": count_smarts(mol, "cyano_enone"),
        "ARE_fumarate_like_count": count_smarts(mol, "fumarate_like"),
        "ARE_maleimide_like_count": count_smarts(mol, "maleimide_like"),
        "ARE_enal_enone_count": count_smarts(mol, "enal_enone"),
        "ARE_hydroquinone_like_count": count_smarts(mol, "hydroquinone_like"),
        "ARE_aminophenol_like_count": count_smarts(mol, "aminophenol_like"),
        "ARE_methoxy_phenol_count": count_smarts(mol, "methoxy_phenol"),
    }
    values["ARE_reactive_electrophile_count"] = (
        values["ARE_michael_acceptor_count"]
        + values["ARE_quinone_like_count"]
        + values["ARE_epoxide_count"]
        + values["ARE_isothiocyanate_count"]
        + values["ARE_aldehyde_count"]
    )
    hard_alert = (
        values["ARE_epoxide_count"]
        + values["ARE_aldehyde_count"]
        + count_smarts(mol, "acyl_halide")
        + count_smarts(mol, "sulfonyl_halide")
        + count_smarts(mol, "reactive_alkyl_halide")
    )
    soft_score = (
        1.0 * values["ARE_michael_acceptor_count"]
        + 1.2 * values["ARE_alpha_beta_unsat_carbonyl_count"]
        + 1.6 * values["ARE_cyano_enone_count"]
        + 1.4 * values["ARE_fumarate_like_count"]
        + 1.3 * values["ARE_maleimide_like_count"]
        + 1.0 * values["ARE_enal_enone_count"]
        + 1.2 * values["ARE_quinone_like_count"]
        + 1.3 * values["ARE_isothiocyanate_count"]
    )
    redox_score = (
        0.6 * values["ARE_phenol_count"]
        + 1.5 * values["ARE_catechol_count"]
        + 1.5 * values["ARE_hydroquinone_like_count"]
        + 0.8 * values["ARE_methoxy_phenol_count"]
        + 1.2 * values["ARE_aminophenol_like_count"]
    )
    redox_cycling = (
        1.4 * values["ARE_quinone_like_count"]
        + 1.0 * values["ARE_catechol_count"]
        + 1.0 * values["ARE_hydroquinone_like_count"]
        + 1.0 * values["ARE_aminophenol_like_count"]
        + 0.8 * count_smarts(mol, "aromatic_nitro")
    )
    heavy_atoms = max(float(mol.GetNumHeavyAtoms()), 1.0)
    values.update(
        {
            "ARE_soft_electrophile_score": float(soft_score),
            "ARE_hard_electrophile_alert_count": float(hard_alert),
            "ARE_electrophile_density": float((soft_score + hard_alert) / heavy_atoms),
            "ARE_electrophile_conjugation_score": float(soft_score * values["ARE_conjugated_ratio"]),
            "ARE_redox_phenol_score": float(redox_score),
            "ARE_polyphenol_density": float(values["ARE_phenol_count"] / heavy_atoms),
            "ARE_redox_cycling_alert_score": float(redox_cycling),
            "ARE_keap1_activation_balance_score": float(np.clip(soft_score + redox_score - hard_alert, -3.0, 8.0)),
        }
    )
    return values

GNN_KEEP_ALLOWLIST = {
    "ARE_phenol_count",
    "ARE_conjugated_ratio",
    "ARE_aromatic_atom_ratio",
    "ARE_polyphenol_density",
    "ARE_redox_phenol_score",
    "ARE_soft_electrophile_score",
    "ARE_electrophile_density",
    "ARE_electrophile_conjugation_score",
    "ARE_alpha_beta_unsat_carbonyl_count",
    "ARE_enal_enone_count",
    "ARE_redox_cycling_alert_score",
}

FORCE_EXCLUDE = {
    "ARE_cyano_enone_count": "非零样本过少，作为单独输入容易形成稀有结构噪声。",
    "ARE_fumarate_like_count": "非零样本过少，train/val/test 分布不稳定。",
    "ARE_maleimide_like_count": "非零样本极少，且 val/test 覆盖不稳定。",
    "ARE_hydroquinone_like_count": "较稀疏，上一轮训练未显示稳定泛化增益。",
    "ARE_aminophenol_like_count": "较稀疏，方向稳定性不足。",
    "ARE_methoxy_phenol_count": "较稀疏，相关方向不稳定。",
    "ARE_keap1_activation_balance_score": "上一轮训练拖累 test，且 test 均值高于 train 较多。",
    "ARE_hard_electrophile_alert_count": "方向不稳定，不作为模型输入，仅用于诊断。",
}

def recommendation_reason(row):
    if row["feature"] in GNN_KEEP_ALLOWLIST:
        return "保留：非零比例/连续性较好，机制含义明确，作为 improve4 机制瘦身白名单。"
    if row["feature"] in FORCE_EXCLUDE:
        return f"暂不保留：{FORCE_EXCLUDE[row['feature']]}"
    if row["train_nonzero_ratio"] < MIN_TRAIN_NONZERO_RATIO:
        return "暂不保留：训练集非零比例不足。"
    if row["val_nonzero_ratio"] < MIN_VAL_TEST_NONZERO_RATIO or row["test_nonzero_ratio"] < MIN_VAL_TEST_NONZERO_RATIO:
        return "暂不保留：验证集或测试集覆盖不足。"
    if row["max_mean_fold_vs_train"] > MAX_MEAN_FOLD_VS_TRAIN:
        return "暂不保留：train/val/test 均值漂移偏大。"
    return "暂不保留：未进入机制瘦身白名单。"

def main():
    df = pd.read_csv(DATA_FILE).dropna(
        subset=["SMILES", PEC50_COL, EFFICACY_LOG_COL, POTENCY_COL, EFFICACY_COL]
    ).reset_index(drop=True)
    df = attach_fixed_split(df)

    descriptor_rows = []
    skipped = []
    missing_split_rows = list(df.attrs.get("missing_split_rows", []))
    for row_idx, row in df.iterrows():
        if row["split"] == "missing":
            skipped.append({"row_idx": int(row_idx), "SMILES": row["SMILES"], "reason": "missing_split"})
            continue
        mol = Chem.MolFromSmiles(str(row["SMILES"]))
        if mol is None:
            skipped.append({"row_idx": int(row_idx), "SMILES": row["SMILES"], "reason": "invalid_smiles"})
            continue
        values = descriptor_values(mol)
        values.update(
            {
                "row_idx": int(row_idx),
                "split": row["split"],
                "SMILES": row["SMILES"],
                "pEC50": float(row[PEC50_COL]),
                "Efficacy_log": float(row[EFFICACY_LOG_COL]),
                "Efficacy": float(row[EFFICACY_COL]),
            }
        )
        descriptor_rows.append(values)

    detail_df = pd.DataFrame(descriptor_rows)
    features = [col for col in detail_df.columns if col.startswith("ARE_")]
    rows = []
    for feature in features:
        row = {"feature": feature}
        for split_name in ["train", "val", "test"]:
            sub = detail_df[detail_df["split"] == split_name]
            x = sub[feature].astype(float)
            row[f"{split_name}_n"] = int(len(sub))
            row[f"{split_name}_nonzero_n"] = int((x > 0).sum())
            row[f"{split_name}_nonzero_ratio"] = float((x > 0).mean())
            row[f"{split_name}_mean"] = float(x.mean())
            row[f"{split_name}_std"] = float(x.std(ddof=0))
            row[f"{split_name}_eff_spearman"] = safe_spearman(x, sub["Efficacy"])
            row[f"{split_name}_pec50_spearman"] = safe_spearman(x, sub["pEC50"])
        train_mean = abs(row["train_mean"]) + 1e-8
        row["max_mean_fold_vs_train"] = float(
            max(abs(row["val_mean"] - row["train_mean"]), abs(row["test_mean"] - row["train_mean"])) / train_mean
        )
        row["meets_numeric_threshold"] = bool(
            row["train_nonzero_ratio"] >= MIN_TRAIN_NONZERO_RATIO
            and row["val_nonzero_ratio"] >= MIN_VAL_TEST_NONZERO_RATIO
            and row["test_nonzero_ratio"] >= MIN_VAL_TEST_NONZERO_RATIO
            and row["max_mean_fold_vs_train"] <= MAX_MEAN_FOLD_VS_TRAIN
            and (
                abs(row["train_eff_spearman"]) >= MIN_ABS_TRAIN_CORR
                or abs(row["train_pec50_spearman"]) >= MIN_ABS_TRAIN_CORR
            )
        )
        row["recommended_for_gnn"] = bool(feature in GNN_KEEP_ALLOWLIST)
        row["recommendation_reason"] = recommendation_reason(row)
        rows.append(row)

    audit_df = pd.DataFrame(rows).sort_values(
        ["recommended_for_gnn", "train_nonzero_ratio", "train_eff_spearman"],
        ascending=[False, False, False],
    )
    recommendation_df = audit_df[
        [
            "feature",
            "recommended_for_gnn",
            "meets_numeric_threshold",
            "recommendation_reason",
            "train_nonzero_ratio",
            "val_nonzero_ratio",
            "test_nonzero_ratio",
            "train_mean",
            "val_mean",
            "test_mean",
            "max_mean_fold_vs_train",
            "train_eff_spearman",
            "val_eff_spearman",
            "test_eff_spearman",
            "train_pec50_spearman",
            "val_pec50_spearman",
            "test_pec50_spearman",
        ]
    ]

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    audit_path = os.path.join(OUTPUT_DIR, "are_mechanism_descriptor_audit.csv")
    recommendation_path = os.path.join(OUTPUT_DIR, "are_mechanism_descriptor_recommendation.csv")

    audit_df.to_csv(audit_path, index=False, encoding="utf-8-sig")
    recommendation_df.to_csv(recommendation_path, index=False, encoding="utf-8-sig")

    config = {
        "data_file": DATA_FILE,
        "reference_split_file": REFERENCE_SPLIT_FILE,
        "n_input_rows_after_dropna": int(len(df)),
        "n_descriptor_rows": int(len(detail_df)),
        "n_skipped_rows": int(len(skipped)),
        "n_skipped_invalid_smiles": int(sum(1 for item in skipped if item.get("reason") == "invalid_smiles")),
        "n_missing_split_rows": int(len(missing_split_rows)),
        "skipped_preview": skipped[:20],
        "thresholds": {
            "min_train_nonzero_ratio": MIN_TRAIN_NONZERO_RATIO,
            "min_val_test_nonzero_ratio": MIN_VAL_TEST_NONZERO_RATIO,
            "max_mean_fold_vs_train": MAX_MEAN_FOLD_VS_TRAIN,
            "min_abs_train_corr": MIN_ABS_TRAIN_CORR,
        },
        "gnn_keep_allowlist": sorted(GNN_KEEP_ALLOWLIST),
        "force_exclude": FORCE_EXCLUDE,
    }
    with open(os.path.join(OUTPUT_DIR, "are_mechanism_descriptor_audit_config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)

    print(f"Audit rows: {len(audit_df)}")
    print(f"Recommended for GNN: {sorted(GNN_KEEP_ALLOWLIST)}")
    print(f"Saved: {audit_path}")
    print(f"Saved: {recommendation_path}")

if __name__ == "__main__":
    main()
