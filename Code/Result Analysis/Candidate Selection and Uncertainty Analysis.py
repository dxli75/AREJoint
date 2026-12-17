from pathlib import Path as _PackagePath
_PACKAGE_ROOT = _PackagePath('D:\\AREJointPrediction project')

from pathlib import Path
import math

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

SIM_ROOT = _PACKAGE_ROOT / 'output_result'
OUTPUT_DIR = _PackagePath('D:\\AREJointPrediction project\\output_result\\Result Analysis\\RUN_Candidate Selection and Uncertainty Analysis')
DATA_FILE = _PackagePath('D:\\AREJointPrediction project\\data\\ARE_curated_data.csv')

_RESULT_ROOTS = {
'00_control_improve3_simulation_current': _PACKAGE_ROOT / 'output_result/Primary Training Model',
'01_loss_eff_priority_0p4_0p6': _PACKAGE_ROOT / 'output_result/Loss and Sampling Ablation',
'02_score_spearman_priority_e0p7_0p3': _PACKAGE_ROOT / 'output_result/Loss and Sampling Ablation',
'03_rankloss_gap0p35': _PACKAGE_ROOT / 'output_result/Loss and Sampling Ablation',
'04_rankloss_weight_sweep_0p05': _PACKAGE_ROOT / 'output_result/Loss and Sampling Ablation',
'05_tail_weight_on_q90_1p35': _PACKAGE_ROOT / 'output_result/Loss and Sampling Ablation',
'06_tail_weight_aggressive_q90_1p5': _PACKAGE_ROOT / 'output_result/Loss and Sampling Ablation',
'07_feature_diet_mechanism_core': _PACKAGE_ROOT / 'output_result/Descriptor Ablation',
'08_feature_diet_supervised_stable_k64': _PACKAGE_ROOT / 'output_result/Descriptor Ablation',
'09_are_descriptor_slim_audit': _PACKAGE_ROOT / 'output_result/Descriptor Ablation',
'10_are_descriptor_slim_train': _PACKAGE_ROOT / 'output_result/Descriptor Ablation',
'11_tabular_baseline_compare': _PACKAGE_ROOT / 'output_result/Traditional Baselines',
'12_topcontrast_sampler_ablation_not_priority': _PACKAGE_ROOT / 'output_result/Loss and Sampling Ablation',
'13_strict_ablation_matrix_summary': _PACKAGE_ROOT / 'output_result/Result Analysis',
'14_ensemble_test_diagnostic': _PACKAGE_ROOT / 'output_result/Result Analysis',
'21_task_ablation_pec50_single_task': _PACKAGE_ROOT / 'output_result/Task and Quality Ablation',
'22_task_ablation_efficacy_single_task': _PACKAGE_ROOT / 'output_result/Task and Quality Ablation',
'23_task_multitask_vs_single_task_summary': _PACKAGE_ROOT / 'output_result/Result Analysis',
'24_sample_weight_ablation_off': _PACKAGE_ROOT / 'output_result/Task and Quality Ablation',
'25_sample_weight_mapping_shuffle_sanity': _PACKAGE_ROOT / 'output_result/Task and Quality Ablation',
'26_label_permutation_train_sanity': _PACKAGE_ROOT / 'output_result/Task and Quality Ablation',
'27_split_feature_leakage_audit': _PACKAGE_ROOT / 'output_result/Result Analysis',
'28_ensemble_size_ablation': _PACKAGE_ROOT / 'output_result/Result Analysis',
}

EXPERIMENTS = [
    ("00_control_improve3_simulation_current", 'RUN_Primary Training Model'),
    ("01_loss_eff_priority_0p4_0p6", "RUN_Efficacy Priority Training"),
    ("02_score_spearman_priority_e0p7_0p3", "RUN_Ranking Score Priority Training"),
    ("03_rankloss_gap0p35", "RUN_Ranking Margin Ablation"),
    ("04_rankloss_weight_sweep_0p05", "RUN_Ranking Loss Weight Ablation"),
    ("05_tail_weight_on_q90_1p35", "RUN_Moderate High Efficacy Weighting"),
    ("06_tail_weight_aggressive_q90_1p5", "RUN_Strong High Efficacy Weighting"),
    ("07_feature_diet_mechanism_core", "RUN_Mechanism Core Descriptor Training"),
    ("08_feature_diet_supervised_stable_k64", "RUN_Stable Feature Selection Training"),
    ("10_are_descriptor_slim_train", "RUN_Slim ARE Descriptor Training"),
    ("12_topcontrast_sampler_ablation_not_priority", "RUN_High Low Efficacy Contrast Sampling"),
]

QUALITY_COLS = [
    "quality_flag", "sample_weight", "n_aids", "n_values", "n_source_rows",
    "cross_aid_consistency", "cross_aid_Efficacy_log_range", "cross_aid_pEC50_range",
]

def safe_spearman(x, y):
    x = pd.to_numeric(pd.Series(x), errors="coerce")
    y = pd.to_numeric(pd.Series(y), errors="coerce")
    mask = x.notna() & y.notna()
    if mask.sum() < 3 or x[mask].std() < 1e-12 or y[mask].std() < 1e-12:
        return np.nan
    value = spearmanr(x[mask], y[mask]).correlation
    return float(value) if np.isfinite(value) else np.nan

def rmse(values):
    values = pd.to_numeric(pd.Series(values), errors="coerce").dropna()
    if len(values) == 0:
        return np.nan
    return float(np.sqrt(np.mean(np.square(values))))

def add_quality_metadata(pred_df):
    if not DATA_FILE.exists():
        return pred_df
    meta = pd.read_csv(DATA_FILE)
    meta = meta[["SMILES", "pEC50_median", "Efficacy_median"] + [c for c in QUALITY_COLS if c in meta.columns]].copy()
    meta["_merge_key"] = (
        meta["SMILES"].astype(str) + "|" +
        pd.to_numeric(meta["pEC50_median"], errors="coerce").round(5).astype(str) + "|" +
        pd.to_numeric(meta["Efficacy_median"], errors="coerce").round(5).astype(str)
    )
    out = pred_df.copy()
    out["_merge_key"] = (
        out["SMILES"].astype(str) + "|" +
        pd.to_numeric(out["pEC50"], errors="coerce").round(5).astype(str) + "|" +
        pd.to_numeric(out["Efficacy_average"], errors="coerce").round(5).astype(str)
    )
    merged = out.merge(meta.drop_duplicates("_merge_key"), on="_merge_key", how="left", suffixes=("", "_meta"))
    return merged.drop(columns=["_merge_key"], errors="ignore")

def add_bins(df):
    out = df.copy()
    for col, new_col in [
        ("n_aids", "n_aids_bin"),
        ("cross_aid_Efficacy_log_range", "cross_aid_eff_range_bin"),
        ("cross_aid_pEC50_range", "cross_aid_pec50_range_bin"),
        ("pred_Efficacy_std", "pred_eff_std_bin"),
        ("pred_pEC50_std", "pred_pec50_std_bin"),
    ]:
        if col not in out.columns:
            continue
        values = pd.to_numeric(out[col], errors="coerce")
        if col == "n_aids":
            out[new_col] = np.select(
                [values <= 1, values == 2, values >= 3],
                ["n_aids_1", "n_aids_2", "n_aids_3plus"],
                default="missing",
            )
        else:
            try:
                out[new_col] = pd.qcut(values.rank(method="first"), q=4, labels=["q1_low", "q2", "q3", "q4_high"])
            except Exception:
                out[new_col] = "not_binned"
    return out

def add_top20_flags(group):
    out = group.copy()
    k = int(math.ceil(len(out) * 0.20))
    out["top20_k"] = k
    out["true_eff_rank_in_test"] = out["Efficacy_average"].rank(method="first", ascending=False)
    out["pred_eff_rank_in_test"] = out["pred_Efficacy_mean"].rank(method="first", ascending=False)
    out["true_top20_flag"] = (out["true_eff_rank_in_test"] <= k).astype(int)
    out["pred_top20_flag"] = (out["pred_eff_rank_in_test"] <= k).astype(int)
    out["top20_hit_flag"] = ((out["true_top20_flag"] == 1) & (out["pred_top20_flag"] == 1)).astype(int)
    return out

def summarize_group(df, group_name, group_value):
    true_top20_n = int(df["true_top20_flag"].sum()) if "true_top20_flag" in df.columns else 0
    pred_top20_n = int(df["pred_top20_flag"].sum()) if "pred_top20_flag" in df.columns else 0
    hit_n = int(df["top20_hit_flag"].sum()) if "top20_hit_flag" in df.columns else 0
    p_err = pd.to_numeric(df["pred_pEC50_mean"], errors="coerce") - pd.to_numeric(df["pEC50"], errors="coerce")
    e_err = pd.to_numeric(df["pred_Efficacy_mean"], errors="coerce") - pd.to_numeric(df["Efficacy_average"], errors="coerce")
    return {
        "group_name": group_name,
        "group_value": group_value,
        "n": int(len(df)),
        "true_top20_n": true_top20_n,
        "pred_top20_n": pred_top20_n,
        "top20_hit_n": hit_n,
        "recall_at_20pct": hit_n / true_top20_n if true_top20_n else np.nan,
        "precision_at_20pct": hit_n / pred_top20_n if pred_top20_n else np.nan,
        "pec50_mae": float(np.nanmean(np.abs(p_err))) if len(df) else np.nan,
        "pec50_rmse": rmse(p_err),
        "eff_mae": float(np.nanmean(np.abs(e_err))) if len(df) else np.nan,
        "eff_rmse": rmse(e_err),
        "pec50_std_abs_error_spearman": safe_spearman(df.get("pred_pEC50_std", []), np.abs(p_err)),
        "eff_std_abs_error_spearman": safe_spearman(df.get("pred_Efficacy_std", []), np.abs(e_err)),
    }

def process_one(folder, run_name):
    path = _RESULT_ROOTS[folder] / run_name / "ensemble_predictions_by_split.csv"
    if not path.exists():
        return None, [{"folder": folder, "run_name": run_name, "missing_file": str(path)}]
    df = pd.read_csv(path)
    df = df[df["split"].astype(str).str.lower() == "test"].copy()
    if df.empty:
        return None, [{"folder": folder, "run_name": run_name, "missing_file": f"{path} has no test rows"}]
    df["folder"] = folder
    df["run_name"] = run_name
    df = add_quality_metadata(df)
    df = add_bins(df)
    df = pd.concat(
        [add_top20_flags(group.copy()) for _, group in df.groupby("ensemble", dropna=False)],
        ignore_index=True,
    )
    df["pec50_abs_error"] = np.abs(pd.to_numeric(df["pred_pEC50_mean"], errors="coerce") - pd.to_numeric(df["pEC50"], errors="coerce"))
    df["eff_abs_error"] = np.abs(pd.to_numeric(df["pred_Efficacy_mean"], errors="coerce") - pd.to_numeric(df["Efficacy_average"], errors="coerce"))
    return df, []

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    detail_frames = []
    missing = []
    for folder, run_name in EXPERIMENTS:
        df, miss = process_one(folder, run_name)
        missing.extend(miss)
        if df is not None:
            detail_frames.append(df)
    detail = pd.concat(detail_frames, ignore_index=True) if detail_frames else pd.DataFrame()
    detail_path = OUTPUT_DIR / "ensemble_test_diagnostics_by_molecule.csv"
    summary_path = OUTPUT_DIR / "ensemble_test_diagnostics_summary.csv"
    bins_path = OUTPUT_DIR / "ensemble_uncertainty_error_bins.csv"
    missing_path = OUTPUT_DIR / "ensemble_test_diagnostics_missing_runs.csv"
    detail.to_csv(detail_path, index=False)
    pd.DataFrame(missing).to_csv(missing_path, index=False)

    summary_rows = []
    bin_rows = []
    if not detail.empty:
        for keys, group in detail.groupby(["folder", "run_name", "ensemble"], dropna=False):
            base = {"folder": keys[0], "run_name": keys[1], "ensemble": keys[2]}
            row = base.copy()
            row.update(summarize_group(group, "overall", "overall"))
            summary_rows.append(row)
            for group_col in ["quality_flag", "n_aids_bin", "cross_aid_eff_range_bin", "cross_aid_pec50_range_bin"]:
                if group_col in group.columns:
                    for value, sub in group.groupby(group_col, dropna=False, observed=False):
                        row = base.copy()
                        row.update(summarize_group(sub, group_col, value))
                        summary_rows.append(row)
            for group_col in ["pred_eff_std_bin", "pred_pec50_std_bin"]:
                if group_col in group.columns:
                    for value, sub in group.groupby(group_col, dropna=False, observed=False):
                        row = base.copy()
                        row.update(summarize_group(sub, group_col, value))
                        bin_rows.append(row)
    pd.DataFrame(summary_rows).to_csv(summary_path, index=False)
    pd.DataFrame(bin_rows).to_csv(bins_path, index=False)
    print(f"Saved ensemble test diagnostics to: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
