from pathlib import Path as _PackagePath
_PACKAGE_ROOT = _PackagePath('D:\\AREJointPrediction project')

from pathlib import Path

import numpy as np
import pandas as pd

SIM_ROOT = _PACKAGE_ROOT / 'output_result'
OUTPUT_DIR = _PackagePath('D:\\AREJointPrediction project\\output_result\\Result Analysis\\RUN_Ablation Comparison Summary')
CONTROL_FOLDER = "00_control_improve3_simulation_current"
CONTROL_RUN = 'RUN_Primary Training Model'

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
    ("00_control_improve3_simulation_current", 'RUN_Primary Training Model', "control"),
    ("01_loss_eff_priority_0p4_0p6", "RUN_Efficacy Priority Training", "loss_weight"),
    ("02_score_spearman_priority_e0p7_0p3", "RUN_Ranking Score Priority Training", "score_weight"),
    ("03_rankloss_gap0p35", "RUN_Ranking Margin Ablation", "ranking_gap"),
    ("04_rankloss_weight_sweep_0p05", "RUN_Ranking Loss Weight Ablation", "ranking_weight"),
    ("05_tail_weight_on_q90_1p35", "RUN_Moderate High Efficacy Weighting", "tail_weight"),
    ("06_tail_weight_aggressive_q90_1p5", "RUN_Strong High Efficacy Weighting", "tail_weight"),
    ("07_feature_diet_mechanism_core", "RUN_Mechanism Core Descriptor Training", "feature_diet"),
    ("08_feature_diet_supervised_stable_k64", "RUN_Stable Feature Selection Training", "feature_diet"),
    ("10_are_descriptor_slim_train", "RUN_Slim ARE Descriptor Training", "descriptor_slim"),
    ("12_topcontrast_sampler_ablation_not_priority", "RUN_High Low Efficacy Contrast Sampling", "mixed_topcontrast_sampler"),
]

METRIC_COLUMNS = [
    "combined_score", "p_score", "eff_score",
    "pec50_spear", "pec50_ccc", "eff_spear", "eff_ccc",
    "pec50_mae", "eff_mae",
]

def safe_mean(series):
    values = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    return float(values.mean()) if len(values) else np.nan

def read_ensemble_summary(folder, run_name):
    path = _RESULT_ROOTS[folder] / run_name / "ensemble_metrics_summary.csv"
    if not path.exists():
        return None, str(path)
    df = pd.read_csv(path)
    df["source_file"] = str(path)
    return df, str(path)

def collect_rows():
    rows = []
    missing = []
    for folder, run_name, factor in EXPERIMENTS:
        df, path = read_ensemble_summary(folder, run_name)
        if df is None:
            missing.append({"folder": folder, "run_name": run_name, "missing_file": path})
            continue
        for _, row in df.iterrows():
            out = {
                "folder": folder,
                "run_name": run_name,
                "factor": factor,
                "is_single_factor_ablation": factor not in {"control", "mixed_topcontrast_sampler"},
                "split": row.get("split", ""),
                "ensemble": row.get("ensemble", ""),
                "source_file": row.get("source_file", path),
            }
            for col in METRIC_COLUMNS:
                if col in row:
                    out[col] = row[col]
            rows.append(out)
    return pd.DataFrame(rows), pd.DataFrame(missing)

def add_control_deltas(df):
    if df.empty:
        return df
    control = df[df["folder"] == CONTROL_FOLDER].copy()
    if control.empty:
        return df
    key_cols = ["split", "ensemble"]
    control = control[key_cols + [col for col in METRIC_COLUMNS if col in control.columns]]
    control = control.rename(columns={col: f"control_{col}" for col in METRIC_COLUMNS if col in control.columns})
    merged = df.merge(control, on=key_cols, how="left")
    for col in METRIC_COLUMNS:
        ccol = f"control_{col}"
        if col in merged.columns and ccol in merged.columns:
            merged[f"delta_vs_control_{col}"] = pd.to_numeric(merged[col], errors="coerce") - pd.to_numeric(merged[ccol], errors="coerce")
    return merged

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    raw_df, missing_df = collect_rows()
    delta_df = add_control_deltas(raw_df)
    raw_path = OUTPUT_DIR / "simulation_ablation_metrics_collected.csv"
    delta_path = OUTPUT_DIR / "simulation_ablation_delta_vs_control.csv"
    missing_path = OUTPUT_DIR / "simulation_ablation_missing_runs.csv"
    delta_df.to_csv(delta_path, index=False)
    raw_df.to_csv(raw_path, index=False)
    missing_df.to_csv(missing_path, index=False)

    summary_rows = []
    if not delta_df.empty:
        for (folder, run_name, factor), group in delta_df.groupby(["folder", "run_name", "factor"], dropna=False):
            row = {"folder": folder, "run_name": run_name, "factor": factor}
            for col in [c for c in delta_df.columns if c.startswith("delta_vs_control_")]:
                row[f"{col}_mean"] = safe_mean(group[col])
            summary_rows.append(row)
    pd.DataFrame(summary_rows).to_csv(OUTPUT_DIR / "simulation_ablation_delta_summary.csv", index=False)
    print(f"Saved ablation summary to: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
