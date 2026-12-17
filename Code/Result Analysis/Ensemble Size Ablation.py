from pathlib import Path as _PackagePath
_PACKAGE_ROOT = _PackagePath('D:\\AREJointPrediction project')

from pathlib import Path
from itertools import combinations
import re
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error

ROOT = _PACKAGE_ROOT / 'output_result'
DEFAULT_RUNS = [_PACKAGE_ROOT / 'output_result/Primary Training Model/RUN_Primary Training Model']
SAVE_DIR = _PackagePath('D:\\AREJointPrediction project\\output_result\\Result Analysis\\RUN_Ensemble Size Ablation')
CHECKPOINTS = ["best_combined", "best_eff_guarded", "best_eff_raw", "best_pec50"]

def safe_spearman(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if len(a) < 2 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return 0.0
    value = spearmanr(a, b)[0]
    return float(value) if np.isfinite(value) else 0.0

def concordance_correlation_coefficient(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if len(y_true) < 2 or np.std(y_true) < 1e-12 or np.std(y_pred) < 1e-12:
        return 0.0
    rho = np.corrcoef(y_true, y_pred)[0, 1]
    denominator = np.var(y_true) + np.var(y_pred) + (np.mean(y_true) - np.mean(y_pred)) ** 2
    if denominator < 1e-12 or not np.isfinite(rho):
        return 0.0
    return float(2.0 * rho * np.std(y_true) * np.std(y_pred) / denominator)

def metrics_from_prediction(df, p_col, e_col):
    p_true = df["pEC50"].astype(float).values
    e_true = df["Efficacy_average"].astype(float).values
    p_pred = df[p_col].astype(float).values
    e_pred = np.maximum(df[e_col].astype(float).values, 0.0)
    p_spear = safe_spearman(p_true, p_pred)
    p_ccc = concordance_correlation_coefficient(p_true, p_pred)
    e_spear = safe_spearman(e_true, e_pred)
    e_ccc = concordance_correlation_coefficient(e_true, e_pred)
    p_score = 0.5 * p_spear + 0.5 * p_ccc
    eff_score = 0.6 * e_spear + 0.4 * e_ccc
    return {
        "n": int(len(df)),
        "pec50_mae": float(mean_absolute_error(p_true, p_pred)),
        "pec50_rmse": float(np.sqrt(mean_squared_error(p_true, p_pred))),
        "pec50_spearman": p_spear,
        "pec50_ccc": p_ccc,
        "eff_mae": float(mean_absolute_error(e_true, e_pred)),
        "eff_rmse": float(np.sqrt(mean_squared_error(e_true, e_pred))),
        "eff_spearman": e_spear,
        "eff_ccc": e_ccc,
        "p_score": p_score,
        "eff_score": eff_score,
        "combined_score": 0.5 * p_score + 0.5 * eff_score,
    }

def top20_metrics(df, pred_col):
    n = len(df)
    top_k = int(np.ceil(n * 0.20))
    if top_k <= 0:
        return {"top20_k": 0, "top20_hit_n": 0, "top20_recall": np.nan, "top20_precision": np.nan}
    true_idx = set(df.sort_values("Efficacy_average", ascending=False).head(top_k).index)
    pred_idx = set(df.sort_values(pred_col, ascending=False).head(top_k).index)
    hit_n = len(true_idx & pred_idx)
    return {"top20_k": top_k, "top20_hit_n": hit_n, "top20_recall": hit_n / top_k, "top20_precision": hit_n / top_k}

def process_run(run_dir):
    pred_path = run_dir / "ensemble_predictions_by_split.csv"
    if not pred_path.exists():
        return [], [{"source_run": run_dir.name, "missing": str(pred_path)}]
    df = pd.read_csv(pred_path)
    rows = []
    missing = []
    for checkpoint in CHECKPOINTS:
        p_cols = sorted([c for c in df.columns if re.match(rf"pred_pEC50_seed\d+_{checkpoint}$", c)])
        e_cols = sorted([c for c in df.columns if re.match(rf"pred_Efficacy_seed\d+_{checkpoint}$", c)])
        if not p_cols or len(p_cols) != len(e_cols):
            missing.append({"source_run": run_dir.name, "checkpoint": checkpoint, "missing": "seed prediction columns"})
            continue
        if "ensemble" in df.columns:
            checkpoint_df = df[df["ensemble"].astype(str).eq(checkpoint)].copy()
        else:
            checkpoint_df = df.copy()
        if len(checkpoint_df) == 0:
            missing.append({"source_run": run_dir.name, "checkpoint": checkpoint, "missing": f"no ensemble rows for {checkpoint}"})
            continue
        required_cols = ["pEC50", "Efficacy_average", "split"] + p_cols + e_cols
        before_drop = len(checkpoint_df)
        checkpoint_df = checkpoint_df.dropna(subset=required_cols).copy()
        dropped = before_drop - len(checkpoint_df)
        if dropped > 0:
            missing.append({
                "source_run": run_dir.name,
                "checkpoint": checkpoint,
                "missing": f"dropped {dropped} rows with NaN in truth/prediction columns",
            })
        if len(checkpoint_df) == 0:
            missing.append({"source_run": run_dir.name, "checkpoint": checkpoint, "missing": "all rows dropped after NaN filtering"})
            continue
        seeds = [re.search(r"seed(\d+)_", c).group(1) for c in p_cols]
        for k in range(1, len(p_cols) + 1):
            for combo in combinations(range(len(p_cols)), k):
                work = checkpoint_df.copy()
                work["tmp_pred_p"] = work[[p_cols[i] for i in combo]].mean(axis=1)
                work["tmp_pred_e"] = work[[e_cols[i] for i in combo]].mean(axis=1)
                work["tmp_pred_p_std"] = work[[p_cols[i] for i in combo]].std(axis=1).fillna(0.0)
                work["tmp_pred_e_std"] = work[[e_cols[i] for i in combo]].std(axis=1).fillna(0.0)
                seed_combo = ";".join([seeds[i] for i in combo])
                for split, group in work.groupby("split"):
                    if split not in {"val", "test"}:
                        continue
                    metric_row = metrics_from_prediction(group, "tmp_pred_p", "tmp_pred_e")
                    top_row = top20_metrics(group.copy(), "tmp_pred_e")
                    rows.append({
                        "source_run": run_dir.name,
                        "checkpoint": checkpoint,
                        "ensemble_size": k,
                        "seed_combo": seed_combo,
                        "split": split,
                        **metric_row,
                        **top_row,
                    })
    return rows, missing

def main():
    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    all_rows = []
    all_missing = []
    for run_dir in DEFAULT_RUNS:
        rows, missing = process_run(run_dir)
        all_rows.extend(rows)
        all_missing.extend(missing)
    detail = pd.DataFrame(all_rows)
    detail.to_csv(SAVE_DIR / "ensemble_size_ablation_detail.csv", index=False, encoding="utf-8-sig")
    if len(detail):
        summary = detail.groupby(["source_run", "checkpoint", "ensemble_size", "split"]).agg(
            combined_mean=("combined_score", "mean"),
            combined_std=("combined_score", "std"),
            combined_min=("combined_score", "min"),
            combined_max=("combined_score", "max"),
            eff_spearman_mean=("eff_spearman", "mean"),
            eff_ccc_mean=("eff_ccc", "mean"),
            pec50_spearman_mean=("pec50_spearman", "mean"),
            pec50_ccc_mean=("pec50_ccc", "mean"),
            top20_recall_mean=("top20_recall", "mean"),
            n_combinations=("combined_score", "count"),
        ).reset_index()
        summary.to_csv(SAVE_DIR / "ensemble_size_ablation_summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(all_missing).to_csv(SAVE_DIR / "ensemble_size_ablation_missing_inputs.csv", index=False, encoding="utf-8-sig")
    print(f"Saved ensemble-size ablation to {SAVE_DIR}")

if __name__ == "__main__":
    main()
