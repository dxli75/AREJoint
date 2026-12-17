from pathlib import Path as _PackagePath
_PACKAGE_ROOT = _PackagePath('D:\\AREJointPrediction project')

from pathlib import Path
import json
import pandas as pd

ROOT = _PACKAGE_ROOT / 'output_result'
SAVE_DIR = _PackagePath('D:\\AREJointPrediction project\\output_result\\Result Analysis\\RUN_Single Task and Multitask Summary')
EXPERIMENTS = [('multi_task_control',_PACKAGE_ROOT / 'output_result/Primary Training Model/RUN_Primary Training Model','multi-task'),('pec50_single_task',_PACKAGE_ROOT / 'output_result/Task and Quality Ablation/RUN_pEC50 Single Task Training','pEC50 only'),('efficacy_single_task',_PACKAGE_ROOT / 'output_result/Task and Quality Ablation/RUN_Efficacy Single Task Training','Efficacy only')]

def read_csv_if_exists(path):
    return pd.read_csv(path) if path.exists() else None

def default_primary_metric_note(interpretation):
    if interpretation == "pEC50 only":
        return "use pEC50 primary score; combined_score is the pEC50 single-task selection metric"
    if interpretation == "Efficacy only":
        return "use Efficacy primary score; combined_score is the Efficacy single-task selection metric"
    return "use multi-task combined score and both task metrics"

def first_existing_value(df, column, default=None):
    if column not in df.columns or df.empty:
        return default
    values = df[column].dropna().astype(str).unique().tolist()
    return values[0] if values else default

def main():
    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    grad_rows = []
    missing = []
    for name, run_dir, interpretation in EXPERIMENTS:
        ens_path = run_dir / "ensemble_metrics_summary.csv"
        ens = read_csv_if_exists(ens_path)
        if ens is None:
            missing.append(str(ens_path))
        else:
            for _, r in ens.iterrows():
                if str(r.get("split")) not in {"val", "test"}:
                    continue
                item = r.to_dict()
                item.update({
                    "experiment": name,
                    "task_interpretation": interpretation,
                    "result_type": "ensemble_checkpoint",
                    "source_run_dir": str(run_dir),
                    "task_mode": item.get("task_mode", first_existing_value(ens, "task_mode", "")),
                    "selection_metric": item.get("selection_metric", first_existing_value(ens, "selection_metric", "")),
                    "primary_metric_note": default_primary_metric_note(interpretation),
                })
                rows.append(item)
        ms_path = run_dir / "multi_seed_summary.csv"
        ms = read_csv_if_exists(ms_path)
        if ms is None:
            missing.append(str(ms_path))
        else:
            for split in ["val", "test"]:
                for metric in [
                    f"{split}_combined", f"{split}_pec50_spearman", f"{split}_pec50_ccc", f"{split}_pec50_mae",
                    f"{split}_eff_spearman", f"{split}_eff_ccc", f"{split}_eff_mae",
                ]:
                    if metric in ms.columns:
                        rows.append({
                            "experiment": name,
                            "task_interpretation": interpretation,
                            "result_type": "multi_seed_mean_std",
                            "split": split,
                            "metric": metric,
                            "mean": float(ms[metric].mean()),
                            "std": float(ms[metric].std(ddof=0)),
                            "n_seeds": int(len(ms)),
                            "source_run_dir": str(run_dir),
                            "task_mode": first_existing_value(ms, "task_mode", ""),
                            "selection_metric": first_existing_value(ms, "selection_metric", ""),
                            "primary_metric_note": default_primary_metric_note(interpretation),
                        })
        for gd in run_dir.glob("**/gradient_diagnostics.csv"):
            try:
                gdf = pd.read_csv(gd)
            except Exception:
                continue
            if len(gdf) and "cosine_mean" in gdf.columns:
                grad_rows.append({
                    "experiment": name,
                    "gradient_file": str(gd),
                    "n_rows": int(len(gdf)),
                    "cosine_mean": float(gdf["cosine_mean"].mean()),
                    "cosine_median": float(gdf["cosine_median"].median()) if "cosine_median" in gdf.columns else None,
                    "negative_fraction_mean": float(gdf["negative_fraction"].mean()) if "negative_fraction" in gdf.columns else None,
                })
    pd.DataFrame(rows).to_csv(SAVE_DIR / "task_ablation_summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(grad_rows).to_csv(SAVE_DIR / "task_ablation_gradient_diagnostics_summary.csv", index=False, encoding="utf-8-sig")
    (SAVE_DIR / "task_ablation_missing_inputs.json").write_text(json.dumps({"missing": missing}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved to {SAVE_DIR}")
    if missing:
        print("Missing upstream files:")
        for m in missing:
            print(" -", m)

if __name__ == "__main__":
    main()
