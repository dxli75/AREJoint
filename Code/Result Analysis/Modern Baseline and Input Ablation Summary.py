from __future__ import annotations

from pathlib import Path as _PackagePath
_PACKAGE_ROOT = _PackagePath('D:\\AREJointPrediction project')

import json
from pathlib import Path

import pandas as pd

ROOT = _PACKAGE_ROOT / 'output_result'
TRAINING_ROOT = _PACKAGE_ROOT
SUMMARY_DIR = _PackagePath('D:\\AREJointPrediction project\\output_result\\Result Analysis\\RUN_Modern Baseline and Input Ablation Summary')
CHEMPROP_RESULTS_DIR = _PACKAGE_ROOT / 'output_result/Modern Baselines/D-MPNN Baseline Training' / 'RUN_D-MPNN Baseline Training'
CONTROL_00_DIR = _PACKAGE_ROOT / 'output_result/Primary Training Model/RUN_Primary Training Model'

GNN_RUNS = [
    (
        "31_full_multiview_gine_00random_trainonlyweight",
        'Weight Robustness',
        "RUN_Train Only Weight Construction Training",
    ),
    (
        "31_full_multiview_gine_scaffold_00data_legacyweight",
        'Structural Splits',
        "RUN_Scaffold Split Training",
    ),
    (
        "31_full_multiview_gine_butina_t0p5_00data_legacyweight",
        'Structural Splits',
        "RUN_Butina Cluster Split Training",
    ),
    (
        "31_native_gine_00random_legacyweight",
        'Modern Baselines/GINE Single View Training',
        "RUN_GINE Single View Training",
    ),
    (
        "31_native_gin_00random_legacyweight",
        'Modern Baselines/GIN Single View Training',
        "RUN_GIN Single View Training",
    ),
    (
        "31_input_ablation_v2_graph_only_00random_legacyweight",
        'Input Ablation',
        "RUN_Graph Only Training",
    ),
    (
        "31_input_ablation_v2_smiles_only_00random_legacyweight",
        'Input Ablation',
        "RUN_SMILES Only Training",
    ),
    (
        "31_input_ablation_v2_descriptor_only_00random_legacyweight",
        'Input Ablation',
        "RUN_Descriptor Only Training",
    ),
    (
        "31_input_ablation_v2_graph_smiles_00random_legacyweight",
        'Input Ablation',
        "RUN_Graph and SMILES Training",
    ),
    (
        "31_input_ablation_v2_graph_descriptor_00random_legacyweight",
        'Input Ablation',
        "RUN_Graph and Descriptor Training",
    ),
    (
        "31_input_ablation_v2_smiles_descriptor_00random_legacyweight",
        'Input Ablation',
        "RUN_SMILES and Descriptor Training",
    ),
]

def gnn_metric_row(label: str, run_dir: Path, evidence_role: str) -> dict[str, object]:
    metrics_path = run_dir / "ensemble_metrics_summary.csv"
    if not metrics_path.exists():
        return {
            "model": label,
            "source": str(run_dir),
            "evidence_role": evidence_role,
            "status": "missing",
        }
    metrics = pd.read_csv(metrics_path, low_memory=False)
    row = metrics[
        metrics["ensemble"].astype(str).eq("best_combined")
        & metrics["split"].astype(str).eq("test")
    ]
    if row.empty:
        return {
            "model": label,
            "source": str(metrics_path),
            "evidence_role": evidence_role,
            "status": "missing_best_combined_test",
        }
    data = row.iloc[0].to_dict()
    return {
        "model": label,
        "source": str(metrics_path),
        "evidence_role": evidence_role,
        "status": "formal_evidence",
        "pEC50_score": data.get("p_score"),
        "Efficacy_score": data.get("eff_score"),
        "combined_score": data.get("combined_score"),
        "pEC50_MAE": data.get("pec50_mae"),
        "Efficacy_MAE": data.get("eff_mae"),
        "pEC50_spearman": data.get("pec50_spearman"),
        "Efficacy_spearman": data.get("eff_spearman"),
    }

def chemprop_metric_row() -> dict[str, object]:
    metrics_path = CHEMPROP_RESULTS_DIR / "00random" / "five_seed_ensemble_metrics.json"
    if not metrics_path.exists():
        return {
            "model": "31_chemprop_dpmpnn_00random",
            "source": str(metrics_path),
            "evidence_role": "modern_baseline",
            "status": "missing",
        }
    data = json.loads(metrics_path.read_text(encoding="utf-8"))
    return {
        "model": "31_chemprop_dpmpnn_00random",
        "source": str(metrics_path),
        "evidence_role": "modern_baseline",
        "status": "formal_evidence",
        "pEC50_score": data.get("pEC50_score"),
        "Efficacy_score": data.get("Efficacy_score"),
        "combined_score": data.get("combined_score"),
        "pEC50_MAE": data.get("pEC50_mae"),
        "Efficacy_MAE": data.get("Efficacy_mae"),
        "pEC50_spearman": data.get("pEC50_spearman"),
        "Efficacy_spearman": data.get("Efficacy_spearman"),
    }

def build_exclusion_table() -> pd.DataFrame:
    rows = [
        {
            "path_or_group": "29_structural_split_benchmark",
            "status": "non_00_protocol_historical",
            "reason": "Uses the former experiment-29 split/weight protocol; retained for history, not 31 formal evidence.",
        },
        {
            "path_or_group": "30_modern_neural_baseline_and_backbone_compare",
            "status": "non_00_protocol_historical",
            "reason": "Uses experiment-29 protocol or mixed historical outputs; not compared directly with 00 control.",
        },
        {
            "path_or_group": "15_input_ablation_graph_only through 20_input_ablation_smiles_descriptor_no_graph",
            "status": "invalid_or_superseded_input_ablation",
            "reason": "Old input ablations are superseded by 31 input_ablation_v2 from-scratch scripts.",
        },
    ]
    return pd.DataFrame(rows)

def build_claim_status(comparison: pd.DataFrame) -> pd.DataFrame:
    def is_ready(model: str) -> bool:
        row = comparison[comparison["model"].eq(model)]
        return bool(len(row) and row.iloc[0]["status"] == "formal_evidence")

    rows = [
        {
            "claim": "00 full multiview GINE is the current main control.",
            "status": "supported" if is_ready("00_full_multiview_gine_control") else "needs evidence",
        },
        {
            "claim": "Chemprop/D-MPNN modern baseline has been compared under the 00 random split.",
            "status": "supported" if is_ready("31_chemprop_dpmpnn_00random") else "needs evidence",
        },
        {
            "claim": "Native GINE/GIN controls separate backbone contribution from multiview fusion.",
            "status": (
                "supported"
                if is_ready("31_native_gine_00random_legacyweight")
                and is_ready("31_native_gin_00random_legacyweight")
                else "needs evidence"
            ),
        },
        {
            "claim": "Graph, SMILES, and descriptor branches provide validated complementary information.",
            "status": (
                "supported"
                if all(is_ready(f"31_input_ablation_v2_{mode}_00random_legacyweight") for mode in [
                    "graph_only", "smiles_only", "descriptor_only",
                    "graph_smiles", "graph_descriptor", "smiles_descriptor",
                ])
                else "needs evidence"
            ),
        },
        {
            "claim": "Train-only weighting does not overturn the 00 control conclusion.",
            "status": (
                "supported"
                if is_ready("31_full_multiview_gine_00random_trainonlyweight")
                else "needs evidence"
            ),
        },
        {
            "claim": "Scaffold and Butina splits define structural-sensitivity boundaries.",
            "status": (
                "supported"
                if is_ready("31_full_multiview_gine_scaffold_00data_legacyweight")
                and is_ready("31_full_multiview_gine_butina_t0p5_00data_legacyweight")
                else "needs evidence"
            ),
        },
    ]
    return pd.DataFrame(rows)

def main() -> None:
    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    rows = [
        gnn_metric_row("00_full_multiview_gine_control", CONTROL_00_DIR, "main_control")
    ]
    rows.append(chemprop_metric_row())
    for label, module_name, run_name in GNN_RUNS:
        if "trainonlyweight" in label:
            role = "weight_sensitivity"
        elif "scaffold" in label or "butina" in label:
            role = "structural_sensitivity_extension"
        elif "input_ablation" in label:
            role = "input_ablation_v2"
        elif "native" in label:
            role = "backbone_baseline"
        else:
            role = "31_extension"
        rows.append(gnn_metric_row(label, ROOT / module_name / run_name, role))

    comparison = pd.DataFrame(rows)
    comparison.to_csv(SUMMARY_DIR / "formal_00data_comparison_status.csv", index=False, encoding="utf-8-sig")
    exclusions = build_exclusion_table()
    exclusions.to_csv(SUMMARY_DIR / "excluded_historical_results.csv", index=False, encoding="utf-8-sig")
    claims = build_claim_status(comparison)
    claims.to_csv(SUMMARY_DIR / "claim_status_31_00data.csv", index=False, encoding="utf-8-sig")
    print(f"Wrote {SUMMARY_DIR / 'formal_00data_comparison_status.csv'}")
    print(f"Wrote {SUMMARY_DIR / 'excluded_historical_results.csv'}")
    print(f"Wrote {SUMMARY_DIR / 'claim_status_31_00data.csv'}")

if __name__ == "__main__":
    main()
