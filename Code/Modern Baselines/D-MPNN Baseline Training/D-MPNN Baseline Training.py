from __future__ import annotations

from pathlib import Path as _PackagePath
_PACKAGE_ROOT = _PackagePath('D:\\AREJointPrediction project')

import argparse
import hashlib
import itertools
import json
import os
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent
RUN_NAME = 'RUN_D-MPNN Baseline Training'
RESULT_ROOT = _PackagePath('D:\\AREJointPrediction project\\output_result\\Modern Baselines\\D-MPNN Baseline Training') / RUN_NAME
INPUT_ROOT = RESULT_ROOT / 'chemprop_inputs'
SOURCE_DATA_DIR = _PackagePath('D:\\AREJointPrediction project\\data')
DERIVED_INPUT_ROOT = RESULT_ROOT / "derived_inputs"
SPLIT_ROOT = DERIVED_INPUT_ROOT
CANONICAL_DATA_FILE = _PackagePath('D:\\AREJointPrediction project\\data\\ARE_curated_data.csv')
SOURCE_SPLIT_FILE = _PackagePath('D:\\AREJointPrediction project\\data\\fixed_split.csv')
DEFAULT_CHEMPROP = Path(shutil.which("chemprop") or "chemprop")
SCHEMES = ["00random"]
DEPTHS = [3, 4]
HIDDEN_DIMS = [300, 600]
DROPOUTS = [0.0, 0.2]
TRAINING_SEEDS = [42, 98, 236, 1196, 3407]
EXPECTED_SPLIT_COUNTS = {"train": 2082, "val": 260, "test": 261}
CPU_THREADS = 4

def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def safe_reset_scheme_directory(path: Path, parent: Path) -> None:
    target = path.resolve()
    expected_parent = parent.resolve()
    if target.parent != expected_parent or target.name not in SCHEMES:
        raise RuntimeError(f"Refusing to clear unexpected directory: {target}")
    if target.exists():
        print(f"Removing previous directory: {target}")
        shutil.rmtree(target)

def label_summary(frame: pd.DataFrame) -> dict[str, dict[str, float | int]]:
    summary: dict[str, dict[str, float | int]] = {}
    for column in ["pEC50_median", "Efficacy_log_median", "Efficacy_median"]:
        values = pd.to_numeric(frame[column], errors="raise")
        summary[column] = {
            "n": int(values.notna().sum()),
            "min": float(values.min()),
            "max": float(values.max()),
            "mean": float(values.mean()),
        }
    return summary

def audit_against_canonical(source: pd.DataFrame) -> dict[str, int]:
    if not CANONICAL_DATA_FILE.exists():
        raise FileNotFoundError(f"00 simulation2 source is missing: {CANONICAL_DATA_FILE}")
    canonical = pd.read_csv(CANONICAL_DATA_FILE, low_memory=False).copy()
    canonical["source_row_index"] = range(len(canonical))
    required = {"source_row_index", "SMILES", "pEC50_median", "Efficacy_log_median"}
    missing = sorted(required.difference(canonical.columns))
    if missing:
        raise ValueError(f"00 simulation2 source is missing columns: {missing}")
    paired = source[list(required)].merge(
        canonical[list(required)],
        on="source_row_index",
        how="left",
        suffixes=("_split", "_canonical"),
        validate="one_to_one",
    )
    audit = {
        "n_rows": int(len(paired)),
        "smiles_mismatch": int(
            paired["SMILES_split"].astype(str).ne(paired["SMILES_canonical"].astype(str)).sum()
        ),
        "pEC50_mismatch": int(
            (~np.isclose(
                paired["pEC50_median_split"].to_numpy(float),
                paired["pEC50_median_canonical"].to_numpy(float),
                atol=1e-6,
                rtol=0.0,
            )).sum()
        ),
        "Efficacy_log_mismatch": int(
            (~np.isclose(
                paired["Efficacy_log_median_split"].to_numpy(float),
                paired["Efficacy_log_median_canonical"].to_numpy(float),
                atol=1e-6,
                rtol=0.0,
            )).sum()
        ),
    }
    mismatch_keys = ["smiles_mismatch", "pEC50_mismatch", "Efficacy_log_mismatch"]
    if any(audit[key] for key in mismatch_keys):
        raise ValueError(f"Split does not match 00 simulation2 data: {audit}")
    return audit

def ensure_chemprop_derived_input() -> Path:
    DERIVED_INPUT_ROOT.mkdir(parents=True, exist_ok=True)
    if not CANONICAL_DATA_FILE.exists():
        raise FileNotFoundError(f"Missing shared source data: {CANONICAL_DATA_FILE}")
    if not SOURCE_SPLIT_FILE.exists():
        raise FileNotFoundError(f"Missing shared 00 split file: {SOURCE_SPLIT_FILE}")
    source = pd.read_csv(CANONICAL_DATA_FILE, low_memory=False).copy()
    source["source_row_index"] = range(len(source))
    split = pd.read_csv(SOURCE_SPLIT_FILE, low_memory=False)[["SMILES", "split"]].copy()
    if split["SMILES"].duplicated().any():
        raise RuntimeError("Shared 00 split contains duplicated SMILES.")
    derived = source.merge(split, on="SMILES", how="inner", validate="one_to_one")
    if len(derived) != sum(EXPECTED_SPLIT_COUNTS.values()):
        raise RuntimeError(f"Expected 2603 rows after source/split merge, found {len(derived)}")
    counts = {
        str(name): int(count)
        for name, count in derived["split"].astype(str).str.lower().value_counts().to_dict().items()
    }
    if counts != EXPECTED_SPLIT_COUNTS:
        raise RuntimeError(f"Unexpected 00 random split counts: {counts}")
    derived["split"] = derived["split"].astype(str).str.lower()
    derived["canonical_smiles"] = derived["SMILES"].astype(str)
    derived["group_id"] = derived["SMILES"].astype(str)
    derived["split_scheme"] = "00random"
    derived["sample_weight_legacy"] = pd.to_numeric(derived["sample_weight"], errors="raise")
    derived["weight_protocol"] = "legacy_sample_weight"
    output_path = DERIVED_INPUT_ROOT / "00random_legacyweight.csv"
    derived.to_csv(output_path, index=False, encoding="utf-8-sig")
    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "program": str(Path(__file__).resolve()),
        "source_data_file": str(CANONICAL_DATA_FILE.resolve()),
        "source_data_sha256": file_sha256(CANONICAL_DATA_FILE),
        "source_00_split_file": str(SOURCE_SPLIT_FILE.resolve()),
        "source_00_split_sha256": file_sha256(SOURCE_SPLIT_FILE),
        "derived_input_file": str(output_path.resolve()),
        "derived_input_sha256": file_sha256(output_path),
        "derived_rule": "00random_legacyweight",
        "row_count": int(len(derived)),
        "split_counts": counts,
        "label_source_boundary": 'SMILES, pEC50, Efficacy, and quality metadata are inherited from the configured ARE_curated_data.csv source file.',
    }
    (DERIVED_INPUT_ROOT / "derived_input_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Prepared Chemprop derived input: {output_path}")
    return output_path

def prepare_scheme(scheme: str) -> dict[str, object]:
    source_path = ensure_chemprop_derived_input()
    if not source_path.exists():
        raise FileNotFoundError(f"Missing 31 00random split: {source_path}")
    source = pd.read_csv(source_path, low_memory=False)
    required = {
        "SMILES", "pEC50_median", "Efficacy_log_median", "Efficacy_median",
        "split", "split_scheme", "source_row_index", "canonical_smiles", "group_id",
        "sample_weight_legacy",
    }
    missing = sorted(required.difference(source.columns))
    if missing:
        raise ValueError(f"{source_path.name} is missing columns: {missing}")
    if len(source) != sum(EXPECTED_SPLIT_COUNTS.values()):
        raise ValueError(f"Expected 2603 rows in {source_path}, found {len(source)}")
    observed_schemes = sorted(source["split_scheme"].dropna().astype(str).unique().tolist())
    if observed_schemes != [scheme]:
        raise ValueError(f"Split scheme mismatch in {source_path}: {observed_schemes}")
    canonical_audit = audit_against_canonical(source)

    scheme_dir = INPUT_ROOT / scheme
    safe_reset_scheme_directory(scheme_dir, INPUT_ROOT)
    scheme_dir.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    generated_files: dict[str, dict[str, str | int]] = {}
    for split_name in ["train", "val", "test"]:
        part = source[source["split"].astype(str).str.lower().eq(split_name)].copy()
        counts[split_name] = int(len(part))
        data_path = scheme_dir / f"{split_name}.csv"
        mapping_path = scheme_dir / f"{split_name}_row_mapping.csv"
        part[["SMILES", "pEC50_median", "Efficacy_log_median"]].rename(
            columns={"SMILES": "smiles"}
        ).to_csv(data_path, index=False, encoding="utf-8-sig")
        mapping_columns = [
            "source_row_index", "SMILES", "canonical_smiles", "split", "group_id",
            "pEC50_median", "Efficacy_log_median", "Efficacy_median",
            "sample_weight_legacy",
        ]
        if "sample_weight_train_only" in part.columns:
            mapping_columns.append("sample_weight_train_only")
        part[mapping_columns].to_csv(mapping_path, index=False, encoding="utf-8-sig")
        generated_files[split_name] = {
            "data_file": str(data_path.resolve()),
            "data_sha256": file_sha256(data_path),
            "mapping_file": str(mapping_path.resolve()),
            "mapping_sha256": file_sha256(mapping_path),
            "rows": int(len(part)),
        }
    if counts != EXPECTED_SPLIT_COUNTS:
        raise RuntimeError(f"Unexpected frozen split sizes for {scheme}: {counts}")

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "split_scheme": scheme,
        "counts": counts,
        "targets": ["pEC50_median", "Efficacy_log_median"],
        "canonical_data_source": str(CANONICAL_DATA_FILE.resolve()),
        "canonical_data_sha256": file_sha256(CANONICAL_DATA_FILE),
        "split_source_file": str(source_path.resolve()),
        "split_source_sha256": file_sha256(source_path),
        "split_source_modified_utc": datetime.fromtimestamp(
            source_path.stat().st_mtime, tz=timezone.utc
        ).isoformat(),
        "canonical_match_audit": canonical_audit,
        "label_summary_all": label_summary(source),
        "label_summary_by_split": {
            split_name: label_summary(source[source["split"].astype(str).str.lower().eq(split_name)])
            for split_name in ["train", "val", "test"]
        },
        "generated_files": generated_files,
        "test_used_for_tuning": False,
        "sample_weight_note": (
            "Chemprop uses native multitask regression. The 31 audit sample weights "
            "are retained in row mappings for audit only and are not passed to Chemprop."
        ),
    }
    manifest_path = scheme_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Prepared 31 00random Chemprop input: {scheme} {counts}")
    return manifest

def safe_spearman(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    value = spearmanr(y_true, y_pred)[0]
    return float(value) if np.isfinite(value) else 0.0

def ccc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denominator = (
        np.var(y_true)
        + np.var(y_pred)
        + (np.mean(y_true) - np.mean(y_pred)) ** 2
    )
    if denominator <= 1e-12:
        return 0.0
    covariance = np.mean((y_true - np.mean(y_true)) * (y_pred - np.mean(y_pred)))
    return float(2.0 * covariance / denominator)

def project_scores(frame: pd.DataFrame) -> dict[str, float]:
    p_true = frame["pEC50_true"].to_numpy(float)
    p_pred = frame["pEC50_pred"].to_numpy(float)
    e_true = np.expm1(frame["Efficacy_log_true"].to_numpy(float))
    e_pred = np.maximum(np.expm1(frame["Efficacy_log_pred"].to_numpy(float)), 0.0)
    p_spearman = safe_spearman(p_true, p_pred)
    p_ccc = ccc(p_true, p_pred)
    e_spearman = safe_spearman(e_true, e_pred)
    e_ccc = ccc(e_true, e_pred)
    p_score = 0.5 * p_spearman + 0.5 * p_ccc
    e_score = 0.6 * e_spearman + 0.4 * e_ccc
    return {
        "pEC50_spearman": p_spearman,
        "pEC50_ccc": p_ccc,
        "Efficacy_spearman": e_spearman,
        "Efficacy_ccc": e_ccc,
        "pEC50_score": p_score,
        "Efficacy_score": e_score,
        "combined_score": 0.5 * p_score + 0.5 * e_score,
    }

def run_checked(command: list[str], log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment.setdefault("PYTHONUTF8", "1")
    environment["OMP_NUM_THREADS"] = str(CPU_THREADS)
    environment["MKL_NUM_THREADS"] = str(CPU_THREADS)
    environment["OPENBLAS_NUM_THREADS"] = str(CPU_THREADS)
    environment["NUMEXPR_NUM_THREADS"] = str(CPU_THREADS)
    with log_path.open("w", encoding="utf-8") as log_file:
        result = subprocess.run(
            command,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            text=True,
            env=environment,
            check=False,
        )
    if result.returncode:
        raise RuntimeError(
            f"Chemprop exited with code {result.returncode}; inspect {log_path}"
        )

def training_command(
    chemprop: Path,
    train_path: Path,
    val_path: Path,
    prediction_path: Path,
    output_dir: Path,
    depth: int,
    hidden_dim: int,
    dropout: float,
    seed: int,
    epochs: int,
    patience: int,
) -> list[str]:
    return [
        str(chemprop),
        "train",
        "--data-path",
        str(train_path),
        str(val_path),
        str(prediction_path),
        "--output-dir",
        str(output_dir),
        "--task-type",
        "regression",
        "--message-hidden-dim",
        str(hidden_dim),
        "--depth",
        str(depth),
        "--dropout",
        str(dropout),
        "--metrics",
        "rmse",
        "--tracking-metric",
        "val_loss",
        "--show-individual-scores",
        "--warmup-epochs",
        str(min(2, max(0, epochs - 1))),
        "--epochs",
        str(epochs),
        "--patience",
        str(patience),
        "--batch-size",
        "64",
        "--num-workers",
        "0",
        "--accelerator",
        "cpu",
        "--devices",
        "1",
        "--data-seed",
        "42",
        "--pytorch-seed",
        str(seed),
        "--save-smiles-splits",
    ]

def prediction_file(output_dir: Path) -> Path:
    matches = list(output_dir.glob("**/model_0/test_predictions.csv"))
    if len(matches) != 1:
        raise RuntimeError(
            f"Expected one model_0/test_predictions.csv under {output_dir}, found {matches}"
        )
    return matches[0]

def standardize_predictions(
    raw_prediction_path: Path,
    mapping_path: Path,
    split_name: str,
    output_path: Path,
) -> pd.DataFrame:
    predictions = pd.read_csv(raw_prediction_path, low_memory=False)
    mapping = pd.read_csv(mapping_path, low_memory=False)
    required_predictions = {"smiles", "pEC50_median", "Efficacy_log_median"}
    if not required_predictions.issubset(predictions.columns):
        raise ValueError(
            f"Unexpected Chemprop prediction columns: {list(predictions.columns)}"
        )
    if len(predictions) != len(mapping):
        raise ValueError(
            f"Prediction/mapping row mismatch: {len(predictions)} != {len(mapping)}"
        )
    smiles_mismatch = int(
        predictions["smiles"].astype(str).ne(mapping["SMILES"].astype(str)).sum()
    )
    if smiles_mismatch:
        raise ValueError(
            f"Chemprop prediction order does not match row mapping: "
            f"{smiles_mismatch} SMILES mismatches in {raw_prediction_path}"
        )
    observed_splits = sorted(mapping["split"].astype(str).str.lower().unique().tolist())
    if observed_splits != [split_name]:
        raise ValueError(
            f"Row mapping split mismatch: expected {split_name!r}, found {observed_splits}"
        )
    standardized = pd.DataFrame(
        {
            "source_row_index": mapping["source_row_index"].to_numpy(),
            "SMILES": mapping["SMILES"].astype(str).to_numpy(),
            "split": split_name,
            "pEC50_true": mapping["pEC50_median"].to_numpy(float),
            "pEC50_pred": predictions["pEC50_median"].to_numpy(float),
            "Efficacy_log_true": mapping["Efficacy_log_median"].to_numpy(float),
            "Efficacy_log_pred": predictions["Efficacy_log_median"].to_numpy(float),
        }
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    standardized.to_csv(output_path, index=False, encoding="utf-8-sig")
    return standardized

def tune_scheme(
    scheme: str,
    chemprop: Path,
    epochs: int,
    patience: int,
    overwrite: bool,
) -> dict[str, float | int | str]:
    input_dir = INPUT_ROOT / scheme
    tuning_root = RESULT_ROOT / scheme / "tuning"
    rows: list[dict[str, float | int | str]] = []
    for depth, hidden_dim, dropout in itertools.product(DEPTHS, HIDDEN_DIMS, DROPOUTS):
        tag = f"depth{depth}_hidden{hidden_dim}_dropout{dropout:g}"
        output_dir = tuning_root / tag
        standardized_path = output_dir / "predictions_val_standardized.csv"
        if overwrite and output_dir.exists():
            shutil.rmtree(output_dir)
        if not standardized_path.exists():

            command = training_command(
                chemprop=chemprop,
                train_path=input_dir / "train.csv",
                val_path=input_dir / "val.csv",
                prediction_path=input_dir / "val.csv",
                output_dir=output_dir,
                depth=depth,
                hidden_dim=hidden_dim,
                dropout=dropout,
                seed=42,
                epochs=epochs,
                patience=patience,
            )
            run_checked(command, output_dir / "chemprop_train.log")
            standardize_predictions(
                prediction_file(output_dir),
                input_dir / "val_row_mapping.csv",
                "val",
                standardized_path,
            )
        scores = project_scores(pd.read_csv(standardized_path, low_memory=False))
        rows.append(
            {
                "split_scheme": scheme,
                "depth": depth,
                "hidden_dim": hidden_dim,
                "dropout": dropout,
                "tuning_seed": 42,
                "selection_split": "validation",
                "test_csv_passed_to_process": False,
                **scores,
            }
        )
    table = pd.DataFrame(rows).sort_values(
        ["combined_score", "pEC50_score", "Efficacy_score"], ascending=False
    )
    tuning_root.mkdir(parents=True, exist_ok=True)
    table.to_csv(tuning_root / "validation_grid_summary.csv", index=False, encoding="utf-8-sig")
    best = table.iloc[0].to_dict()
    (tuning_root / "selected_config.json").write_text(
        json.dumps(best, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return best

def load_selected_config(scheme: str) -> dict[str, float | int | str]:
    path = RESULT_ROOT / scheme / "tuning" / "selected_config.json"
    if not path.exists():
        raise FileNotFoundError(f"Run the grid stage first: {path}")
    return json.loads(path.read_text(encoding="utf-8"))

def run_final_seeds(
    scheme: str,
    chemprop: Path,
    config: dict[str, float | int | str],
    epochs: int,
    patience: int,
    seeds: list[int],
    overwrite: bool,
) -> tuple[pd.DataFrame, dict[str, float]]:
    input_dir = INPUT_ROOT / scheme
    scheme_root = RESULT_ROOT / scheme
    manifest_rows = []
    prediction_members: list[tuple[int, pd.DataFrame]] = []
    for seed in seeds:
        output_dir = scheme_root / f"seed{seed}"
        standardized_path = output_dir / "predictions_test_standardized.csv"
        if overwrite and output_dir.exists():
            shutil.rmtree(output_dir)
        if not standardized_path.exists():
            command = training_command(
                chemprop=chemprop,
                train_path=input_dir / "train.csv",
                val_path=input_dir / "val.csv",
                prediction_path=input_dir / "test.csv",
                output_dir=output_dir,
                depth=int(config["depth"]),
                hidden_dim=int(config["hidden_dim"]),
                dropout=float(config["dropout"]),
                seed=seed,
                epochs=epochs,
                patience=patience,
            )
            run_checked(command, output_dir / "chemprop_train.log")
            standardize_predictions(
                prediction_file(output_dir),
                input_dir / "test_row_mapping.csv",
                "test",
                standardized_path,
            )
        standardized = pd.read_csv(standardized_path, low_memory=False)
        scores = project_scores(standardized)
        prediction_members.append((seed, standardized))
        manifest_rows.append(
            {
                "split_scheme": scheme,
                "seed": seed,
                "depth": int(config["depth"]),
                "hidden_dim": int(config["hidden_dim"]),
                "dropout": float(config["dropout"]),
                **scores,
            }
        )
    metrics = pd.DataFrame(manifest_rows)
    metrics.to_csv(scheme_root / "five_seed_test_metrics.csv", index=False, encoding="utf-8-sig")
    metric_columns = [
        "pEC50_spearman", "pEC50_ccc", "Efficacy_spearman", "Efficacy_ccc",
        "pEC50_score", "Efficacy_score", "combined_score",
    ]
    summary_rows = [
        {
            "metric": metric,
            "mean": float(metrics[metric].mean()),
            "std": float(metrics[metric].std(ddof=1)),
            "n_seeds": int(len(metrics)),
        }
        for metric in metric_columns
    ]
    pd.DataFrame(summary_rows).to_csv(
        scheme_root / "five_seed_test_metrics_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    first_seed, first = prediction_members[0]
    identity_columns = ["source_row_index", "SMILES", "split", "pEC50_true", "Efficacy_log_true"]
    ensemble = first[identity_columns].copy()
    p_columns = []
    e_columns = []
    for seed, member in prediction_members:
        if not member[identity_columns].equals(first[identity_columns]):
            raise ValueError(f"Chemprop seed {seed} predictions are not row-aligned for {scheme}")
        p_column = f"pEC50_pred_seed{seed}"
        e_column = f"Efficacy_log_pred_seed{seed}"
        ensemble[p_column] = member["pEC50_pred"].to_numpy(float)
        ensemble[e_column] = member["Efficacy_log_pred"].to_numpy(float)
        p_columns.append(p_column)
        e_columns.append(e_column)
    ensemble["pEC50_pred"] = ensemble[p_columns].mean(axis=1)
    ensemble["Efficacy_log_pred"] = ensemble[e_columns].mean(axis=1)
    ensemble_path = scheme_root / "five_seed_ensemble_predictions_test.csv"
    ensemble.to_csv(ensemble_path, index=False, encoding="utf-8-sig")
    ensemble_scores = project_scores(ensemble)
    (scheme_root / "five_seed_ensemble_metrics.json").write_text(
        json.dumps(
            {
                "split_scheme": scheme,
                "member_seeds": seeds,
                "prediction_file": str(ensemble_path.resolve()),
                **ensemble_scores,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return metrics, ensemble_scores

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scheme", choices=["all", *SCHEMES], default="all")
    parser.add_argument("--chemprop-exe", type=Path, default=DEFAULT_CHEMPROP)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--derive-input-only", action="store_true")
    args = parser.parse_args()
    if args.derive_input_only:
        path = ensure_chemprop_derived_input()
        print(f"Derived input prepared; exiting before Chemprop training: {path}")
        return
    if not args.chemprop_exe.exists():
        raise FileNotFoundError(f"Chemprop executable not found: {args.chemprop_exe}")
    schemes = SCHEMES if args.scheme == "all" else [args.scheme]
    INPUT_ROOT.mkdir(parents=True, exist_ok=True)
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    started_at = datetime.now(timezone.utc)
    input_manifests = [prepare_scheme(scheme) for scheme in schemes]
    (INPUT_ROOT / "manifest_all.json").write_text(
        json.dumps(input_manifests, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    input_manifest_by_scheme = {
        str(manifest["split_scheme"]): manifest for manifest in input_manifests
    }
    benchmark_runs = []
    for scheme in schemes:
        input_manifest = input_manifest_by_scheme[scheme]
        scheme_result_dir = RESULT_ROOT / scheme
        safe_reset_scheme_directory(scheme_result_dir, RESULT_ROOT)
        scheme_result_dir.mkdir(parents=True, exist_ok=True)

        config = tune_scheme(
            scheme, args.chemprop_exe, args.epochs, args.patience, overwrite=False
        )
        print(f"Selected validation-only config for {scheme}: {config}")
        metrics, ensemble_scores = run_final_seeds(
            scheme,
            args.chemprop_exe,
            config,
            args.epochs,
            args.patience,
            TRAINING_SEEDS,
            overwrite=False,
        )
        run_manifest = {
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            "split_scheme": scheme,
            "chemprop_executable": str(args.chemprop_exe.resolve()),
            "chemprop_interface": "official chemprop.exe train",
            "accelerator": "cpu",
            "cpu_thread_limit": CPU_THREADS,
            "epochs": int(args.epochs),
            "patience": int(args.patience),
            "grid_size": int(len(DEPTHS) * len(HIDDEN_DIMS) * len(DROPOUTS)),
            "selected_config": config,
            "training_seeds": TRAINING_SEEDS,
            "final_model_count": int(len(metrics)),
            "input_manifest": str((INPUT_ROOT / scheme / "manifest.json").resolve()),
            "input_manifest_sha256": file_sha256(INPUT_ROOT / scheme / "manifest.json"),
            "split_source_sha256": input_manifest["split_source_sha256"],
            "canonical_data_sha256": input_manifest["canonical_data_sha256"],
            "canonical_match_audit": input_manifest["canonical_match_audit"],
            "ensemble_test_metrics": ensemble_scores,
        }
        (scheme_result_dir / "run_manifest.json").write_text(
            json.dumps(run_manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        benchmark_runs.append(run_manifest)
        print(f"Completed five frozen-config seeds for {scheme}")

    complete_manifest = {
        "program": str(Path(__file__).resolve()),
        "started_at_utc": started_at.isoformat(),
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "schemes": schemes,
        "prepare_grid_final_completed": True,
        "grid_model_count": int(len(schemes) * len(DEPTHS) * len(HIDDEN_DIMS) * len(DROPOUTS)),
        "final_model_count": int(len(schemes) * len(TRAINING_SEEDS)),
        "runs": benchmark_runs,
    }
    (RESULT_ROOT / "complete_run_manifest.json").write_text(
        json.dumps(complete_manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(complete_manifest, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
