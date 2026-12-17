from __future__ import annotations

from pathlib import Path as _PackagePath
_PACKAGE_ROOT = _PackagePath('D:\\AREJointPrediction project')

import hashlib
import json
import random
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.ML.Cluster import Butina

ROOT = Path(__file__).resolve().parent
SOURCE_DATA_DIR = _PackagePath('D:\\AREJointPrediction project\\data')
SOURCE_DATA_FILE = _PackagePath('D:\\AREJointPrediction project\\data\\ARE_curated_data.csv')
SOURCE_00_SPLIT_FILE = _PackagePath('D:\\AREJointPrediction project\\data\\fixed_split.csv')
EXCLUDED_DATA_FILE = SOURCE_DATA_DIR / "ARE_no_tail_simulation3.csv"
OUTPUT_DATA_DIR = _PackagePath('D:\\AREJointPrediction project\\output_result\\Data Processing\\derived_inputs')
OUTPUT_AUDIT_DIR = _PackagePath('D:\\AREJointPrediction project\\output_result\\Data Processing\\protocol_audit')

SPLIT_SEED = 42
EXPECTED_VALID_ROWS = 2603
EXPECTED_COUNTS = {"train": 2082, "val": 260, "test": 261}
MORGAN_RADIUS = 2
MORGAN_BITS = 2048
BUTINA_DISTANCE_CUTOFF = 0.50
TRAIN_RATIO = 0.80
VAL_RATIO = 0.10

QUALITY_BASE_WEIGHT = {
    "good": 1.00,
    "single": 0.80,
    "noisy": 0.50,
    "unstable": 0.25,
}

RDLogger.DisableLog("rdApp.warning")
RDLogger.DisableLog("rdApp.info")
MORGAN_GENERATOR = rdFingerprintGenerator.GetMorganGenerator(
    radius=MORGAN_RADIUS, fpSize=MORGAN_BITS
)

def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def canonicalize(smiles: str) -> tuple[str | None, Chem.Mol | None]:
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return None, None
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True), mol

def require_counts(frame: pd.DataFrame, name: str) -> None:
    counts = frame["split"].astype(str).str.lower().value_counts().to_dict()
    counts = {str(key): int(value) for key, value in counts.items()}
    if counts != EXPECTED_COUNTS:
        raise RuntimeError(f"{name}: expected split counts {EXPECTED_COUNTS}, found {counts}")

def cap_by_signal(cap: float, new_cap: float, reason: str, reasons: list[str]) -> float:
    if new_cap < cap:
        reasons.append(reason)
        return new_cap
    return cap

def calculate_train_only_weight(row: pd.Series, train_efficacy_q90: float) -> tuple[float, str]:
    quality = str(row.get("quality_flag", "")).strip().lower()
    base = QUALITY_BASE_WEIGHT.get(quality, 0.50)
    cap = base
    reasons: list[str] = []

    efficacy = float(pd.to_numeric(row.get("Efficacy_median", 0.0), errors="coerce") or 0.0)
    efficacy_sd = float(pd.to_numeric(row.get("Efficacy_log_sd", 0.0), errors="coerce") or 0.0)
    cross_aid_range = float(
        pd.to_numeric(row.get("cross_aid_Efficacy_log_range", 0.0), errors="coerce") or 0.0
    )

    if quality == "single" and efficacy > train_efficacy_q90:
        cap = cap_by_signal(cap, 0.60, "single_high_train_q90", reasons)
    if quality == "noisy" and efficacy > train_efficacy_q90:
        cap = cap_by_signal(cap, 0.40, "noisy_high_train_q90", reasons)

    if efficacy_sd >= 0.50:
        cap = cap_by_signal(cap, 0.35, "efficacy_log_sd_ge_0.50", reasons)
    elif efficacy_sd >= 0.35:
        cap = cap_by_signal(cap, 0.45, "efficacy_log_sd_ge_0.35", reasons)
    elif efficacy_sd >= 0.20:
        cap = cap_by_signal(cap, 0.60, "efficacy_log_sd_ge_0.20", reasons)
    elif efficacy_sd >= 0.10:
        cap = cap_by_signal(cap, 0.75, "efficacy_log_sd_ge_0.10", reasons)

    if cross_aid_range >= 0.70:
        cap = cap_by_signal(cap, 0.35, "cross_aid_range_ge_0.70", reasons)
    elif cross_aid_range >= 0.50:
        cap = cap_by_signal(cap, 0.45, "cross_aid_range_ge_0.50", reasons)
    elif cross_aid_range >= 0.35:
        cap = cap_by_signal(cap, 0.60, "cross_aid_range_ge_0.35", reasons)
    elif cross_aid_range >= 0.20:
        cap = cap_by_signal(cap, 0.75, "cross_aid_range_ge_0.20", reasons)

    curve_risk = int(pd.to_numeric(row.get("curve_risk_flag", 0), errors="coerce") or 0)
    if reasons and curve_risk == 1 and cap > 0.25:
        cap = max(0.25, cap - 0.05)
        reasons.append("curve_weak_downgrade")

    value = round(max(0.25, min(base, cap)), 4)
    return value, ";".join(reasons or ["unchanged"])

def balanced_group_assignment(groups: dict[str, list[int]], total_rows: int, seed: int) -> dict[int, str]:
    targets = {
        "train": int(TRAIN_RATIO * total_rows),
        "val": int(VAL_RATIO * total_rows),
    }
    targets["test"] = total_rows - targets["train"] - targets["val"]
    current = {name: 0 for name in targets}
    ordered = list(groups.items())
    random.Random(seed).shuffle(ordered)
    ordered.sort(key=lambda item: len(item[1]), reverse=True)
    assignment: dict[int, str] = {}
    for _, rows in ordered:
        size = len(rows)
        deficits = {name: targets[name] - current[name] for name in targets}
        positive = [name for name, deficit in deficits.items() if deficit >= size]
        if positive:
            split = max(positive, key=lambda name: (deficits[name], -current[name]))
        else:
            split = min(
                targets,
                key=lambda name: ((current[name] + size) / max(targets[name], 1), current[name]),
            )
        for row_idx in rows:
            assignment[row_idx] = split
        current[split] += size
    if len(assignment) != total_rows:
        raise RuntimeError("Not every row received a split assignment.")
    return assignment

def scaffold_groups(frame: pd.DataFrame) -> dict[str, list[int]]:
    groups: dict[str, list[int]] = defaultdict(list)
    for row_idx, mol in zip(frame.index, frame["_mol"]):
        scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=True)
        groups[scaffold if scaffold else "__ACYCLIC_EMPTY_SCAFFOLD__"].append(int(row_idx))
    return dict(groups)

def butina_groups(frame: pd.DataFrame) -> dict[str, list[int]]:
    fps = [MORGAN_GENERATOR.GetFingerprint(mol) for mol in frame["_mol"]]
    distances: list[float] = []
    for i in range(1, len(fps)):
        similarities = DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i])
        distances.extend(1.0 - value for value in similarities)
    clusters = Butina.ClusterData(
        distances,
        len(fps),
        BUTINA_DISTANCE_CUTOFF,
        isDistData=True,
    )
    row_indices = list(frame.index)
    return {
        f"cluster_{cluster_id:04d}": [int(row_indices[pos]) for pos in positions]
        for cluster_id, positions in enumerate(clusters)
    }

def attach_group_ids(frame: pd.DataFrame, groups: dict[str, list[int]]) -> pd.Series:
    group_id: dict[int, str] = {}
    for key, row_indices in groups.items():
        for row_idx in row_indices:
            if row_idx in group_id:
                raise RuntimeError(f"Row {row_idx} occurs in more than one group.")
            group_id[row_idx] = key
    return frame.index.to_series().map(group_id)

def nearest_train_similarity(frame: pd.DataFrame, scheme: str) -> pd.DataFrame:
    train = frame[frame["split"].eq("train")]
    train_fps = [MORGAN_GENERATOR.GetFingerprint(mol) for mol in train["_mol"]]
    train_smiles = train["canonical_smiles"].tolist()
    rows = []
    for _, row in frame.iterrows():
        if row["split"] == "train":
            similarity = 1.0
            nearest = row["canonical_smiles"]
        else:
            fp = MORGAN_GENERATOR.GetFingerprint(row["_mol"])
            similarities = DataStructs.BulkTanimotoSimilarity(fp, train_fps)
            best = int(np.argmax(similarities))
            similarity = float(similarities[best])
            nearest = train_smiles[best]
        rows.append(
            {
                "split_scheme": scheme,
                "source_row_index": int(row["source_row_index"]),
                "SMILES": row["SMILES"],
                "split": row["split"],
                "nearest_train_smiles": nearest,
                "nearest_train_tanimoto": similarity,
            }
        )
    return pd.DataFrame(rows)

def split_summary(frame: pd.DataFrame, scheme: str, group_overlap: int) -> list[dict[str, object]]:
    rows = []
    for split_name in ["train", "val", "test"]:
        part = frame[frame["split"].eq(split_name)]
        rows.append(
            {
                "split_scheme": scheme,
                "split": split_name,
                "n_rows": int(len(part)),
                "n_groups": int(part["group_id"].nunique()) if "group_id" in part else int(len(part)),
                "group_overlap_count": int(group_overlap),
                "pEC50_mean": float(pd.to_numeric(part["pEC50_median"]).mean()),
                "Efficacy_mean": float(pd.to_numeric(part["Efficacy_median"]).mean()),
            }
        )
    return rows

def save_dataset(frame: pd.DataFrame, filename: str) -> Path:
    output = frame.drop(columns=["_mol"], errors="ignore").copy()
    output_path = OUTPUT_DATA_DIR / filename
    output.to_csv(output_path, index=False, encoding="utf-8-sig")
    return output_path

def main() -> None:
    OUTPUT_DATA_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    if not SOURCE_DATA_FILE.exists():
        raise FileNotFoundError(SOURCE_DATA_FILE)
    if not SOURCE_00_SPLIT_FILE.exists():
        raise FileNotFoundError(SOURCE_00_SPLIT_FILE)
    if EXCLUDED_DATA_FILE.exists():
        print(f"Excluded by design: {EXCLUDED_DATA_FILE}")

    source = pd.read_csv(SOURCE_DATA_FILE, low_memory=False).copy()
    source["source_row_index"] = np.arange(len(source), dtype=int)
    canonical = source["SMILES"].map(canonicalize)
    source["canonical_smiles"] = [item[0] for item in canonical]
    source["_mol"] = [item[1] for item in canonical]
    source = source[source["_mol"].notna()].copy()
    if source["canonical_smiles"].duplicated().any():
        raise RuntimeError("00 source data contains duplicated canonical SMILES.")

    split = pd.read_csv(SOURCE_00_SPLIT_FILE, low_memory=False).copy()
    split_canonical = split["SMILES"].map(canonicalize)
    split["canonical_smiles"] = [item[0] for item in split_canonical]
    split = split[["canonical_smiles", "split"]].copy()
    if split["canonical_smiles"].duplicated().any():
        raise RuntimeError("00 split file contains duplicated canonical SMILES.")

    valid = source.merge(split, on="canonical_smiles", how="inner", validate="one_to_one")
    if len(valid) != EXPECTED_VALID_ROWS:
        raise RuntimeError(f"Expected {EXPECTED_VALID_ROWS} graph-valid 00 rows, found {len(valid)}.")
    require_counts(valid, "00 random imported split")

    valid["split"] = valid["split"].astype(str).str.lower()
    valid["sample_weight_legacy"] = pd.to_numeric(valid["sample_weight"], errors="raise")
    valid["group_id"] = valid["canonical_smiles"]
    valid["split_scheme"] = "00random"
    valid["weight_protocol"] = "legacy_sample_weight"
    legacy_path = save_dataset(valid, "00random_legacyweight.csv")

    train_q90 = float(
        pd.to_numeric(valid.loc[valid["split"].eq("train"), "Efficacy_median"], errors="raise").quantile(0.90)
    )
    train_only = valid.copy()
    weights = train_only.apply(
        lambda row: calculate_train_only_weight(row, train_q90), axis=1, result_type="expand"
    )
    train_only["sample_weight_train_only"] = weights[0].astype(float)
    train_only["sample_weight_reason_train_only"] = weights[1].astype(str)
    train_only["train_efficacy_q90"] = train_q90
    train_only["weight_protocol"] = "train_only_weight_on_00random"
    train_only_path = save_dataset(train_only, "00random_trainonlyweight.csv")

    all_split_summaries = split_summary(valid, "00random", 0)
    similarity_summaries = []
    group_audits = []

    for scheme, builder, filename in [
        ("scaffold_00data", scaffold_groups, "scaffold_00data_legacyweight.csv"),
        ("butina_t0p5_00data", butina_groups, "butina_t0p5_00data_legacyweight.csv"),
    ]:
        frame = valid.copy()
        groups = builder(frame)
        assignment = balanced_group_assignment(groups, len(frame), SPLIT_SEED)
        frame["split"] = frame.index.to_series().map(assignment)
        frame["group_id"] = attach_group_ids(frame, groups)
        frame["split_scheme"] = scheme
        frame["weight_protocol"] = "legacy_sample_weight"
        require_counts(frame, scheme)
        group_overlap = int(frame.groupby("group_id")["split"].nunique().gt(1).sum())
        if group_overlap:
            raise RuntimeError(f"{scheme}: {group_overlap} groups cross split boundaries.")
        for group_id, group in frame.groupby("group_id"):
            group_audits.append(
                {
                    "split_scheme": scheme,
                    "group_id": group_id,
                    "split": group["split"].iloc[0],
                    "n_rows": int(len(group)),
                }
            )
        similarity = nearest_train_similarity(frame, scheme)
        similarity.to_csv(
            OUTPUT_AUDIT_DIR / f"{scheme}_nearest_train_similarity.csv",
            index=False,
            encoding="utf-8-sig",
        )
        for split_name, part in similarity.groupby("split"):
            values = part["nearest_train_tanimoto"]
            similarity_summaries.append(
                {
                    "split_scheme": scheme,
                    "split": split_name,
                    "count": int(values.count()),
                    "mean": float(values.mean()),
                    "median": float(values.median()),
                    "q25": float(values.quantile(0.25)),
                    "q75": float(values.quantile(0.75)),
                    "min": float(values.min()),
                    "max": float(values.max()),
                }
            )
        all_split_summaries.extend(split_summary(frame, scheme, group_overlap))
        save_dataset(frame, filename)

    weight_audit_cols = [
        "source_row_index", "SMILES", "canonical_smiles", "split", "quality_flag",
        "Efficacy_median", "Efficacy_log_sd", "cross_aid_Efficacy_log_range",
        "sample_weight_legacy", "sample_weight_train_only",
        "sample_weight_reason_train_only", "train_efficacy_q90",
    ]
    train_only[weight_audit_cols].to_csv(
        OUTPUT_AUDIT_DIR / "00random_trainonly_weight_audit.csv",
        index=False,
        encoding="utf-8-sig",
    )
    pd.DataFrame(all_split_summaries).to_csv(
        OUTPUT_AUDIT_DIR / "split_summary.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(similarity_summaries).to_csv(
        OUTPUT_AUDIT_DIR / "nearest_train_similarity_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    pd.DataFrame(group_audits).to_csv(
        OUTPUT_AUDIT_DIR / "group_assignment_audit.csv",
        index=False,
        encoding="utf-8-sig",
    )

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": "31_00data_modern_baseline_and_extensions",
        "source_data_file": str(SOURCE_DATA_FILE.resolve()),
        "source_data_sha256": file_sha256(SOURCE_DATA_FILE),
        "excluded_data_file": str(EXCLUDED_DATA_FILE.resolve()),
        "source_00_split_file": str(SOURCE_00_SPLIT_FILE.resolve()),
        "source_00_split_sha256": file_sha256(SOURCE_00_SPLIT_FILE),
        "expected_valid_rows": EXPECTED_VALID_ROWS,
        "expected_counts": EXPECTED_COUNTS,
        "outputs": {
            "00random_legacyweight": str(legacy_path.resolve()),
            "00random_trainonlyweight": str(train_only_path.resolve()),
            "scaffold_00data_legacyweight": str((OUTPUT_DATA_DIR / "scaffold_00data_legacyweight.csv").resolve()),
            "butina_t0p5_00data_legacyweight": str((OUTPUT_DATA_DIR / "butina_t0p5_00data_legacyweight.csv").resolve()),
        },
        "train_only_weight_boundary": "00 random split is fixed first; thresholds use train rows only.",
        "structure_split_boundary": "scaffold and Butina change split only; labels and legacy sample_weight stay from 00 simulation2.",
    }
    (ROOT / "protocol_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest["outputs"], ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
