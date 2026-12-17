if '_EXPERIMENT_CONFIG' not in globals():
    raise RuntimeError('Run an experiment entry script in this directory.')
__file__ = _ENTRY_SCRIPT

from pathlib import Path as _PackagePath
_PACKAGE_ROOT = _PackagePath('D:\\AREJointPrediction project')

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
import random
import os
import json
import gc
import warnings
import time
import shutil
import sys
import hashlib
from datetime import datetime, timezone
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator
from rdkit.Chem.rdmolops import GetAdjacencyMatrix
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.ML.Cluster import Butina
from torch_geometric.data import Data, InMemoryDataset
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GINEConv, GINConv, global_add_pool
from sklearn.metrics import mean_absolute_error, mean_squared_error
from scipy.stats import spearmanr
import seaborn as sns
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

# ===============================================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
EXPERIMENT_DIR = SCRIPT_DIR
DATA_DIR = 'D:\\AREJointPrediction project\\data'
SOURCE_DATA_DIR = 'D:\\AREJointPrediction project\\data'

def env_bool(name, default=False):
    value = os.environ.get(name)
    if value is None:
        return bool(default)
    return value.strip().lower() in {"1", "true", "yes", "on"}

def env_int_list(name, default):
    value = os.environ.get(name)
    if not value:
        return list(default)
    return [int(token.strip()) for token in value.split(",") if token.strip()]

SEED = 42
SPLIT_SEED = 42
TRAIN_SEEDS = [42, 98, 236, 1196, 3407]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_VARIANT = "full_multiview_gine"
INPUT_ABLATION_MODE = _EXPERIMENT_CONFIG['INPUT_ABLATION_MODE']
SPLIT_SCHEME = "00random"
RUN_NAME = _EXPERIMENT_CONFIG['RUN_NAME']
SMOKE_TEST_ONLY = False

# ------2. --------
SAVE_DIR_ROOT = _EXPERIMENT_CONFIG['SAVE_DIR_ROOT']
DERIVED_INPUT_DIR = os.path.join(SAVE_DIR_ROOT, "derived_inputs")
DATA_FILE = os.path.join(DERIVED_INPUT_DIR, "00random_legacyweight.csv")
PEC50_COL = "pEC50_median"
EFFICACY_LOG_COL = "Efficacy_log_median"
POTENCY_COL = "Potency_uM_median"
EFFICACY_COL = "Efficacy_median"
ASSAY_FAMILY_COL = "assay_family"
SAMPLE_WEIGHT_COL = "sample_weight_legacy"
QUALITY_METADATA_COLS = [
    "quality_flag",
    "n_values",
    "n_source_rows",
    "n_aids",
    "source_record_type_set",
    "cross_aid_consistency",
    "Efficacy_log_sd",
    "cross_aid_Efficacy_log_range",
    "cross_aid_Efficacy_log_sd",
    "range_rollback_applied",
    "range_change_after_attempted_effcal_log",
]

# ------3. --------
EMBEDDING_SIZE = 128
DROPOUT_RATE = 0.3
MAX_SMILES_LEN = 300
VOCAB_SIZE_ATOM = 120
BRANCH_MODE = "graph + smiles + global_descriptor"
GRAPH_POOLING = "global_add_pool"
GRAPH_H_MODE = "implicit_H_no_Chem_AddHs_for_graph"
SMILES_MODE = "masked_mean_pooling"
USE_SMILES_BRANCH = True
USE_GRAPH_BRANCH = True
USE_GLOBAL_DESCRIPTOR_BRANCH = True
SMILES_REPR_DIM = EMBEDDING_SIZE * 2
HEAD_INPUT_SIZE = EMBEDDING_SIZE * 5
FINAL_CONCAT_DESCRIPTION = "torch.cat([graph_norm, smiles_norm, descriptor_norm, graph_norm], dim=1)"

# ===============================================================
TASK_MODE = "multi_task"
USE_SAMPLE_WEIGHT_FOR_EFFICACY_LOSS = True
SHUFFLE_SAMPLE_WEIGHT_WITHIN_TRAIN = False
SAMPLE_WEIGHT_SHUFFLE_SEED = 42
SANITY_PERMUTE_TRAIN_LABELS = False
LABEL_PERMUTATION_SEED = 42

MODE_ALIASES = {
    "graph_smiles_no_descriptor": "graph_smiles",
    "graph_descriptor_no_smiles": "graph_descriptor",
    "smiles_descriptor_no_graph": "smiles_descriptor",
}
INPUT_ABLATION_MODE = MODE_ALIASES.get(INPUT_ABLATION_MODE, INPUT_ABLATION_MODE)
MODE_TO_ACTIVE_BRANCHES = {
    "full": {"graph", "smiles", "descriptor"},
    "graph_only": {"graph"},
    "smiles_only": {"smiles"},
    "descriptor_only": {"descriptor"},
    "graph_smiles": {"graph", "smiles"},
    "graph_descriptor": {"graph", "descriptor"},
    "smiles_descriptor": {"smiles", "descriptor"},
}
VALID_MODEL_VARIANTS = {"full_multiview_gine", "gine_only", "gin_only"}
if MODEL_VARIANT not in VALID_MODEL_VARIANTS:
    raise ValueError(f"Unknown ARE_MODEL_VARIANT={MODEL_VARIANT!r}; expected {sorted(VALID_MODEL_VARIANTS)}")
if INPUT_ABLATION_MODE not in MODE_TO_ACTIVE_BRANCHES:
    raise ValueError(
        f"Unknown ARE_INPUT_ABLATION_MODE={INPUT_ABLATION_MODE!r}; "
        f"expected {sorted(MODE_TO_ACTIVE_BRANCHES)}"
    )
if MODEL_VARIANT in {"gine_only", "gin_only"} and INPUT_ABLATION_MODE != "graph_only":
    raise ValueError(f"{MODEL_VARIANT} requires ARE_INPUT_ABLATION_MODE=graph_only")
ACTIVE_BRANCHES = (
    {"graph"}
    if MODEL_VARIANT in {"gine_only", "gin_only"}
    else MODE_TO_ACTIVE_BRANCHES[INPUT_ABLATION_MODE]
)

# ------4. --------
TOTAL_EPOCHS = 3000
BATCH_SIZE = 32
INITIAL_LR = 0.00008
WEIGHT_DECAY = 0.00025

EXPECTED_ROW_COUNT = 2603
EXPECTED_SPLIT_COUNTS = {"train": 2082, "val": 260, "test": 261}

def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def canonicalize_for_protocol(smiles):
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return None, None
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True), mol

def protocol_split_counts(frame):
    return {
        str(name): int(count)
        for name, count in frame["split"].astype(str).str.lower().value_counts().to_dict().items()
    }

def require_protocol_counts(frame, label):
    counts = protocol_split_counts(frame)
    if counts != EXPECTED_SPLIT_COUNTS:
        raise RuntimeError(f"{label}: expected split counts {EXPECTED_SPLIT_COUNTS}, found {counts}")

def cap_protocol_weight(cap, new_cap, reason, reasons):
    if new_cap < cap:
        reasons.append(reason)
        return new_cap
    return cap

def calculate_protocol_train_only_weight(row, train_efficacy_q90):
    quality_base_weight = {"good": 1.00, "single": 0.80, "noisy": 0.50, "unstable": 0.25}
    quality = str(row.get("quality_flag", "")).strip().lower()
    base = quality_base_weight.get(quality, 0.50)
    cap = base
    reasons = []
    efficacy = float(pd.to_numeric(row.get("Efficacy_median", 0.0), errors="coerce") or 0.0)
    efficacy_sd = float(pd.to_numeric(row.get("Efficacy_log_sd", 0.0), errors="coerce") or 0.0)
    cross_aid_range = float(pd.to_numeric(row.get("cross_aid_Efficacy_log_range", 0.0), errors="coerce") or 0.0)

    if quality == "single" and efficacy > train_efficacy_q90:
        cap = cap_protocol_weight(cap, 0.60, "single_high_train_q90", reasons)
    if quality == "noisy" and efficacy > train_efficacy_q90:
        cap = cap_protocol_weight(cap, 0.40, "noisy_high_train_q90", reasons)
    if efficacy_sd >= 0.50:
        cap = cap_protocol_weight(cap, 0.35, "efficacy_log_sd_ge_0.50", reasons)
    elif efficacy_sd >= 0.35:
        cap = cap_protocol_weight(cap, 0.45, "efficacy_log_sd_ge_0.35", reasons)
    elif efficacy_sd >= 0.20:
        cap = cap_protocol_weight(cap, 0.60, "efficacy_log_sd_ge_0.20", reasons)
    elif efficacy_sd >= 0.10:
        cap = cap_protocol_weight(cap, 0.75, "efficacy_log_sd_ge_0.10", reasons)
    if cross_aid_range >= 0.70:
        cap = cap_protocol_weight(cap, 0.35, "cross_aid_range_ge_0.70", reasons)
    elif cross_aid_range >= 0.50:
        cap = cap_protocol_weight(cap, 0.45, "cross_aid_range_ge_0.50", reasons)
    elif cross_aid_range >= 0.35:
        cap = cap_protocol_weight(cap, 0.60, "cross_aid_range_ge_0.35", reasons)
    elif cross_aid_range >= 0.20:
        cap = cap_protocol_weight(cap, 0.75, "cross_aid_range_ge_0.20", reasons)
    curve_risk = int(pd.to_numeric(row.get("curve_risk_flag", 0), errors="coerce") or 0)
    if reasons and curve_risk == 1 and cap > 0.25:
        cap = max(0.25, cap - 0.05)
        reasons.append("curve_weak_downgrade")
    return round(max(0.25, min(base, cap)), 4), ";".join(reasons or ["unchanged"])

def balanced_protocol_group_assignment(groups, total_rows, seed):
    targets = {"train": int(0.80 * total_rows), "val": int(0.10 * total_rows)}
    targets["test"] = total_rows - targets["train"] - targets["val"]
    current = {name: 0 for name in targets}
    ordered = list(groups.items())
    random.Random(seed).shuffle(ordered)
    ordered.sort(key=lambda item: len(item[1]), reverse=True)
    assignment = {}
    for _, rows in ordered:
        size = len(rows)
        deficits = {name: targets[name] - current[name] for name in targets}
        positive = [name for name, deficit in deficits.items() if deficit >= size]
        if positive:
            split = max(positive, key=lambda name: (deficits[name], -current[name]))
        else:
            split = min(targets, key=lambda name: ((current[name] + size) / max(targets[name], 1), current[name]))
        for row_idx in rows:
            assignment[int(row_idx)] = split
        current[split] += size
    if len(assignment) != total_rows:
        raise RuntimeError("Not every row received a split assignment.")
    return assignment

def protocol_scaffold_groups(frame):
    groups = {}
    for row_idx, mol in zip(frame.index, frame["_mol"]):
        scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=True)
        key = scaffold if scaffold else "__ACYCLIC_EMPTY_SCAFFOLD__"
        groups.setdefault(key, []).append(int(row_idx))
    return groups

def protocol_butina_groups(frame):
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fps = [generator.GetFingerprint(mol) for mol in frame["_mol"]]
    distances = []
    for i in range(1, len(fps)):
        similarities = DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i])
        distances.extend(1.0 - value for value in similarities)
    clusters = Butina.ClusterData(distances, len(fps), 0.50, isDistData=True)
    row_indices = list(frame.index)
    return {
        f"cluster_{cluster_id:04d}": [int(row_indices[pos]) for pos in positions]
        for cluster_id, positions in enumerate(clusters)
    }

def attach_protocol_group_ids(frame, groups):
    group_id = {}
    for key, row_indices in groups.items():
        for row_idx in row_indices:
            if row_idx in group_id:
                raise RuntimeError(f"Row {row_idx} occurs in more than one group.")
            group_id[row_idx] = key
    return frame.index.to_series().map(group_id)

def nearest_protocol_train_similarity(frame, scheme):
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    train = frame[frame["split"].eq("train")]
    train_fps = [generator.GetFingerprint(mol) for mol in train["_mol"]]
    train_smiles = train["canonical_smiles"].tolist()
    rows = []
    for _, row in frame.iterrows():
        if row["split"] == "train":
            similarity = 1.0
            nearest = row["canonical_smiles"]
        else:
            fp = generator.GetFingerprint(row["_mol"])
            similarities = DataStructs.BulkTanimotoSimilarity(fp, train_fps)
            best = int(np.argmax(similarities))
            similarity = float(similarities[best])
            nearest = train_smiles[best]
        rows.append({
            "split_scheme": scheme,
            "source_row_index": int(row["source_row_index"]),
            "SMILES": row["SMILES"],
            "split": row["split"],
            "nearest_train_smiles": nearest,
            "nearest_train_tanimoto": similarity,
        })
    return pd.DataFrame(rows)

def load_protocol_source_frame():
    source_data_file = _EXPERIMENT_CONFIG['SOURCE_DATA_FILE']
    source_split_file = 'D:\\AREJointPrediction project\\data\\fixed_split.csv'
    if not os.path.isfile(source_data_file):
        raise FileNotFoundError(f"Missing shared source data: {source_data_file}")
    if not os.path.isfile(source_split_file):
        raise FileNotFoundError(f"Missing shared 00 split file: {source_split_file}")
    source = pd.read_csv(source_data_file, low_memory=False).copy()
    source["source_row_index"] = np.arange(len(source), dtype=int)
    canonical = source["SMILES"].map(canonicalize_for_protocol)
    source["canonical_smiles"] = [item[0] for item in canonical]
    source["_mol"] = [item[1] for item in canonical]
    source = source[source["_mol"].notna()].copy()
    if source["canonical_smiles"].duplicated().any():
        raise RuntimeError("Shared source data contains duplicated canonical SMILES.")
    split = pd.read_csv(source_split_file, low_memory=False).copy()
    split_canonical = split["SMILES"].map(canonicalize_for_protocol)
    split["canonical_smiles"] = [item[0] for item in split_canonical]
    split = split[["canonical_smiles", "split"]].copy()
    if split["canonical_smiles"].duplicated().any():
        raise RuntimeError("Shared 00 split contains duplicated canonical SMILES.")
    valid = source.merge(split, on="canonical_smiles", how="inner", validate="one_to_one")
    if len(valid) != EXPECTED_ROW_COUNT:
        raise RuntimeError(f"Expected {EXPECTED_ROW_COUNT} graph-valid 00 rows, found {len(valid)}.")
    valid["split"] = valid["split"].astype(str).str.lower()
    require_protocol_counts(valid, "00 random imported split")
    valid["sample_weight_legacy"] = pd.to_numeric(valid["sample_weight"], errors="raise")
    valid["group_id"] = valid["canonical_smiles"]
    valid["split_scheme"] = "00random"
    valid["weight_protocol"] = "legacy_sample_weight"
    return valid, source_data_file, source_split_file

def write_protocol_manifest(output_path, frame, source_data_file, source_split_file, rule, extra=None):
    counts = protocol_split_counts(frame)
    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "program": os.path.abspath(__file__),
        "source_data_file": os.path.abspath(source_data_file),
        "source_data_sha256": file_sha256(source_data_file),
        "source_00_split_file": os.path.abspath(source_split_file),
        "source_00_split_sha256": file_sha256(source_split_file),
        "derived_input_file": os.path.abspath(output_path),
        "derived_input_sha256": file_sha256(output_path),
        "derived_rule": rule,
        "row_count": int(len(frame)),
        "split_counts": counts,
        "label_source_boundary": 'SMILES, pEC50, Efficacy, and quality metadata are inherited from the configured ARE_curated_data.csv source file.',
    }
    if extra:
        manifest.update(extra)
    manifest_path = os.path.join(DERIVED_INPUT_DIR, "derived_input_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)

def ensure_derived_input_file():
    os.makedirs(DERIVED_INPUT_DIR, exist_ok=True)
    frame, source_data_file, source_split_file = load_protocol_source_frame()
    rule = "00random_legacyweight"
    extra = {}
    if RUN_NAME == "RUN_Train Only Weight Construction Training" or "trainonly" in os.path.basename(DATA_FILE).lower():
        train_q90 = float(pd.to_numeric(frame.loc[frame["split"].eq("train"), "Efficacy_median"], errors="raise").quantile(0.90))
        weights = frame.apply(lambda row: calculate_protocol_train_only_weight(row, train_q90), axis=1, result_type="expand")
        frame["sample_weight_train_only"] = weights[0].astype(float)
        frame["sample_weight_reason_train_only"] = weights[1].astype(str)
        frame["train_efficacy_q90"] = train_q90
        frame["weight_protocol"] = "train_only_weight_on_00random"
        audit_cols = [
            "source_row_index", "SMILES", "canonical_smiles", "split", "quality_flag",
            "Efficacy_median", "Efficacy_log_sd", "cross_aid_Efficacy_log_range",
            "sample_weight_legacy", "sample_weight_train_only",
            "sample_weight_reason_train_only", "train_efficacy_q90",
        ]
        frame[[col for col in audit_cols if col in frame.columns]].to_csv(
            os.path.join(DERIVED_INPUT_DIR, "trainonly_weight_audit.csv"), index=False, encoding="utf-8-sig"
        )
        rule = "00random_trainonlyweight"
        extra["train_efficacy_q90"] = train_q90
        extra["weight_boundary"] = "00 random split is fixed first; Efficacy Q90 uses train rows only."
    elif "scaffold" in SPLIT_SCHEME:
        groups = protocol_scaffold_groups(frame)
        assignment = balanced_protocol_group_assignment(groups, len(frame), SPLIT_SEED)
        frame["split"] = frame.index.to_series().map(assignment)
        frame["group_id"] = attach_protocol_group_ids(frame, groups)
        frame["split_scheme"] = "scaffold_00data"
        frame["weight_protocol"] = "legacy_sample_weight"
        require_protocol_counts(frame, "scaffold_00data")
        overlap = int(frame.groupby("group_id")["split"].nunique().gt(1).sum())
        if overlap:
            raise RuntimeError(f"scaffold_00data: {overlap} groups cross split boundaries.")
        nearest_protocol_train_similarity(frame, "scaffold_00data").to_csv(
            os.path.join(DERIVED_INPUT_DIR, "scaffold_00data_nearest_train_similarity.csv"), index=False, encoding="utf-8-sig"
        )
        frame.groupby("group_id")["split"].first().reset_index().to_csv(
            os.path.join(DERIVED_INPUT_DIR, "scaffold_00data_group_assignment_audit.csv"), index=False, encoding="utf-8-sig"
        )
        rule = "scaffold_00data_legacyweight"
        extra["group_overlap_count"] = overlap
    elif "butina" in SPLIT_SCHEME:
        groups = protocol_butina_groups(frame)
        assignment = balanced_protocol_group_assignment(groups, len(frame), SPLIT_SEED)
        frame["split"] = frame.index.to_series().map(assignment)
        frame["group_id"] = attach_protocol_group_ids(frame, groups)
        frame["split_scheme"] = "butina_t0p5_00data"
        frame["weight_protocol"] = "legacy_sample_weight"
        require_protocol_counts(frame, "butina_t0p5_00data")
        overlap = int(frame.groupby("group_id")["split"].nunique().gt(1).sum())
        if overlap:
            raise RuntimeError(f"butina_t0p5_00data: {overlap} groups cross split boundaries.")
        nearest_protocol_train_similarity(frame, "butina_t0p5_00data").to_csv(
            os.path.join(DERIVED_INPUT_DIR, "butina_t0p5_00data_nearest_train_similarity.csv"), index=False, encoding="utf-8-sig"
        )
        frame.groupby("group_id")["split"].first().reset_index().to_csv(
            os.path.join(DERIVED_INPUT_DIR, "butina_t0p5_00data_group_assignment_audit.csv"), index=False, encoding="utf-8-sig"
        )
        rule = "butina_t0p5_00data_legacyweight"
        extra["group_overlap_count"] = overlap
    else:
        require_protocol_counts(frame, "00random_legacyweight")
    export = frame.drop(columns=["_mol"], errors="ignore")
    export.to_csv(DATA_FILE, index=False, encoding="utf-8-sig")
    write_protocol_manifest(DATA_FILE, export, source_data_file, source_split_file, rule, extra)
    print(f"Prepared derived input for {RUN_NAME}: {DATA_FILE}")
    return DATA_FILE

def reset_formal_output_directory(path):
    root = os.path.realpath(SAVE_DIR_ROOT)
    target = os.path.realpath(path)
    if os.path.dirname(target) != root or os.path.basename(target) != RUN_NAME:
        raise RuntimeError(f"Refusing to clear unexpected output directory: {target}")
    if RUN_NAME not in ('RUN_Descriptor Only Training', 'RUN_Graph Only Training', 'RUN_Graph and Descriptor Training', 'RUN_Graph and SMILES Training', 'RUN_SMILES Only Training'):
        raise RuntimeError(f"Refusing to clear unexpected run name: {RUN_NAME}")
    if os.path.isdir(target):
        print(f"Removing previous formal result directory: {target}")
        shutil.rmtree(target)

# ------5. --------
LOSS_PEC50_WEIGHT = 0.5
LOSS_EFFICACY_WEIGHT = 0.5
SMOOTH_L1_BETA = 0.2
EFFICACY_PSEUDO_HUBER_DELTA = 0.5

# ------5.1. --------

ENABLE_EFFICACY_RANKING_LOSS = True
EFFICACY_RANKING_LOSS_WEIGHT = 0.2
EFFICACY_RANKING_MIN_TARGET_GAP = 0.20
EFFICACY_RANKING_TEMPERATURE = 1.0

# ------5.2. --------
ENABLE_EFFICACY_TAIL_WEIGHT = False
TAIL_WEIGHT_Q80 = 1.0
TAIL_WEIGHT_Q90 = 1.35
FINAL_EFF_WEIGHT_MAX = 1.5

# ------6. --------
SCORE_WEIGHT_SPEARMAN = 0.5
SCORE_WEIGHT_CCC = 0.5

# ------6.1. --------

PEC50_SCORE_SPEARMAN_WEIGHT = 0.5
PEC50_SCORE_CCC_WEIGHT = 0.5

EFF_SCORE_SPEARMAN_WEIGHT = 0.6
EFF_SCORE_CCC_WEIGHT = 0.4

COMBINED_PEC50_WEIGHT = 0.5
COMBINED_EFFICACY_WEIGHT = 0.5

PEC50_SCORE_MAX_DROP = 0.02
PEC50_MAE_MAX_INCREASE_RATIO = 0.05
CHECKPOINT_MIN_DELTA = 1e-4

# ------6.2. --------
ENABLE_GRADIENT_DIAGNOSTICS = True
GRAD_DIAG_INTERVAL = 10
GRAD_DIAG_MAX_BATCHES = 3
GRAD_DIAG_EPS = 1e-12
CONSOLE_LOG_INTERVAL = 20

# ------7. --------
USE_WARMUP = True
WARMUP_EPOCHS = 100
WARMUP_START_FACTOR = 0.25

USE_SCHEDULER = True
SCHEDULER_PATIENCE = 60
SCHEDULER_FACTOR = 0.5

EARLY_STOP = True
EARLY_STOP_PATIENCE = 80
EARLY_STOP_START_EPOCH = 200
# ===============================================================

print(f"Using device: {DEVICE}")

def safe_save_state_dict(state_dict, save_path, retries=5, delay=0.5):

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    tmp_path = f"{save_path}.tmp.{os.getpid()}"
    last_error = None
    for attempt in range(retries):
        try:
            torch.save(state_dict, tmp_path)
            os.replace(tmp_path, save_path)
            return
        except Exception as exc:
            last_error = exc
            try:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
            except Exception:
                pass
            time.sleep(delay * (attempt + 1))
    raise last_error

# ===============================================================
def set_all_seeds(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# ===============================================================
def concordance_correlation_coefficient(y_true, y_pred):
    if len(y_true) < 2 or len(y_pred) < 2:
        return 0.0

    mean_true = np.mean(y_true)
    mean_pred = np.mean(y_pred)
    var_true = np.var(y_true)
    var_pred = np.var(y_pred)
    sd_true = np.std(y_true)
    sd_pred = np.std(y_pred)
    if sd_true < 1e-12 or sd_pred < 1e-12:
        return 0.0

    rho = np.corrcoef(y_true, y_pred)[0][1]
    if not np.isfinite(rho):
        return 0.0

    numerator = 2 * rho * sd_true * sd_pred
    denominator = var_true + var_pred + (mean_true - mean_pred) ** 2
    if denominator < 1e-12:
        return 0.0

    return safe_metric_value(numerator / denominator)

def safe_metric_value(value):
    value = float(value)
    return value if np.isfinite(value) else 0.0

def safe_spearman(y_true, y_pred):
    value = spearmanr(y_true, y_pred)[0]
    return safe_metric_value(value)

# ===============================================================
class WarmupScheduler:
    def __init__(self, optimizer, warmup_epochs=WARMUP_EPOCHS, base_lr=INITIAL_LR, start_factor=WARMUP_START_FACTOR):
        self.optimizer = optimizer
        self.warmup_epochs = warmup_epochs
        self.base_lr = base_lr
        self.start_factor = start_factor
        self.current_epoch = 0
        for group in optimizer.param_groups:
            group['lr'] = base_lr * start_factor

    def step(self):
        self.current_epoch += 1
        if self.current_epoch <= self.warmup_epochs:
            progress = self.current_epoch / self.warmup_epochs
            lr_scale = self.start_factor + progress * (1.0 - self.start_factor)
            for group in self.optimizer.param_groups:
                group['lr'] = self.base_lr * lr_scale

# ===============================================================
class SmilesTokenizer:
    def __init__(self, max_len=MAX_SMILES_LEN):
        self.max_len = max_len
        self.chars = ["<pad>", "<unk>", "C", "c", "N", "n", "O", "o", "S", "s", "F", "Cl", "Br", "I",
                      "P", "=", "#", "(", ")", "[", "]", "1", "2", "3", "4", "5", "6", "7", "8", "9", "0",
                      "+", "-", ".", "@", "/", "\\"]
        self.vocab = {c: i for i, c in enumerate(self.chars)}
        self.vocab_size = len(self.chars)
        self.multi_char_tokens = sorted(
            [c for c in self.chars if len(c) > 1 and not c.startswith("<")],
            key=len,
            reverse=True
        )

    def encode(self, smiles):

        vec = []
        i = 0
        while i < len(smiles):
            matched = None
            for token in self.multi_char_tokens:
                if smiles.startswith(token, i):
                    matched = token
                    break
            if matched is not None:
                vec.append(self.vocab.get(matched, self.vocab["<unk>"]))
                i += len(matched)
            else:
                vec.append(self.vocab.get(smiles[i], self.vocab["<unk>"]))
                i += 1
        if len(vec) > self.max_len:
            vec = vec[:self.max_len]
        else:
            vec += [self.vocab["<pad>"]] * (self.max_len - len(vec))
        return vec

tokenizer = SmilesTokenizer()

# ===============================================================
DATA_FILE = ensure_derived_input_file()
if env_bool("ARE_DERIVE_INPUT_ONLY", False):
    print(f"Derived input prepared; exiting before training because ARE_DERIVE_INPUT_ONLY=1: {DATA_FILE}")
    sys.exit(0)
if not os.path.isfile(DATA_FILE):
    raise FileNotFoundError(f"31 00data protocol input file is missing: {DATA_FILE}")

df = pd.read_csv(DATA_FILE)
required_input_columns = {
    "SMILES", PEC50_COL, EFFICACY_LOG_COL, POTENCY_COL, EFFICACY_COL,
    "split", SAMPLE_WEIGHT_COL,
}
missing_input_columns = sorted(required_input_columns.difference(df.columns))
if missing_input_columns:
    raise ValueError(f"Missing required columns in 31 00data protocol input: {missing_input_columns}")
if len(df) != EXPECTED_ROW_COUNT:
    raise ValueError(f"Expected {EXPECTED_ROW_COUNT} rows, found {len(df)} in {DATA_FILE}")
if df[list(required_input_columns)].isna().any().any():
    bad_columns = df[list(required_input_columns)].columns[
        df[list(required_input_columns)].isna().any()
    ].tolist()
    raise ValueError(f"Null values found in required experiment 29 columns: {bad_columns}")

observed_split_counts = {
    str(name): int(count)
    for name, count in df["split"].astype(str).str.lower().value_counts().to_dict().items()
}
if observed_split_counts != EXPECTED_SPLIT_COUNTS:
    raise ValueError(
        f"Unexpected split counts for {SPLIT_SCHEME}: "
        f"expected {EXPECTED_SPLIT_COUNTS}, found {observed_split_counts}"
    )
if "split_scheme" in df.columns:
    observed_schemes = sorted(df["split_scheme"].dropna().astype(str).unique().tolist())
    if observed_schemes != [SPLIT_SCHEME]:
        raise ValueError(
            f"Split scheme column does not match this dedicated script: {observed_schemes}"
        )

input_provenance = {
    "program": os.path.abspath(__file__),
    "model_variant": MODEL_VARIANT,
    "input_ablation_mode": INPUT_ABLATION_MODE,
    "split_scheme": SPLIT_SCHEME,
    "data_file": os.path.abspath(DATA_FILE),
    "data_file_sha256": file_sha256(DATA_FILE),
    "row_count": int(len(df)),
    "split_counts": observed_split_counts,
    "pEC50_min": float(pd.to_numeric(df[PEC50_COL], errors="raise").min()),
    "pEC50_max": float(pd.to_numeric(df[PEC50_COL], errors="raise").max()),
    "Efficacy_log_min": float(pd.to_numeric(df[EFFICACY_LOG_COL], errors="raise").min()),
    "Efficacy_log_max": float(pd.to_numeric(df[EFFICACY_LOG_COL], errors="raise").max()),
    "Efficacy_min": float(pd.to_numeric(df[EFFICACY_COL], errors="raise").min()),
    "Efficacy_max": float(pd.to_numeric(df[EFFICACY_COL], errors="raise").max()),
    "sample_weight_col": SAMPLE_WEIGHT_COL,
    "train_seeds": TRAIN_SEEDS,
    "started_at_utc": datetime.now(timezone.utc).isoformat(),
}
print(
    f"Validated 31 00data protocol input: {SPLIT_SCHEME}, "
    f"rows={len(df)}, splits={observed_split_counts}, "
    f"sha256={input_provenance['data_file_sha256']}"
)
if SAMPLE_WEIGHT_COL not in df.columns:
    raise ValueError(
        f"Required weight column {SAMPLE_WEIGHT_COL!r} is absent from {DATA_FILE}. "
        "Experiment 30 forbids silent fallback because legacy and train-only "
        "weights are separate experimental conditions."
    )
id_column = 'Compound_ID' if 'Compound_ID' in df.columns else ('ID' if 'ID' in df.columns else None)
has_assay_family_metadata = ASSAY_FAMILY_COL in df.columns
has_sample_weight = SAMPLE_WEIGHT_COL in df.columns
data_columns = ['SMILES', PEC50_COL, EFFICACY_LOG_COL, POTENCY_COL, EFFICACY_COL]
split_metadata_columns = [
    "split", "split_scheme", "group_id", "source_row_index",
    "canonical_smiles", "sample_weight_legacy", "sample_weight_train_only",
    "sample_weight_reason_train_only", "train_efficacy_q90",
]
data_columns.extend([col for col in split_metadata_columns if col in df.columns])
if has_assay_family_metadata:
    data_columns.append(ASSAY_FAMILY_COL)
if has_sample_weight:
    data_columns.append(SAMPLE_WEIGHT_COL)
available_quality_metadata_cols = [col for col in QUALITY_METADATA_COLS if col in df.columns]
data_columns.extend([col for col in available_quality_metadata_cols if col not in data_columns])
if id_column is not None:
    data_columns.append(id_column)
data_columns = list(dict.fromkeys(data_columns))
df = df[data_columns].dropna(subset=['SMILES', PEC50_COL, EFFICACY_LOG_COL]).reset_index(drop=True)
print(f"Total compounds: {len(df)}")

if has_assay_family_metadata:
    assay_family_values = sorted(df[ASSAY_FAMILY_COL].astype(str).unique())
    print(f"Assay families kept only for analysis: {assay_family_values}")

pEC50 = df[PEC50_COL].values.astype(np.float32)
efficacy_log = df[EFFICACY_LOG_COL].values.astype(np.float32)
if has_sample_weight:
    df[SAMPLE_WEIGHT_COL] = (
        pd.to_numeric(df[SAMPLE_WEIGHT_COL], errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
        .fillna(1.0)
        .clip(lower=0.0)
    )
else:
    df[SAMPLE_WEIGHT_COL] = 1.0
sample_weight = df[SAMPLE_WEIGHT_COL].values.astype(np.float32)

print("Labels loaded. Train-only normalization will be fitted after split.")

# ===============================================================
global_feature_names = [name for name, _ in Descriptors._descList]
mol_features_list = []

DESCRIPTOR_VARIANCE_EPS = 1e-8
DESCRIPTOR_CORR_THRESHOLD = 0.95

def count_phenol_groups(mol):

    count = 0
    for atom in mol.GetAtoms():
        if atom.GetSymbol() == 'O' and atom.GetDegree() == 1 and atom.GetTotalNumHs() > 0:
            neigh = atom.GetNeighbors()
            if neigh and neigh[0].GetIsAromatic() and neigh[0].GetSymbol() == 'C':
                count += 1
    return count

def get_phenolic_carbon_indices(mol):
    indices = set()
    for atom in mol.GetAtoms():
        if atom.GetSymbol() == 'O' and atom.GetDegree() == 1 and atom.GetTotalNumHs() > 0:
            neigh = atom.GetNeighbors()
            if neigh and neigh[0].GetIsAromatic() and neigh[0].GetSymbol() == 'C':
                indices.add(neigh[0].GetIdx())
    return indices

def count_catechol_groups(mol):

    phenolic_carbons = get_phenolic_carbon_indices(mol)
    count = 0
    for bond in mol.GetBonds():
        begin_idx = bond.GetBeginAtomIdx()
        end_idx = bond.GetEndAtomIdx()
        if bond.GetIsAromatic() and begin_idx in phenolic_carbons and end_idx in phenolic_carbons:
            count += 1
    return count

def count_smarts_matches(mol, smarts_list):
    total = 0

    total = 0
    for smarts in smarts_list:
        pattern = Chem.MolFromSmarts(smarts)
        if pattern is None:
            return np.nan
        total += len(mol.GetSubstructMatches(pattern))
    return total

def count_atoms_by_symbols(mol, symbols):
    return sum(1 for atom in mol.GetAtoms() if atom.GetSymbol() in symbols)

def calc_conjugated_ratio(mol):
    n_atoms = mol.GetNumAtoms()
    conjugated_atoms = set()
    for bond in mol.GetBonds():
        if bond.GetIsConjugated():
            conjugated_atoms.add(bond.GetBeginAtomIdx())
            conjugated_atoms.add(bond.GetEndAtomIdx())
    return len(conjugated_atoms) / n_atoms if n_atoms > 0 else 0.0

def calc_aromatic_atom_ratio(mol):
    n_atoms = mol.GetNumAtoms()
    aromatic_atom_count = sum(1 for atom in mol.GetAtoms() if atom.GetIsAromatic())
    return aromatic_atom_count / n_atoms if n_atoms > 0 else 0.0

def safe_descriptor_value(fn, mol_raw, mol_h):
    try:
        value = fn(mol_raw, mol_h)
        return float(value) if value is not None else np.nan
    except Exception:
        return np.nan

DESCRIPTOR_FUNCTIONS = {
    name: (lambda mol, mol_h, fn=fn: fn(mol))
    for name, fn in Descriptors._descList
}

# ===============================================================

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
    "ARE_phenol_count": lambda mol, mol_h: count_phenol_groups(mol),
    "ARE_catechol_count": lambda mol, mol_h: count_catechol_groups(mol),
    "ARE_conjugated_ratio": lambda mol, mol_h: calc_conjugated_ratio(mol),
    "ARE_aromatic_atom_ratio": lambda mol, mol_h: calc_aromatic_atom_ratio(mol),
    "ARE_michael_acceptor_count": lambda mol, mol_h: count_michael_acceptor_groups(mol),
    "ARE_quinone_like_count": lambda mol, mol_h: count_quinone_like_groups(mol),
    "ARE_epoxide_count": lambda mol, mol_h: count_epoxide_groups(mol),
    "ARE_isothiocyanate_count": lambda mol, mol_h: count_isothiocyanate_groups(mol),
    "ARE_aldehyde_count": lambda mol, mol_h: count_aldehyde_groups(mol),
    "ARE_reactive_electrophile_count": lambda mol, mol_h: count_reactive_electrophile_groups(mol),
}
DESCRIPTOR_FUNCTIONS.update(ARE_DESCRIPTOR_FUNCTIONS)
global_feature_names = global_feature_names + list(ARE_DESCRIPTOR_FUNCTIONS.keys())

print("Calculating global molecular descriptors...")
for row_idx, smi in enumerate(df['SMILES']):
    try:
        mol_raw = Chem.MolFromSmiles(smi)
        if mol_raw is None:
            mol_features_list.append([np.nan] * len(global_feature_names))
            continue
        mol_h = Chem.AddHs(mol_raw)
        mol_features_list.append([
            safe_descriptor_value(DESCRIPTOR_FUNCTIONS[name], mol_raw, mol_h)
            for name in global_feature_names
        ])
    except Exception as e:
        print(f"[Descriptor failed] row_idx={row_idx}, smiles={smi}, error={repr(e)}")
        mol_features_list.append([np.nan] * len(global_feature_names))

mol_features_array = np.array(mol_features_list, dtype=np.float32)
print(f"Global descriptors calculated before train-only selection! Shape: {mol_features_array.shape}")

# ===============================================================
data_list = []
metadata_list = []
skipped = 0
print("Building graph data...")

def metadata_value(row_idx, column_name, default=""):

    if column_name not in df.columns:
        return default
    value = df.loc[row_idx, column_name]
    if pd.isna(value):
        return default
    return value

for i, smi in enumerate(df['SMILES']):
    try:

        row_idx = i
        mol_raw = Chem.MolFromSmiles(smi)
        if mol_raw is None:
            skipped += 1
            continue
        canonical_smiles = Chem.MolToSmiles(mol_raw, canonical=True)
        mol = mol_raw

        if mol.GetNumBonds() == 0:
            skipped += 1
            continue

        atom_features = []
        for atom in mol.GetAtoms():

            chiral_tag = atom.GetChiralTag()
            if chiral_tag == Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CW:
                chi_val = 1.0
            elif chiral_tag == Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CCW:
                chi_val = 2.0
            else:
                chi_val = 0.0

            atom_features.append([
                atom.GetAtomicNum(),
                atom.GetDegree(),
                atom.GetFormalCharge(),
                float(atom.GetHybridization()),
                int(atom.GetIsAromatic()),
                atom.GetTotalNumHs(),
                chi_val
            ])
        x = torch.tensor(atom_features, dtype=torch.float)

        edge_index_list = []
        edge_attr_list = []
        for bond in mol.GetBonds():
            i = bond.GetBeginAtomIdx()
            j = bond.GetEndAtomIdx()

            stereo = bond.GetStereo()
            if stereo == Chem.rdchem.BondStereo.STEREOZ:
                stereo_val = 1.0
            elif stereo == Chem.rdchem.BondStereo.STEREOE:
                stereo_val = 2.0
            else:
                stereo_val = 0.0

            bond_feat = [
                bond.GetBondTypeAsDouble(),
                float(bond.GetIsConjugated()),
                float(bond.GetIsAromatic()),
                float(bond.IsInRing()),
                stereo_val
            ]
            edge_index_list.extend([[i, j], [j, i]])
            edge_attr_list.extend([bond_feat, bond_feat])

        edge_index = torch.tensor(edge_index_list, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(edge_attr_list, dtype=torch.float)

        smiles_tensor = torch.tensor(tokenizer.encode(smi), dtype=torch.long)

        data = Data(
            x=x,
            edge_index=edge_index,
            edge_attr=edge_attr,
            y_pec50=torch.tensor(pEC50[row_idx], dtype=torch.float),
            y_eff=torch.tensor(efficacy_log[row_idx], dtype=torch.float),
            sample_weight=torch.tensor(sample_weight[row_idx], dtype=torch.float),
            tail_weight=torch.tensor(1.0, dtype=torch.float),
            final_eff_weight=torch.tensor(sample_weight[row_idx], dtype=torch.float),
            mol_features=torch.tensor(mol_features_array[row_idx], dtype=torch.float).unsqueeze(0),
            smiles=smiles_tensor.unsqueeze(0)
        )
        data_list.append(data)
        compound_id = ""
        if id_column is not None and not pd.isna(df.loc[row_idx, id_column]):
            compound_id = df.loc[row_idx, id_column]
        metadata_list.append({
            "Compound_ID": compound_id,
            "SMILES": smi,
            "Potency_average": float(df.loc[row_idx, POTENCY_COL]),
            "Efficacy_average": float(df.loc[row_idx, EFFICACY_COL]),
            "pEC50": float(pEC50[row_idx]),
            "assay_family": str(df.loc[row_idx, ASSAY_FAMILY_COL]) if has_assay_family_metadata else "",
            "sample_weight": float(sample_weight[row_idx]),
            "tail_weight": 1.0,
            "final_eff_weight": float(sample_weight[row_idx]),
            "row_idx": row_idx,
            "split_key": canonical_smiles
        })
        for split_col in split_metadata_columns:
            if split_col in df.columns:
                metadata_list[-1][split_col] = metadata_value(row_idx, split_col)
        for quality_col in QUALITY_METADATA_COLS:
            metadata_list[-1][quality_col] = metadata_value(row_idx, quality_col)
    except Exception as e:
        skipped += 1
        print(f"[Graph build failed] row_idx={row_idx}, smiles={smi}, error={repr(e)}")

print(f"Successfully built {len(data_list)} graphs, skipped {skipped} molecules.")

paired_data = list(zip(data_list, metadata_list))
split_rng = random.Random(SPLIT_SEED)

def split_by_smiles_group(paired_items, train_ratio=0.8, val_ratio=0.1):

    groups = {}
    for data, meta in paired_items:
        groups.setdefault(meta["split_key"], []).append((data, meta))

    grouped_items = list(groups.values())
    split_rng.shuffle(grouped_items)

    total_count = len(paired_items)
    n_train_target = int(train_ratio * total_count)
    n_val_target = int(val_ratio * total_count)

    train_items, val_items, test_items = [], [], []
    for group in grouped_items:
        if len(train_items) + len(group) <= n_train_target or len(train_items) == 0:
            train_items.extend(group)
        elif len(val_items) + len(group) <= n_val_target or len(val_items) == 0:
            val_items.extend(group)
        else:
            test_items.extend(group)

    return train_items, val_items, test_items

def split_from_frozen_manifest(paired_items):
    partitions = {"train": [], "val": [], "test": []}
    for item in paired_items:
        split_name = str(item[1].get("split", "")).strip().lower()
        if split_name not in partitions:
            raise ValueError(
                f"Frozen split column contains {split_name!r}; expected train/val/test."
            )
        partitions[split_name].append(item)
    if any(len(partitions[name]) == 0 for name in partitions):
        raise ValueError(
            f"Frozen split has an empty partition: "
            f"{ {name: len(items) for name, items in partitions.items()} }"
        )
    return partitions["train"], partitions["val"], partitions["test"]

if "split" in df.columns:
    train_items, val_items, test_items = split_from_frozen_manifest(paired_data)
    print(f"Using frozen split manifest from DATA_FILE: scheme={SPLIT_SCHEME}")
else:
    train_items, val_items, test_items = split_by_smiles_group(paired_data)
    print("WARNING: DATA_FILE has no split column; using legacy random grouped split.")

def apply_train_label_permutation_sanity(train_items):

    if not SANITY_PERMUTE_TRAIN_LABELS:
        return
    rng = np.random.default_rng(LABEL_PERMUTATION_SEED)
    pec50_values = np.array([float(data.y_pec50) for data, _ in train_items], dtype=np.float32)
    eff_values = np.array([float(data.y_eff) for data, _ in train_items], dtype=np.float32)
    perm_p = rng.permutation(len(train_items))
    perm_e = rng.permutation(len(train_items))
    for i, (data, meta) in enumerate(train_items):
        data.y_pec50 = torch.tensor(float(pec50_values[perm_p[i]]), dtype=torch.float)
        data.y_eff = torch.tensor(float(eff_values[perm_e[i]]), dtype=torch.float)
        meta["sanity_train_label_permuted"] = True
        meta["original_pEC50_before_permutation"] = float(meta["pEC50"])
        meta["original_Efficacy_log_before_permutation"] = float(np.log1p(meta["Efficacy_average"]))

apply_train_label_permutation_sanity(train_items)

train_data = [item[0] for item in train_items]
val_data = [item[0] for item in val_items]
test_data = [item[0] for item in test_items]
train_metadata = [item[1] for item in train_items]
val_metadata = [item[1] for item in val_items]
test_metadata = [item[1] for item in test_items]
data_list = train_data + val_data + test_data
metadata_list = train_metadata + val_metadata + test_metadata

train_eff_values_for_tail = np.array(
    [float(meta["Efficacy_average"]) for meta in train_metadata],
    dtype=np.float32
)
train_eff_q80 = float(np.quantile(train_eff_values_for_tail, 0.80))
train_eff_q90 = float(np.quantile(train_eff_values_for_tail, 0.90))

def efficacy_bin_by_train_threshold(efficacy_value):

    value = float(efficacy_value)
    if value < train_eff_q80:
        return "below_q80"
    if value < train_eff_q90:
        return "q80_to_q90"
    return "above_q90"

def tail_weight_for_efficacy(efficacy_value):
    if not ENABLE_EFFICACY_TAIL_WEIGHT:
        return 1.0
    value = float(efficacy_value)
    if value >= train_eff_q90:
        return float(TAIL_WEIGHT_Q90)
    if value >= train_eff_q80:
        return float(TAIL_WEIGHT_Q80)
    return 1.0

def apply_tail_weights(items):
    for data, meta in items:
        tail_weight = tail_weight_for_efficacy(meta["Efficacy_average"])
        base_weight = float(meta["sample_weight"]) if USE_SAMPLE_WEIGHT_FOR_EFFICACY_LOSS else 1.0
        final_eff_weight = min(base_weight * tail_weight, float(FINAL_EFF_WEIGHT_MAX))
        data.tail_weight = torch.tensor(tail_weight, dtype=torch.float)
        data.final_eff_weight = torch.tensor(final_eff_weight, dtype=torch.float)
        meta["tail_weight"] = float(tail_weight)
        meta["final_eff_weight"] = float(final_eff_weight)
        meta["eff_loss_weight_source"] = "sample_weight" if USE_SAMPLE_WEIGHT_FOR_EFFICACY_LOSS else "unit_weight"
        meta["eff_bin_by_train_threshold"] = efficacy_bin_by_train_threshold(meta["Efficacy_average"])

def apply_train_only_sample_weight_shuffle(train_items):

    if not SHUFFLE_SAMPLE_WEIGHT_WITHIN_TRAIN:
        return
    rng = np.random.default_rng(SAMPLE_WEIGHT_SHUFFLE_SEED)
    shuffled = np.array([float(data.final_eff_weight) for data, _ in train_items], dtype=np.float32)
    rng.shuffle(shuffled)
    for weight, (data, meta) in zip(shuffled, train_items):
        data.final_eff_weight = torch.tensor(float(weight), dtype=torch.float)
        meta["final_eff_weight"] = float(weight)
        meta["eff_loss_weight_source"] = "train_only_shuffled_final_eff_weight"

apply_tail_weights(train_items)
apply_tail_weights(val_items)
apply_tail_weights(test_items)
apply_train_only_sample_weight_shuffle(train_items)
print(
    f"Efficacy train-only quantiles for diagnostics/tail weights -> "
    f"Q80: {train_eff_q80:.3f}, Q90: {train_eff_q90:.3f}, "
    f"tail_weight_enabled={ENABLE_EFFICACY_TAIL_WEIGHT}"
)

def stack_raw_mol_features(items):
    return np.vstack([
        data.mol_features.numpy().reshape(1, -1) for data, _ in items
    ]).astype(np.float32)

def fit_train_only_normalization(train_items):

    train_pec50 = np.array([float(data.y_pec50) for data, _ in train_items], dtype=np.float32)
    train_eff = np.array([float(data.y_eff) for data, _ in train_items], dtype=np.float32)
    train_mol_features = stack_raw_mol_features(train_items)

    fitted_mean_pec50 = float(train_pec50.mean())
    fitted_std_pec50 = float(train_pec50.std() + 1e-8)
    fitted_mean_eff = float(train_eff.mean())
    fitted_std_eff = float(train_eff.std() + 1e-8)
    finite_mask = np.isfinite(train_mol_features).all(axis=0)
    train_feature_mean_all = np.full(train_mol_features.shape[1], np.nan, dtype=np.float32)
    train_feature_variance_all = np.full(train_mol_features.shape[1], np.nan, dtype=np.float32)
    finite_indices = np.where(finite_mask)[0]
    if len(finite_indices) > 0:
        finite_train_features = train_mol_features[:, finite_indices]
        train_feature_mean_all[finite_indices] = finite_train_features.mean(axis=0)
        train_feature_variance_all[finite_indices] = finite_train_features.var(axis=0)

    variance_mask = train_feature_variance_all > DESCRIPTOR_VARIANCE_EPS
    variance_indices = np.where(finite_mask & variance_mask)[0]
    if len(variance_indices) == 0:
        raise ValueError("No molecular descriptors left after train-only finite and near-zero variance filtering.")

    train_features_after_variance = train_mol_features[:, variance_indices]
    feature_names_after_variance = [global_feature_names[i] for i in variance_indices]
    if train_features_after_variance.shape[1] <= 1:
        corr_keep_mask = np.ones(train_features_after_variance.shape[1], dtype=bool)
        corr_for_filter = np.eye(train_features_after_variance.shape[1], dtype=np.float32)
    else:

        corr_for_filter = np.corrcoef(train_features_after_variance, rowvar=False)
        corr_for_filter = np.nan_to_num(corr_for_filter, nan=0.0, posinf=0.0, neginf=0.0)
        corr_keep_mask = np.ones(train_features_after_variance.shape[1], dtype=bool)

    removed_correlated = []
    for i in range(train_features_after_variance.shape[1]):
        if not corr_keep_mask[i]:
            continue
        high_corr = np.where(np.abs(corr_for_filter[i, i + 1:]) > DESCRIPTOR_CORR_THRESHOLD)[0] + i + 1
        for j in high_corr:
            if corr_keep_mask[j]:
                removed_correlated.append({
                    "index": int(variance_indices[j]),
                    "name": feature_names_after_variance[j],
                    "correlated_with_index": int(variance_indices[i]),
                    "correlated_with_name": feature_names_after_variance[i],
                    "pearson_r": float(corr_for_filter[i, j])
                })
            corr_keep_mask[j] = False

    selected_indices = variance_indices[corr_keep_mask]
    if len(selected_indices) == 0:
        raise ValueError("No molecular descriptors left after train-only correlation filtering.")

    removed_nonfinite = [
        {"index": int(i), "name": global_feature_names[i]}
        for i in np.where(~finite_mask)[0]
    ]
    removed_low_variance = [
        {
            "index": int(i),
            "name": global_feature_names[i],
            "train_variance": float(train_feature_variance_all[i])
        }
        for i in np.where(finite_mask & ~variance_mask)[0]
    ]

    selected_train_features = train_mol_features[:, selected_indices]
    selected_feature_names = [global_feature_names[i] for i in selected_indices]
    fitted_global_mean = selected_train_features.mean(axis=0, keepdims=True)
    fitted_global_std = selected_train_features.std(axis=0, keepdims=True) + 1e-8

    descriptor_corr_df = pd.DataFrame(selected_train_features, columns=selected_feature_names).corr(method="pearson")
    descriptor_corr_df = descriptor_corr_df.replace([np.inf, -np.inf], np.nan).fillna(0.0)

    return (
        fitted_mean_pec50, fitted_std_pec50,
        fitted_mean_eff, fitted_std_eff,
        fitted_global_mean.astype(np.float32), fitted_global_std.astype(np.float32),
        selected_indices.astype(np.int64), selected_feature_names,
        train_feature_mean_all.astype(np.float32), train_feature_variance_all.astype(np.float32),
        descriptor_corr_df.values.astype(np.float32), removed_nonfinite, removed_low_variance,
        removed_correlated, int(len(finite_indices)), int(len(variance_indices)), int(len(selected_indices))
    )

(
    mean_pec50, std_pec50,
    mean_eff, std_eff,
    global_mean, global_std,
    selected_global_feature_indices, selected_global_feature_names,
    descriptor_train_mean_all, descriptor_train_variance_all,
    descriptor_train_correlation, removed_nonfinite_descriptors, removed_low_variance_descriptors,
    removed_correlated_descriptors, n_descriptors_after_finite, n_descriptors_after_variance, n_descriptors_after_corr
) = fit_train_only_normalization(train_items)

def apply_train_only_normalization(items):
    for data, _ in items:
        data.y_pec50 = torch.tensor((float(data.y_pec50) - mean_pec50) / std_pec50, dtype=torch.float)
        data.y_eff = torch.tensor((float(data.y_eff) - mean_eff) / std_eff, dtype=torch.float)
        mol_features = data.mol_features.numpy()[:, selected_global_feature_indices]

        mol_features = np.where(np.isfinite(mol_features), mol_features, global_mean)
        data.mol_features = torch.tensor((mol_features - global_mean) / global_std, dtype=torch.float)

apply_train_only_normalization(train_items)
apply_train_only_normalization(val_items)
apply_train_only_normalization(test_items)

raw_global_feature_names = global_feature_names
global_feature_names = selected_global_feature_names
GLOBAL_FEATURE_DIM = len(global_feature_names)

print(f"pEC50 train-only -> mean: {mean_pec50:.3f}, std: {std_pec50:.3f}")
print(f"Efficacy train-only -> mean: {mean_eff:.3f}, std: {std_eff:.3f}")
print(
    "Descriptor train-only selection: "
    f"input={len(raw_global_feature_names)}, "
    f"after_finite={n_descriptors_after_finite}, "
    f"after_variance={n_descriptors_after_variance}, "
    f"after_corr={n_descriptors_after_corr}, "
    f"removed_nonfinite={len(removed_nonfinite_descriptors)}, "
    f"removed_low_variance={len(removed_low_variance_descriptors)}, "
    f"removed_correlated={len(removed_correlated_descriptors)}"
)
print(f"Split sizes: train={len(train_data)}, val={len(val_data)}, test={len(test_data)}")

class MolDataset(InMemoryDataset):
    def __init__(self, data_list):
        super().__init__(".", None, None, None)
        self.data, self.slices = self.collate(data_list)

train_dataset = MolDataset(train_data)
val_dataset = MolDataset(val_data)
test_dataset = MolDataset(test_data)

# ===============================================================
class UltimateGNN(nn.Module):
    def __init__(self, embedding_size=EMBEDDING_SIZE):
        super().__init__()
        self.embedding_size = embedding_size
        self.model_variant = MODEL_VARIANT
        self.input_ablation_mode = INPUT_ABLATION_MODE
        self.active_branches = set(ACTIVE_BRANCHES)
        self.atom_emb = nn.Embedding(VOCAB_SIZE_ATOM, embedding_size)

        self.feat_lin = nn.Linear(6, embedding_size)

        self.bond_emb = nn.Linear(5, embedding_size)
        conv_class = GINConv if self.model_variant == "gin_only" else GINEConv

        def make_conv():
            mlp = nn.Sequential(
                nn.Linear(embedding_size, embedding_size * 2),
                nn.ReLU(),
                nn.Linear(embedding_size * 2, embedding_size),
            )
            return conv_class(mlp)

        self.conv1 = make_conv()
        self.conv2 = make_conv()
        self.conv3 = make_conv()
        self.graph_ln = nn.LayerNorm(embedding_size)
        self.graph_dropout = nn.Dropout(DROPOUT_RATE)

        self.smiles_emb = nn.Embedding(tokenizer.vocab_size, embedding_size)
        self.smiles_lstm = nn.LSTM(embedding_size, embedding_size, batch_first=True, bidirectional=True)
        self.smiles_ln = nn.LayerNorm(embedding_size * 2)
        self.smiles_dropout = nn.Dropout(DROPOUT_RATE)
        self.smiles_pad_idx = tokenizer.vocab["<pad>"]
        self.smiles_repr_dim = embedding_size * 2

        self.global_proj = nn.Sequential(
            nn.Linear(GLOBAL_FEATURE_DIM, embedding_size // 2),
            nn.ReLU(),
            nn.LayerNorm(embedding_size // 2),
            nn.Dropout(DROPOUT_RATE),
            nn.Linear(embedding_size // 2, embedding_size),
            nn.ReLU(),
            nn.LayerNorm(embedding_size),
            nn.Dropout(DROPOUT_RATE),
        )

        self.head_input_size = (
            embedding_size if self.model_variant in {"gine_only", "gin_only"}
            else embedding_size * 5
        )
        head_input_size = self.head_input_size
        self.head_pec50 = nn.Sequential(
            nn.Linear(head_input_size, 128),
            nn.ReLU(),
            nn.Dropout(DROPOUT_RATE),
            nn.Linear(128, 1),
        )
        self.head_efficacy = nn.Sequential(
            nn.Linear(head_input_size, 128),
            nn.ReLU(),
            nn.Dropout(DROPOUT_RATE),
            nn.Linear(128, 1),
        )

    def encode_graph(self, x, edge_index, edge_attr, batch):
        if edge_attr.size(0) == 0:
            edge_attr = torch.zeros((1, 5), device=x.device)
            edge_index = torch.tensor([[0], [0]], device=x.device).long()
        atom_types = torch.clamp(x[:, 0].long(), 0, VOCAB_SIZE_ATOM - 1)
        hidden = self.atom_emb(atom_types) + self.feat_lin(x[:, 1:].float())
        if self.model_variant == "gin_only":
            hidden = F.relu(self.conv1(hidden, edge_index))
            hidden = F.relu(self.conv2(hidden, edge_index))
            hidden = F.relu(self.conv3(hidden, edge_index))
        else:
            embedded_edges = self.bond_emb(edge_attr)
            hidden = F.relu(self.conv1(hidden, edge_index, embedded_edges))
            hidden = F.relu(self.conv2(hidden, edge_index, embedded_edges))
            hidden = F.relu(self.conv3(hidden, edge_index, embedded_edges))
        graph_emb = global_add_pool(hidden, batch)
        return self.graph_dropout(self.graph_ln(graph_emb))

    def encode_smiles(self, smiles):
        tokens = smiles.squeeze(1)
        mask = (tokens != self.smiles_pad_idx).float().unsqueeze(-1)
        encoded = self.smiles_emb(tokens)
        encoded, _ = self.smiles_lstm(encoded)
        encoded = (encoded * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        encoded = self.smiles_dropout(self.smiles_ln(encoded))
        if encoded.size(1) != self.smiles_repr_dim:
            raise ValueError(
                f"SMILES representation mismatch: got {tuple(encoded.shape)}, "
                f"expected [batch_size, {self.smiles_repr_dim}]"
            )
        return encoded

    def forward(self, x, edge_index, edge_attr, batch, mol_features, smiles):
        batch_size = int(mol_features.size(0))
        device = mol_features.device

        graph_emb = (
            self.encode_graph(x, edge_index, edge_attr, batch)
            if "graph" in self.active_branches
            else torch.zeros((batch_size, self.embedding_size), device=device)
        )
        smiles_emb = (
            self.encode_smiles(smiles)
            if "smiles" in self.active_branches
            else torch.zeros((batch_size, self.smiles_repr_dim), device=device)
        )
        descriptor_emb = (
            self.global_proj(mol_features.squeeze(1))
            if "descriptor" in self.active_branches
            else torch.zeros((batch_size, self.embedding_size), device=device)
        )

        self.last_branch_norms = {
            "graph": float(graph_emb.detach().norm().item()),
            "smiles": float(smiles_emb.detach().norm().item()),
            "descriptor": float(descriptor_emb.detach().norm().item()),
        }

        if self.model_variant in {"gine_only", "gin_only"}:
            final = graph_emb
        else:
            final = torch.cat(
                [graph_emb, smiles_emb, descriptor_emb, graph_emb], dim=1
            )
        assert final.size(1) == self.head_input_size, \
            f"final dim mismatch: got {final.size(1)}, expected {self.head_input_size}"

        return self.head_pec50(final).view(-1), self.head_efficacy(final).view(-1)

def run_branch_isolation_smoke_test():

    loader = DataLoader(train_dataset, batch_size=min(4, BATCH_SIZE), shuffle=False)
    batch_data = next(iter(loader)).to(DEVICE)
    model = UltimateGNN().to(DEVICE)
    model.train()

    branch_modules = {
        "graph": [
            model.atom_emb, model.feat_lin, model.bond_emb,
            model.conv1, model.conv2, model.conv3, model.graph_ln,
        ],
        "smiles": [model.smiles_emb, model.smiles_lstm, model.smiles_ln],
        "descriptor": [model.global_proj],
    }
    inactive = sorted(set(branch_modules) - model.active_branches)
    inactive_parameters = {
        f"{branch}.{module_index}.{parameter_name}": parameter
        for branch in inactive
        for module_index, module in enumerate(branch_modules[branch])
        for parameter_name, parameter in module.named_parameters()
    }
    before = {
        name: parameter.detach().cpu().clone()
        for name, parameter in inactive_parameters.items()
    }

    optimizer = torch.optim.AdamW(model.parameters(), lr=INITIAL_LR, weight_decay=WEIGHT_DECAY)
    optimizer.zero_grad(set_to_none=True)
    prediction = model(
        batch_data.x, batch_data.edge_index, batch_data.edge_attr,
        batch_data.batch, batch_data.mol_features, batch_data.smiles,
    )
    branch_norms = dict(model.last_branch_norms)
    smoke_loss = prediction[0].sum() + prediction[1].sum()
    smoke_loss.backward()

    nonzero_disabled_gradients = []
    for name, parameter in inactive_parameters.items():
        if parameter.grad is not None and float(parameter.grad.detach().abs().max().item()) > 0.0:
            nonzero_disabled_gradients.append(name)
    optimizer.step()
    changed_disabled_parameters = [
        name
        for name, parameter in inactive_parameters.items()
        if not torch.equal(before[name], parameter.detach().cpu())
    ]

    zero_norm_failures = [
        branch for branch in inactive if abs(branch_norms.get(branch, float("nan"))) > 0.0
    ]

    model.eval()
    with torch.no_grad():
        original = model(
            batch_data.x, batch_data.edge_index, batch_data.edge_attr,
            batch_data.batch, batch_data.mol_features, batch_data.smiles,
        )
        altered_x = batch_data.x
        altered_edge_attr = batch_data.edge_attr
        altered_smiles = batch_data.smiles
        altered_features = batch_data.mol_features
        if "graph" in inactive:
            altered_x = torch.zeros_like(batch_data.x)
            altered_edge_attr = torch.zeros_like(batch_data.edge_attr)
        if "smiles" in inactive:
            altered_smiles = torch.zeros_like(batch_data.smiles)
        if "descriptor" in inactive:
            altered_features = torch.full_like(batch_data.mol_features, 17.0)
        altered = model(
            altered_x, batch_data.edge_index, altered_edge_attr,
            batch_data.batch, altered_features, altered_smiles,
        )
    max_prediction_change = max(
        float((left - right).abs().max().item())
        for left, right in zip(original, altered)
    )

    report = {
        "status": "pass",
        "model_variant": MODEL_VARIANT,
        "input_ablation_mode": INPUT_ABLATION_MODE,
        "active_branches": sorted(model.active_branches),
        "inactive_branches": inactive,
        "branch_norms": branch_norms,
        "zero_norm_failures": zero_norm_failures,
        "nonzero_disabled_gradients": nonzero_disabled_gradients,
        "changed_disabled_parameters_after_optimizer_step": changed_disabled_parameters,
        "max_prediction_change_after_disabled_input_perturbation": max_prediction_change,
        "prediction_invariance_tolerance": 1e-6,
        "head_input_size": int(model.head_input_size),
    }
    failures = (
        zero_norm_failures
        or nonzero_disabled_gradients
        or changed_disabled_parameters
        or max_prediction_change > 1e-6
    )
    if failures:
        report["status"] = "fail"

    smoke_dir = os.path.join(SAVE_DIR_ROOT, RUN_NAME)
    os.makedirs(smoke_dir, exist_ok=True)
    smoke_path = os.path.join(
        smoke_dir,
        f"branch_isolation_smoke_{MODEL_VARIANT}_{INPUT_ABLATION_MODE}.json",
    )
    with open(smoke_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    if failures:
        raise RuntimeError(f"Branch-isolation smoke test failed: {json.dumps(report, ensure_ascii=False)}")
    print(f"Branch-isolation smoke test passed: {smoke_path}")
    return report

# ===============================================================
results_dir = os.path.join(SAVE_DIR_ROOT, RUN_NAME)
reset_formal_output_directory(results_dir)
os.makedirs(results_dir, exist_ok=True)
input_provenance_path = os.path.join(results_dir, "input_provenance.json")
with open(input_provenance_path, "w", encoding="utf-8") as handle:
    json.dump(input_provenance, handle, ensure_ascii=False, indent=2)
normalization_params_path = os.path.join(results_dir, "normalization_params.json")
split_common_path = os.path.join(results_dir, "split_assignment_common.csv")
summary_path = os.path.join(results_dir, "multi_seed_summary.csv")
assay_family_metrics_summary_path = os.path.join(results_dir, "assay_family_metrics_summary.csv")

def json_float_or_none(value):
    value = float(value)
    return value if np.isfinite(value) else None

def weighted_pseudo_huber_loss(pred, target, sample_weight, delta):

    error = pred - target
    loss_values = delta * delta * (torch.sqrt(1.0 + (error / delta) ** 2) - 1.0)
    weights = sample_weight.view_as(loss_values).to(loss_values.device).float()
    return (loss_values * weights).sum() / weights.sum().clamp_min(1e-8)

def efficacy_pairwise_ranking_loss(pred, target, sample_weight):

    if not ENABLE_EFFICACY_RANKING_LOSS or pred.numel() < 2:
        return pred.sum() * 0.0

    pred = pred.view(-1)
    target = target.view(-1)
    weights = sample_weight.view(-1).to(pred.device).float().clamp_min(0.0)

    target_diff = target.unsqueeze(1) - target.unsqueeze(0)
    pred_diff = pred.unsqueeze(1) - pred.unsqueeze(0)
    pair_mask = torch.triu(
        torch.ones_like(target_diff, dtype=torch.bool), diagonal=1
    ) & (target_diff.abs() >= EFFICACY_RANKING_MIN_TARGET_GAP)
    if not pair_mask.any():
        return pred.sum() * 0.0

    direction = torch.sign(target_diff[pair_mask])
    pair_margin = direction * pred_diff[pair_mask] / max(EFFICACY_RANKING_TEMPERATURE, 1e-6)
    pair_loss = F.softplus(-pair_margin)

    pair_weight_matrix = torch.sqrt(weights.unsqueeze(1) * weights.unsqueeze(0))
    pair_weights = pair_weight_matrix[pair_mask]
    if pair_weights.sum() <= 1e-8:
        return pred.sum() * 0.0
    return (pair_loss * pair_weights).sum() / pair_weights.sum().clamp_min(1e-8)

normalization_params = {
    "model_variant": MODEL_VARIANT,
    "input_ablation_mode": INPUT_ABLATION_MODE,
    "active_branches": sorted(ACTIVE_BRANCHES),
    "split_scheme": SPLIT_SCHEME,
    "data_file": DATA_FILE,
    "data_file_sha256": input_provenance["data_file_sha256"],
    "input_provenance_path": input_provenance_path,
    "mean_pec50": float(mean_pec50),
    "std_pec50": float(std_pec50),
    "mean_eff": float(mean_eff),
    "std_eff": float(std_eff),
    "efficacy_normalization": "global_train_only",
    "assay_family_used_as_model_input": False,
    "sample_weight_col": SAMPLE_WEIGHT_COL,
    "input_ablation_mode": INPUT_ABLATION_MODE,
    "task_mode": TASK_MODE,
    "use_sample_weight_for_efficacy_loss": bool(USE_SAMPLE_WEIGHT_FOR_EFFICACY_LOSS),
    "shuffle_sample_weight_within_train": bool(SHUFFLE_SAMPLE_WEIGHT_WITHIN_TRAIN),
    "sample_weight_shuffle_seed": int(SAMPLE_WEIGHT_SHUFFLE_SEED),
    "sanity_permute_train_labels": bool(SANITY_PERMUTE_TRAIN_LABELS),
    "label_permutation_seed": int(LABEL_PERMUTATION_SEED),
    "sample_weight_used_for": "efficacy_loss_via_final_eff_weight",
    "enable_efficacy_tail_weight": bool(ENABLE_EFFICACY_TAIL_WEIGHT),
    "train_eff_q80": float(train_eff_q80),
    "train_eff_q90": float(train_eff_q90),
    "tail_weight_q80": float(TAIL_WEIGHT_Q80),
    "tail_weight_q90": float(TAIL_WEIGHT_Q90),
    "final_eff_weight_max": float(FINAL_EFF_WEIGHT_MAX),
    "final_eff_weight_rule": "sample_weight when disabled; min(sample_weight * tail_weight, FINAL_EFF_WEIGHT_MAX) when enabled",
    "branch_fusion": "branch_layernorm_dropout_then_concat_with_repeated_graph",
    "descriptor_branch": "bottleneck_64_with_layernorm_dropout",
    "custom_are_descriptor_names": list(ARE_DESCRIPTOR_FUNCTIONS.keys()),
    "efficacy_loss": "weighted_pseudo_huber_plus_optional_pairwise_ranking",
    "efficacy_pseudo_huber_delta": float(EFFICACY_PSEUDO_HUBER_DELTA),
    "enable_efficacy_ranking_loss": bool(ENABLE_EFFICACY_RANKING_LOSS),
    "efficacy_ranking_loss_weight": float(EFFICACY_RANKING_LOSS_WEIGHT),
    "efficacy_ranking_min_target_gap": float(EFFICACY_RANKING_MIN_TARGET_GAP),
    "efficacy_ranking_temperature": float(EFFICACY_RANKING_TEMPERATURE),
    "descriptor_selection_fitted_on": "train",
    "descriptor_filter_rules": {
        "drop_nonfinite_train_features": True,
        "drop_near_zero_variance_train_features": True,
        "variance_threshold": float(DESCRIPTOR_VARIANCE_EPS),
        "drop_high_correlation_train_features": True,
        "correlation_threshold": float(DESCRIPTOR_CORR_THRESHOLD),
        "correlation_used_for_filtering": True,
        "correlation_keep_order": "RDKit Descriptors._descList order"
    },
    "descriptor_counts": {
        "n_input": int(len(raw_global_feature_names)),
        "n_after_finite": int(n_descriptors_after_finite),
        "n_after_variance": int(n_descriptors_after_variance),
        "n_after_corr": int(n_descriptors_after_corr)
    },
    "raw_global_feature_names": raw_global_feature_names,
    "selected_global_feature_indices": [int(i) for i in selected_global_feature_indices.tolist()],
    "global_mean": global_mean.reshape(-1).tolist(),
    "global_std": global_std.reshape(-1).tolist(),
    "global_feature_names": global_feature_names,
    "descriptor_train_mean_all": [json_float_or_none(v) for v in descriptor_train_mean_all.tolist()],
    "descriptor_train_variance_all": [json_float_or_none(v) for v in descriptor_train_variance_all.tolist()],
    "descriptor_train_correlation": [
        [json_float_or_none(v) for v in row]
        for row in descriptor_train_correlation.tolist()
    ],
    "descriptor_train_correlation_feature_names": global_feature_names,
    "removed_nonfinite_descriptors": removed_nonfinite_descriptors,
    "removed_low_variance_descriptors": removed_low_variance_descriptors,
    "removed_correlated_descriptors": removed_correlated_descriptors
}
with open(normalization_params_path, "w", encoding="utf-8") as f:
    json.dump(normalization_params, f, ensure_ascii=False, indent=2)

def pec50_score_from_metrics(metrics):

    return safe_metric_value(
        PEC50_SCORE_SPEARMAN_WEIGHT * metrics['pec50_spear']
        + PEC50_SCORE_CCC_WEIGHT * metrics['pec50_ccc']
    )

def eff_score_from_metrics(metrics):

    return safe_metric_value(
        EFF_SCORE_SPEARMAN_WEIGHT * metrics['eff_spear']
        + EFF_SCORE_CCC_WEIGHT * metrics['eff_ccc']
    )

def combined_from_metrics(metrics):

    return safe_metric_value(
        COMBINED_PEC50_WEIGHT * pec50_score_from_metrics(metrics)
        + COMBINED_EFFICACY_WEIGHT * eff_score_from_metrics(metrics)
    )

def get_shared_parameters(model):

    shared_modules = [
        model.atom_emb, model.feat_lin, model.bond_emb,
        model.conv1, model.conv2, model.conv3,
        model.graph_ln,
        model.smiles_emb, model.smiles_lstm, model.smiles_ln,
        model.global_proj,
    ]
    return [
        parameter
        for module in shared_modules
        for parameter in module.parameters()
        if parameter.requires_grad
    ]

def calculate_task_gradient_diagnostics(loss_pec50, loss_eff, shared_parameters):

    pec50_grads = torch.autograd.grad(
        loss_pec50, shared_parameters, retain_graph=True, allow_unused=True
    )
    eff_grads = torch.autograd.grad(
        loss_eff, shared_parameters, retain_graph=True, allow_unused=True
    )

    dot_sum = torch.zeros((), device=loss_pec50.device)
    pec50_norm_sq = torch.zeros((), device=loss_pec50.device)
    eff_norm_sq = torch.zeros((), device=loss_pec50.device)
    for grad_pec50, grad_eff in zip(pec50_grads, eff_grads):

        if grad_pec50 is None or grad_eff is None:
            continue
        dot_sum += torch.sum(grad_pec50.detach() * grad_eff.detach())
        pec50_norm_sq += torch.sum(grad_pec50.detach() ** 2)
        eff_norm_sq += torch.sum(grad_eff.detach() ** 2)

    pec50_norm = torch.sqrt(pec50_norm_sq)
    eff_norm = torch.sqrt(eff_norm_sq)
    denominator = pec50_norm * eff_norm
    if denominator.item() <= GRAD_DIAG_EPS:
        cosine = float("nan")
        norm_ratio = float("nan") if eff_norm.item() <= GRAD_DIAG_EPS else float(pec50_norm.item() / eff_norm.item())
    else:
        cosine = float((dot_sum / denominator).item())
        norm_ratio = float((pec50_norm / eff_norm).item())

    return {
        "cosine": cosine,
        "pec50_grad_norm": float(pec50_norm.item()),
        "eff_grad_norm": float(eff_norm.item()),
        "norm_ratio": norm_ratio,
    }

def summarize_gradient_diagnostics(batch_records):

    valid_records = [record for record in batch_records if np.isfinite(record["cosine"])]
    if not valid_records:
        return None
    cosines = np.array([record["cosine"] for record in valid_records], dtype=np.float64)
    return {
        "n_batches": int(len(valid_records)),
        "cosine_mean": float(np.mean(cosines)),
        "cosine_median": float(np.median(cosines)),
        "negative_fraction": float(np.mean(cosines < 0.0)),
        "pec50_grad_norm": float(np.mean([record["pec50_grad_norm"] for record in valid_records])),
        "eff_grad_norm": float(np.mean([record["eff_grad_norm"] for record in valid_records])),
        "norm_ratio": float(np.mean([record["norm_ratio"] for record in valid_records])),
    }

def update_checkpoint_candidate_frontier(candidates, model, candidate_dir, epoch, metrics):

    candidate = {
        "epoch": int(epoch),
        "eff_score": float(eff_score_from_metrics(metrics)),
        "p_score": float(pec50_score_from_metrics(metrics)),
        "pec50_mae": float(metrics["pec50_mae"]),
        "eff_mae": float(metrics["eff_mae"]),
    }
    dominated = any(
        old["eff_score"] >= candidate["eff_score"]
        and old["p_score"] >= candidate["p_score"]
        and old["pec50_mae"] <= candidate["pec50_mae"]
        for old in candidates
    )
    if dominated:
        return candidates

    os.makedirs(candidate_dir, exist_ok=True)
    remaining = []
    for old in candidates:
        old_is_dominated = (
            candidate["eff_score"] >= old["eff_score"]
            and candidate["p_score"] >= old["p_score"]
            and candidate["pec50_mae"] <= old["pec50_mae"]
        )
        if old_is_dominated:
            if os.path.exists(old["path"]):
                os.remove(old["path"])
        else:
            remaining.append(old)

    candidate["path"] = os.path.join(candidate_dir, f"candidate_epoch_{epoch}.pt")
    safe_save_state_dict(model.state_dict(), candidate["path"])
    remaining.append(candidate)
    return remaining

def select_guarded_efficacy_checkpoint(candidates, combined_metrics, guarded_path):

    p_score_min = pec50_score_from_metrics(combined_metrics) - PEC50_SCORE_MAX_DROP
    p_mae_max = float(combined_metrics["pec50_mae"]) * (1.0 + PEC50_MAE_MAX_INCREASE_RATIO)
    eligible = [
        candidate for candidate in candidates
        if candidate["p_score"] >= p_score_min and candidate["pec50_mae"] <= p_mae_max
    ]
    if not eligible:
        return None, p_score_min, p_mae_max

    selected = sorted(
        eligible,
        key=lambda item: (-item["eff_score"], item["eff_mae"], -item["p_score"], item["epoch"]),
    )[0]
    selected_state = torch.load(selected["path"], map_location="cpu")
    safe_save_state_dict(selected_state, guarded_path)
    return selected, p_score_min, p_mae_max

def save_split_assignment_common():
    split_rows = []
    for split_name, metadata in [
        ("train", train_metadata),
        ("val", val_metadata),
        ("test", test_metadata)
    ]:
        for mol_meta in metadata:
            split_rows.append({
                "Compound_ID": mol_meta["Compound_ID"],
                "SMILES": mol_meta["SMILES"],
                "assay_family": mol_meta["assay_family"],
                "Potency_average": mol_meta["Potency_average"],
                "Efficacy_average": mol_meta["Efficacy_average"],
                "pEC50": mol_meta["pEC50"],
                "split": split_name,
                "split_scheme": mol_meta.get("split_scheme", SPLIT_SCHEME),
                "group_id": mol_meta.get("group_id", ""),
                "sample_weight_legacy": mol_meta.get("sample_weight_legacy", ""),
                "sample_weight_train_only": mol_meta.get("sample_weight_train_only", ""),
            })

    split_columns = [
        "Compound_ID", "SMILES", "assay_family", "Potency_average",
        "Efficacy_average", "pEC50", "split", "split_scheme", "group_id",
        "sample_weight_legacy", "sample_weight_train_only"
    ]
    pd.DataFrame(split_rows, columns=split_columns).to_csv(split_common_path, index=False)
    return split_common_path

def build_config_info(seed, seed_results_dir):
    return f"""
=====================================================
SEED: {seed}
SPLIT_SEED: {SPLIT_SEED}
TRAIN_SEEDS: {TRAIN_SEEDS}
DEVICE: {DEVICE}
RUN_NAME: {RUN_NAME}
MODEL_VARIANT: {MODEL_VARIANT}
SPLIT_SCHEME: {SPLIT_SCHEME}
ACTIVE_BRANCHES: {sorted(ACTIVE_BRANCHES)}
SEED_RESULTS_DIR: {seed_results_dir}
DATA_FILE: {DATA_FILE}
PEC50_COL: {PEC50_COL}
EFFICACY_LOG_COL: {EFFICACY_LOG_COL}
POTENCY_COL: {POTENCY_COL}
EFFICACY_COL: {EFFICACY_COL}
ASSAY_FAMILY_COL: {ASSAY_FAMILY_COL} (metadata only, not model input)
SAMPLE_WEIGHT_COL: {SAMPLE_WEIGHT_COL} (combined into final_eff_weight for Efficacy loss)
INPUT_ABLATION_MODE: {INPUT_ABLATION_MODE}
TASK_MODE: {TASK_MODE}
USE_SAMPLE_WEIGHT_FOR_EFFICACY_LOSS: {USE_SAMPLE_WEIGHT_FOR_EFFICACY_LOSS}
SHUFFLE_SAMPLE_WEIGHT_WITHIN_TRAIN: {SHUFFLE_SAMPLE_WEIGHT_WITHIN_TRAIN}
SAMPLE_WEIGHT_SHUFFLE_SEED: {SAMPLE_WEIGHT_SHUFFLE_SEED}
SANITY_PERMUTE_TRAIN_LABELS: {SANITY_PERMUTE_TRAIN_LABELS}
LABEL_PERMUTATION_SEED: {LABEL_PERMUTATION_SEED}

        [Model parameters]
        EMBEDDING_SIZE: {EMBEDDING_SIZE}
        DROPOUT_RATE: {DROPOUT_RATE}
        MAX_SMILES_LEN: {MAX_SMILES_LEN}
        VOCAB_SIZE_ATOM: {VOCAB_SIZE_ATOM}
        BRANCH_MODE: {BRANCH_MODE}
        GRAPH_POOLING: {GRAPH_POOLING}
        GRAPH_H_MODE: {GRAPH_H_MODE}
        SMILES_MODE: {SMILES_MODE}
        USE_GRAPH_BRANCH: {USE_GRAPH_BRANCH}
        USE_SMILES_BRANCH: {USE_SMILES_BRANCH}
        USE_GLOBAL_DESCRIPTOR_BRANCH: {USE_GLOBAL_DESCRIPTOR_BRANCH}
        SMILES_REPR_DIM: {SMILES_REPR_DIM}
        HEAD_INPUT_SIZE: {HEAD_INPUT_SIZE}
        FINAL_CONCAT: {FINAL_CONCAT_DESCRIPTION}
        BRANCH_NORM: graph/smiles/descriptor branches are normalized before concat
        DESCRIPTOR_BRANCH: bottleneck 64 + LayerNorm + Dropout
        CUSTOM_ARE_DESCRIPTORS: {list(ARE_DESCRIPTOR_FUNCTIONS.keys())}

[Training hyperparameters]
TOTAL_EPOCHS: {TOTAL_EPOCHS}
BATCH_SIZE: {BATCH_SIZE}
INITIAL_LR: {INITIAL_LR}
WEIGHT_DECAY: {WEIGHT_DECAY}

[Loss weights]
LOSS_PEC50_WEIGHT: {LOSS_PEC50_WEIGHT}
LOSS_EFFICACY_WEIGHT: {LOSS_EFFICACY_WEIGHT}
SMOOTH_L1_BETA: {SMOOTH_L1_BETA}
EFFICACY_LOSS: weighted Pseudo-Huber + optional pairwise ranking
EFFICACY_PSEUDO_HUBER_DELTA: {EFFICACY_PSEUDO_HUBER_DELTA}
ENABLE_EFFICACY_RANKING_LOSS: {ENABLE_EFFICACY_RANKING_LOSS}
EFFICACY_RANKING_LOSS_WEIGHT: {EFFICACY_RANKING_LOSS_WEIGHT}
EFFICACY_RANKING_MIN_TARGET_GAP: {EFFICACY_RANKING_MIN_TARGET_GAP}
EFFICACY_RANKING_TEMPERATURE: {EFFICACY_RANKING_TEMPERATURE}
ENABLE_EFFICACY_TAIL_WEIGHT: {ENABLE_EFFICACY_TAIL_WEIGHT}
TRAIN_EFF_Q80: {train_eff_q80}
TRAIN_EFF_Q90: {train_eff_q90}
TAIL_WEIGHT_Q80: {TAIL_WEIGHT_Q80}
TAIL_WEIGHT_Q90: {TAIL_WEIGHT_Q90}
FINAL_EFF_WEIGHT_MAX: {FINAL_EFF_WEIGHT_MAX}

[Metric weights]
SCORE_WEIGHT_SPEARMAN: {SCORE_WEIGHT_SPEARMAN}
SCORE_WEIGHT_CCC: {SCORE_WEIGHT_CCC}
PEC50_SCORE: {PEC50_SCORE_SPEARMAN_WEIGHT} * Spearman + {PEC50_SCORE_CCC_WEIGHT} * CCC
EFFICACY_SCORE: {EFF_SCORE_SPEARMAN_WEIGHT} * Spearman + {EFF_SCORE_CCC_WEIGHT} * CCC
COMBINED_SCORE: {COMBINED_PEC50_WEIGHT} * p_score + {COMBINED_EFFICACY_WEIGHT} * eff_score
PEC50_SCORE_MAX_DROP: {PEC50_SCORE_MAX_DROP}
PEC50_MAE_MAX_INCREASE_RATIO: {PEC50_MAE_MAX_INCREASE_RATIO}

[Gradient diagnostics]
ENABLE_GRADIENT_DIAGNOSTICS: {ENABLE_GRADIENT_DIAGNOSTICS}
GRAD_DIAG_INTERVAL: {GRAD_DIAG_INTERVAL}
GRAD_DIAG_MAX_BATCHES: {GRAD_DIAG_MAX_BATCHES}
GRADIENT_PARAMETERS: shared encoders only; task heads excluded

[Logging]
FILE_LOG_INTERVAL: every epoch
CONSOLE_LOG_INTERVAL: {CONSOLE_LOG_INTERVAL}

[LR schedule and strategy]
USE_WARMUP: {USE_WARMUP} (Epochs: {WARMUP_EPOCHS}, Start Factor: {WARMUP_START_FACTOR})
USE_SCHEDULER: {USE_SCHEDULER} (Patience: {SCHEDULER_PATIENCE}, Factor: {SCHEDULER_FACTOR})
EARLY_STOP: {EARLY_STOP} (Patience: {EARLY_STOP_PATIENCE}, Start Epoch: {EARLY_STOP_START_EPOCH})
EARLY_STOP_EFFECTIVE_START: {max(EARLY_STOP_START_EPOCH, WARMUP_EPOCHS if USE_WARMUP else 0)}
=======================================================
"""

def initialize_training_log(log_path, seed, seed_results_dir):
    with open(log_path, "w", encoding="utf-8") as f:
        f.write("=" * 80 + "\n")
        f.write("MULTI-GNN-TASK - training log\n")
        f.write(f"NAME: seed{seed}\n")
        f.write(f"Total molecules: {len(df)} | Valid graphs: {len(data_list)} | Skipped: {skipped}\n")
        f.write(f"Label source columns: pEC50={PEC50_COL}, efficacy_log={EFFICACY_LOG_COL}\n")
        f.write("Assay family input: disabled; assay_family is kept only in CSV outputs if available.\n")
        f.write(f"INPUT_ABLATION_MODE: {INPUT_ABLATION_MODE} | TASK_MODE: {TASK_MODE}\n")
        f.write(f"USE_SAMPLE_WEIGHT_FOR_EFFICACY_LOSS: {USE_SAMPLE_WEIGHT_FOR_EFFICACY_LOSS} | SHUFFLE_SAMPLE_WEIGHT_WITHIN_TRAIN: {SHUFFLE_SAMPLE_WEIGHT_WITHIN_TRAIN}\n")
        f.write(f"SANITY_PERMUTE_TRAIN_LABELS: {SANITY_PERMUTE_TRAIN_LABELS}\n")
        f.write(f"Split sizes: train={len(train_data)}, val={len(val_data)}, test={len(test_data)}\n")
        f.write(f"pEC50: mean={mean_pec50:.3f}, std={std_pec50:.3f}\n")
        f.write(f"Efficacy: mean={mean_eff:.3f}, std={std_eff:.3f}\n")
        f.write(f"global_mean: {json.dumps(normalization_params['global_mean'], ensure_ascii=False)}\n")
        f.write(f"global_std: {json.dumps(normalization_params['global_std'], ensure_ascii=False)}\n")
        f.write(f"descriptor_counts: {json.dumps(normalization_params['descriptor_counts'], ensure_ascii=False)}\n")
        f.write(f"removed_correlated_descriptors: {len(removed_correlated_descriptors)}\n")
        f.write(f"global_feature_names: {json.dumps(global_feature_names, ensure_ascii=False)}\n")
        f.write(build_config_info(seed, seed_results_dir))
        f.write("-" * 220 + "\n")
        f.write("以下训练记录每个 epoch 保存一次；所有checkpoint均依据验证集指标选择。\n")
        f.write(f"{'Epoch':<9} {'Loss':<15} {'Scores':<60} {'pEC50':<82} {'Eff':<80} {'lr':<12}\n")
        f.write("-" * 220 + "\n")

def evaluate_model(model, loader):
    model.eval()
    p_true, p_pred, e_true, e_pred = [], [], [], []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(DEVICE)
            pp, ep = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch, batch.mol_features, batch.smiles)
            p_true.append(batch.y_pec50.cpu())
            p_pred.append(pp.cpu())
            e_true.append(batch.y_eff.cpu())
            e_pred.append(ep.cpu())

    p_true = torch.cat(p_true).numpy() * std_pec50 + mean_pec50
    p_pred = torch.cat(p_pred).numpy() * std_pec50 + mean_pec50

    e_true_log = torch.cat(e_true).numpy() * std_eff + mean_eff
    e_pred_log = torch.cat(e_pred).numpy() * std_eff + mean_eff
    e_true = np.expm1(e_true_log)
    e_pred = np.expm1(e_pred_log)
    e_pred = np.maximum(e_pred, 0)

    return {
        'pec50_mae': mean_absolute_error(p_true, p_pred),
        'pec50_rmse': np.sqrt(mean_squared_error(p_true, p_pred)),
        'pec50_spear': safe_spearman(p_true, p_pred),
        'pec50_ccc': concordance_correlation_coefficient(p_true, p_pred),
        'eff_mae': mean_absolute_error(e_true, e_pred),
        'eff_rmse': np.sqrt(mean_squared_error(e_true, e_pred)),
        'eff_spear': safe_spearman(e_true, e_pred),
        'eff_ccc': concordance_correlation_coefficient(e_true, e_pred)
    }

def evaluate_loss(model, loader):
    model.eval()
    total_loss = 0.0
    total_graphs = 0
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(DEVICE)
            pp, ep = model(
                batch.x, batch.edge_index, batch.edge_attr,
                batch.batch, batch.mol_features, batch.smiles
            )
            loss1 = F.smooth_l1_loss(pp, batch.y_pec50, beta=SMOOTH_L1_BETA)
            loss2_pointwise = weighted_pseudo_huber_loss(
                ep, batch.y_eff, batch.final_eff_weight,
                delta=EFFICACY_PSEUDO_HUBER_DELTA
            )
            loss2_ranking = efficacy_pairwise_ranking_loss(ep, batch.y_eff, batch.final_eff_weight)
            loss2 = loss2_pointwise + EFFICACY_RANKING_LOSS_WEIGHT * loss2_ranking
            loss = LOSS_PEC50_WEIGHT * loss1 + LOSS_EFFICACY_WEIGHT * loss2
            total_loss += loss.item() * batch.num_graphs
            total_graphs += batch.num_graphs
    return total_loss / max(total_graphs, 1)

def predict_split_rows_for_model(model, dataset, metadata, split_name):
    export_loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)
    rows = []
    metadata_start = 0
    model.eval()

    with torch.no_grad():
        for batch in export_loader:
            batch_metadata = metadata[metadata_start:metadata_start + batch.num_graphs]
            metadata_start += batch.num_graphs

            batch = batch.to(DEVICE)
            p_pred_norm, e_pred_norm = model(
                batch.x, batch.edge_index, batch.edge_attr,
                batch.batch, batch.mol_features, batch.smiles
            )

            pred_pec50 = p_pred_norm.cpu().numpy() * std_pec50 + mean_pec50
            e_pred_log = e_pred_norm.cpu().numpy() * std_eff + mean_eff
            pred_eff = np.expm1(e_pred_log)
            pred_eff = np.maximum(pred_eff, 0)

            for mol_meta, pred_p, pred_e in zip(batch_metadata, pred_pec50, pred_eff):
                rows.append({
                    "Compound_ID": mol_meta["Compound_ID"],
                    "SMILES": mol_meta["SMILES"],
                    "assay_family": mol_meta["assay_family"],
                    "Potency_average": mol_meta["Potency_average"],
                    "Efficacy_average": mol_meta["Efficacy_average"],
                    "pEC50": mol_meta["pEC50"],
                    "pred_pEC50": float(pred_p),
                    "pred_Efficacy": float(pred_e),
                    "split": split_name,
                    "split_scheme": mol_meta.get("split_scheme", SPLIT_SCHEME),
                    "group_id": mol_meta.get("group_id", ""),
                    "sample_weight_legacy": mol_meta.get("sample_weight_legacy", ""),
                    "sample_weight_train_only": mol_meta.get("sample_weight_train_only", ""),
                })

    return rows

def save_seed_split_assignment_csv(model, seed_results_dir):
    split_rows = []
    split_rows.extend(predict_split_rows_for_model(model, train_dataset, train_metadata, "train"))
    split_rows.extend(predict_split_rows_for_model(model, val_dataset, val_metadata, "val"))
    split_rows.extend(predict_split_rows_for_model(model, test_dataset, test_metadata, "test"))

    split_assignment_path = os.path.join(seed_results_dir, "split_assignment.csv")
    split_columns = [
        "Compound_ID", "SMILES", "assay_family", "Potency_average", "Efficacy_average",
        "pEC50", "pred_pEC50", "pred_Efficacy", "split", "split_scheme", "group_id",
        "sample_weight_legacy", "sample_weight_train_only"
    ]
    pd.DataFrame(split_rows, columns=split_columns).to_csv(split_assignment_path, index=False)
    return split_assignment_path, split_rows

def calculate_metrics_from_arrays(p_true, p_pred, e_true, e_pred):
    return {
        'pec50_mae': mean_absolute_error(p_true, p_pred),
        'pec50_rmse': np.sqrt(mean_squared_error(p_true, p_pred)),
        'pec50_spear': safe_spearman(p_true, p_pred),
        'pec50_ccc': concordance_correlation_coefficient(p_true, p_pred),
        'eff_mae': mean_absolute_error(e_true, e_pred),
        'eff_rmse': np.sqrt(mean_squared_error(e_true, e_pred)),
        'eff_spear': safe_spearman(e_true, e_pred),
        'eff_ccc': concordance_correlation_coefficient(e_true, e_pred)
    }

def save_assay_family_metrics_csv(split_rows, seed, seed_results_dir):

    rows = []
    split_df = pd.DataFrame(split_rows)
    for (split_name, family_name), group in split_df.groupby(["split", "assay_family"], sort=True):
        metrics = calculate_metrics_from_arrays(
            group["pEC50"].values.astype(np.float32),
            group["pred_pEC50"].values.astype(np.float32),
            group["Efficacy_average"].values.astype(np.float32),
            group["pred_Efficacy"].values.astype(np.float32)
        )
        rows.append({
            "seed": seed,
            "split": split_name,
            "assay_family": family_name,
            "n": int(len(group)),
            "combined_score": float(combined_from_metrics(metrics)),
            "pec50_spearman": float(metrics["pec50_spear"]),
            "pec50_ccc": float(metrics["pec50_ccc"]),
            "pec50_mae": float(metrics["pec50_mae"]),
            "pec50_rmse": float(metrics["pec50_rmse"]),
            "eff_spearman": float(metrics["eff_spear"]),
            "eff_ccc": float(metrics["eff_ccc"]),
            "eff_mae": float(metrics["eff_mae"]),
            "eff_rmse": float(metrics["eff_rmse"])
        })

    metrics_path = os.path.join(seed_results_dir, "assay_family_metrics.csv")
    metric_columns = [
        "seed", "split", "assay_family", "n", "combined_score",
        "pec50_spearman", "pec50_ccc", "pec50_mae", "pec50_rmse",
        "eff_spearman", "eff_ccc", "eff_mae", "eff_rmse"
    ]
    pd.DataFrame(rows, columns=metric_columns).to_csv(metrics_path, index=False)
    return metrics_path

def safe_divide(numerator, denominator):
    denominator = float(denominator)
    if denominator <= 0:
        return 0.0
    return float(numerator) / denominator

def add_validation_top20_flags(validation_df):

    n_val = len(validation_df)
    top_k = max(1, int(np.ceil(n_val * 0.20)))
    validation_df = validation_df.copy()
    validation_df["top20_k"] = int(top_k)
    validation_df["true_eff_rank_in_val"] = (
        validation_df["Efficacy_average"].rank(method="first", ascending=False).astype(int)
    )
    validation_df["pred_eff_rank_in_val"] = (
        validation_df["pred_Efficacy"].rank(method="first", ascending=False).astype(int)
    )
    if n_val > 1:
        validation_df["true_eff_percentile_in_val"] = 1.0 - (
            (validation_df["true_eff_rank_in_val"] - 1) / float(n_val - 1)
        )
        validation_df["pred_eff_percentile_in_val"] = 1.0 - (
            (validation_df["pred_eff_rank_in_val"] - 1) / float(n_val - 1)
        )
    else:
        validation_df["true_eff_percentile_in_val"] = 1.0
        validation_df["pred_eff_percentile_in_val"] = 1.0

    validation_df["true_top20_flag"] = (validation_df["true_eff_rank_in_val"] <= top_k).astype(int)
    validation_df["pred_top20_flag"] = (validation_df["pred_eff_rank_in_val"] <= top_k).astype(int)
    validation_df["top20_hit_flag"] = (
        (validation_df["true_top20_flag"] == 1) & (validation_df["pred_top20_flag"] == 1)
    ).astype(int)
    return validation_df

def predict_validation_rows_for_checkpoint(model, checkpoint_name, checkpoint_epoch, seed):

    export_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    rows = []
    metadata_start = 0
    model.eval()

    with torch.no_grad():
        for batch in export_loader:
            batch_metadata = val_metadata[metadata_start:metadata_start + batch.num_graphs]
            metadata_start += batch.num_graphs

            batch = batch.to(DEVICE)
            p_pred_norm, e_pred_norm = model(
                batch.x, batch.edge_index, batch.edge_attr,
                batch.batch, batch.mol_features, batch.smiles
            )

            pred_pec50 = p_pred_norm.cpu().numpy() * std_pec50 + mean_pec50
            e_pred_log = e_pred_norm.cpu().numpy() * std_eff + mean_eff
            pred_eff = np.maximum(np.expm1(e_pred_log), 0)

            for mol_meta, pred_p, pred_e in zip(batch_metadata, pred_pec50, pred_eff):
                true_p = float(mol_meta["pEC50"])
                true_e = float(mol_meta["Efficacy_average"])
                row = {
                    "seed": int(seed),
                    "checkpoint": checkpoint_name,
                    "epoch": int(checkpoint_epoch),
                    "split": "val",
                    "Compound_ID": mol_meta["Compound_ID"],
                    "SMILES": mol_meta["SMILES"],
                    "assay_family": mol_meta["assay_family"],
                    "pEC50": true_p,
                    "Efficacy_average": true_e,
                    "pred_pEC50": float(pred_p),
                    "pred_Efficacy": float(pred_e),
                    "pec50_error": float(pred_p) - true_p,
                    "pec50_abs_error": abs(float(pred_p) - true_p),
                    "eff_error": float(pred_e) - true_e,
                    "eff_abs_error": abs(float(pred_e) - true_e),
                    "sample_weight": float(mol_meta["sample_weight"]),
                    "tail_weight": float(mol_meta["tail_weight"]),
                    "final_eff_weight": float(mol_meta["final_eff_weight"]),
                    "train_eff_q80": float(train_eff_q80),
                    "train_eff_q90": float(train_eff_q90),
                    "eff_bin_by_train_threshold": mol_meta["eff_bin_by_train_threshold"],
                }
                for quality_col in QUALITY_METADATA_COLS:
                    row[quality_col] = mol_meta.get(quality_col, "")
                rows.append(row)

    return add_validation_top20_flags(pd.DataFrame(rows))

def validation_summary_row(group_df, seed, checkpoint_name, checkpoint_epoch, group_type, group_name):
    metrics = calculate_metrics_from_arrays(
        group_df["pEC50"].values.astype(np.float32),
        group_df["pred_pEC50"].values.astype(np.float32),
        group_df["Efficacy_average"].values.astype(np.float32),
        group_df["pred_Efficacy"].values.astype(np.float32),
    )
    true_top20_n = int(group_df["true_top20_flag"].sum())
    pred_top20_n = int(group_df["pred_top20_flag"].sum())
    top20_hit_n = int(group_df["top20_hit_flag"].sum())
    pred_top20_group = group_df[group_df["pred_top20_flag"] == 1]
    return {
        "seed": int(seed),
        "checkpoint": checkpoint_name,
        "epoch": int(checkpoint_epoch),
        "group_type": group_type,
        "group_name": str(group_name),
        "n": int(len(group_df)),
        "p_score": float(pec50_score_from_metrics(metrics)),
        "eff_score": float(eff_score_from_metrics(metrics)),
        "combined_score": float(combined_from_metrics(metrics)),
        "pec50_mae": float(metrics["pec50_mae"]),
        "pec50_rmse": float(metrics["pec50_rmse"]),
        "pec50_spearman": float(metrics["pec50_spear"]),
        "pec50_ccc": float(metrics["pec50_ccc"]),
        "eff_mae": float(metrics["eff_mae"]),
        "eff_rmse": float(metrics["eff_rmse"]),
        "eff_bias_mean": float(group_df["eff_error"].mean()),
        "eff_spearman": float(metrics["eff_spear"]),
        "eff_ccc": float(metrics["eff_ccc"]),
        "true_top20_n": true_top20_n,
        "pred_top20_n": pred_top20_n,
        "top20_hit_n": top20_hit_n,
        "recall_at_20pct": safe_divide(top20_hit_n, true_top20_n),
        "precision_at_20pct": safe_divide(top20_hit_n, pred_top20_n),
        "mean_true_eff_in_pred_top20": (
            float(pred_top20_group["Efficacy_average"].mean()) if len(pred_top20_group) else np.nan
        ),
        "mean_pred_eff_in_pred_top20": (
            float(pred_top20_group["pred_Efficacy"].mean()) if len(pred_top20_group) else np.nan
        ),
    }

def build_validation_summary(validation_df, seed):
    summary_rows = []
    group_columns = [
        ("eff_bin", "eff_bin_by_train_threshold"),
        ("quality_flag", "quality_flag"),
        ("sample_weight", "sample_weight"),
        ("cross_aid_consistency", "cross_aid_consistency"),
    ]
    for (checkpoint_name, checkpoint_epoch), checkpoint_df in validation_df.groupby(
        ["checkpoint", "epoch"], sort=False
    ):
        summary_rows.append(
            validation_summary_row(
                checkpoint_df, seed, checkpoint_name, checkpoint_epoch, "overall", "overall"
            )
        )
        for group_type, group_column in group_columns:
            if group_column not in checkpoint_df.columns:
                continue
            grouped = checkpoint_df.copy()
            grouped[group_column] = grouped[group_column].fillna("missing").astype(str)
            for group_name, group_df in grouped.groupby(group_column, sort=True):
                if len(group_df) == 0:
                    continue
                summary_rows.append(
                    validation_summary_row(
                        group_df, seed, checkpoint_name, checkpoint_epoch, group_type, group_name
                    )
                )
    return pd.DataFrame(summary_rows)

def save_validation_diagnostics_for_checkpoints(model, checkpoint_specs, seed, seed_results_dir):
    detail_frames = []
    for checkpoint_name, checkpoint_path, checkpoint_epoch in checkpoint_specs:
        model.load_state_dict(torch.load(checkpoint_path, map_location=DEVICE))
        detail_frames.append(
            predict_validation_rows_for_checkpoint(model, checkpoint_name, checkpoint_epoch, seed)
        )

    detail_df = pd.concat(detail_frames, ignore_index=True)
    summary_df = build_validation_summary(detail_df, seed)
    detail_path = os.path.join(seed_results_dir, "validation_diagnostics_by_checkpoint.csv")
    summary_path = os.path.join(seed_results_dir, "validation_diagnostics_summary_by_checkpoint.csv")
    detail_df.to_csv(detail_path, index=False)
    summary_df.to_csv(summary_path, index=False)
    return detail_path, summary_path

def draw_training_curves(
    seed_results_dir, losses, combined_scores, best_score,
    val_pec50_spear, val_eff_spear, val_pec50_ccc, val_eff_ccc,
    val_pec50_mae, val_eff_mae, val_pec50_rmse, val_eff_rmse
):
    print("Drawing final detailed curves...")
    sns.set(style="whitegrid")
    start_plot_epoch = 10 if len(losses) > 15 else 0

    fig1, axes = plt.subplots(2, 2, figsize=(15, 12))
    axes[0, 0].plot(losses[start_plot_epoch:], color='black', label='Train Loss')
    axes[0, 0].set_title("Training Loss")
    axes[0, 0].set_ylabel("Loss")
    axes[0, 0].legend()
    axes[0, 1].plot(combined_scores[start_plot_epoch:], color='#BB8ED0', linewidth=2, label='Combined Score')
    axes[0, 1].axhline(y=best_score, color='r', linestyle='--', alpha=0.5, label=f'Best: {best_score:.3f}')
    axes[0, 1].set_title("Overall Evaluation (Spearman Weighted)")
    axes[0, 1].legend()
    axes[1, 0].plot(val_pec50_spear[start_plot_epoch:], label="Spearman", color='tab:blue')
    axes[1, 0].plot(val_pec50_ccc[start_plot_epoch:], label="CCC", color='tab:cyan')
    axes[1, 0].set_title("pEC50 Correlation")
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].legend()
    axes[1, 1].plot(val_eff_spear[start_plot_epoch:], label="Spearman", color='tab:orange')
    axes[1, 1].plot(val_eff_ccc[start_plot_epoch:], label="CCC", color='tab:red')
    axes[1, 1].set_title("Efficacy Correlation")
    axes[1, 1].set_xlabel("Epoch")
    axes[1, 1].legend()
    plt.tight_layout()
    plt.savefig(os.path.join(seed_results_dir, "curve_correlation.png"), dpi=300)
    plt.close()

    fig2, axes = plt.subplots(2, 2, figsize=(15, 12))
    axes[0, 0].plot(losses[start_plot_epoch:], color='black', label='Train Loss')
    axes[0, 0].set_title("Training Loss")
    axes[0, 0].set_ylabel("Loss")
    axes[0, 0].legend()
    axes[0, 1].plot(combined_scores[start_plot_epoch:], color='#BB8ED0', linewidth=2, label='Combined Score')
    axes[0, 1].axhline(y=best_score, color='r', linestyle='--', alpha=0.5, label=f'Best: {best_score:.3f}')
    axes[0, 1].set_title("Overall Evaluation (Spearman Weighted)")
    axes[0, 1].legend()
    axes[1, 0].plot(val_pec50_mae[start_plot_epoch:], label="MAE", color='tab:blue')
    axes[1, 0].plot(val_pec50_rmse[start_plot_epoch:], label="RMSE", color='tab:cyan')
    axes[1, 0].set_title("pEC50 Error")
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].legend()
    axes[1, 1].plot(val_eff_mae[start_plot_epoch:], label="MAE", color='tab:orange')
    axes[1, 1].plot(val_eff_rmse[start_plot_epoch:], label="RMSE", color='tab:red')
    axes[1, 1].set_title("Efficacy Error")
    axes[1, 1].set_xlabel("Epoch")
    axes[1, 1].legend()
    plt.tight_layout()
    plt.savefig(os.path.join(seed_results_dir, "curve_error.png"), dpi=300)
    plt.close()

def predict_arrays_for_dataset(model, dataset):
    export_loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)
    p_pred, e_pred = [], []
    model.eval()
    with torch.no_grad():
        for batch in export_loader:
            batch = batch.to(DEVICE)
            p_pred_norm, e_pred_norm = model(
                batch.x, batch.edge_index, batch.edge_attr,
                batch.batch, batch.mol_features, batch.smiles
            )
            pred_pec50 = p_pred_norm.cpu().numpy() * std_pec50 + mean_pec50
            e_pred_log = e_pred_norm.cpu().numpy() * std_eff + mean_eff
            pred_eff = np.expm1(e_pred_log)
            pred_eff = np.maximum(pred_eff, 0)
            p_pred.append(pred_pec50)
            e_pred.append(pred_eff)
    return np.concatenate(p_pred), np.concatenate(e_pred)

def split_base_rows_for_ensemble():
    split_specs = [
        ("train", train_dataset, train_metadata),
        ("val", val_dataset, val_metadata),
        ("test", test_dataset, test_metadata),
    ]
    rows_by_split = {}
    for split_name, dataset, metadata in split_specs:
        rows = []
        for mol_meta in metadata:
            rows.append({
                "split": split_name,
                "Compound_ID": mol_meta["Compound_ID"],
                "SMILES": mol_meta["SMILES"],
                "assay_family": mol_meta["assay_family"],
                "Potency_average": mol_meta["Potency_average"],
                "Efficacy_average": float(mol_meta["Efficacy_average"]),
                "pEC50": float(mol_meta["pEC50"]),
            })
        rows_by_split[split_name] = (dataset, rows)
    return rows_by_split

def save_seed_checkpoint_ensembles(summary_rows):

    ensemble_prediction_path = os.path.join(results_dir, "ensemble_predictions_by_split.csv")
    ensemble_summary_path = os.path.join(results_dir, "ensemble_metrics_summary.csv")
    ensemble_specs = [
        ("best_combined", ["best_model_path"]),
        ("best_eff_guarded", ["best_eff_guarded_path"]),
        ("best_eff_raw", ["best_eff_raw_path"]),
        ("best_pec50", ["best_pec50_path"]),
        ("best_combined_plus_eff_guarded", ["best_model_path", "best_eff_guarded_path"]),
    ]
    checkpoint_name_by_column = {
        "best_model_path": "best_combined",
        "best_eff_guarded_path": "best_eff_guarded",
        "best_eff_raw_path": "best_eff_raw",
        "best_pec50_path": "best_pec50",
    }
    rows_by_split = split_base_rows_for_ensemble()
    prediction_rows = []
    summary_metric_rows = []

    for ensemble_name, path_columns in ensemble_specs:
        split_predictions = {
            split_name: {"p": [], "e": [], "members": []}
            for split_name in rows_by_split
        }

        for seed_row in summary_rows:
            seed = int(seed_row["seed"])
            for path_column in path_columns:
                checkpoint_path = seed_row.get(path_column, "")
                if not isinstance(checkpoint_path, str) or not os.path.exists(checkpoint_path):
                    continue
                member_name = f"seed{seed}_{checkpoint_name_by_column.get(path_column, path_column)}"

                model = UltimateGNN().to(DEVICE)
                model.load_state_dict(torch.load(checkpoint_path, map_location=DEVICE))
                for split_name, (dataset, _) in rows_by_split.items():
                    pred_p, pred_e = predict_arrays_for_dataset(model, dataset)
                    split_predictions[split_name]["p"].append(pred_p)
                    split_predictions[split_name]["e"].append(pred_e)
                    split_predictions[split_name]["members"].append(member_name)
                del model
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        for split_name, (_, base_rows) in rows_by_split.items():
            member_names = split_predictions[split_name]["members"]
            if not member_names:
                continue
            p_stack = np.vstack(split_predictions[split_name]["p"])
            e_stack = np.vstack(split_predictions[split_name]["e"])
            p_mean = p_stack.mean(axis=0)
            e_mean = e_stack.mean(axis=0)
            p_std = p_stack.std(axis=0)
            e_std = e_stack.std(axis=0)

            p_true = np.array([row["pEC50"] for row in base_rows], dtype=np.float32)
            e_true = np.array([row["Efficacy_average"] for row in base_rows], dtype=np.float32)
            metrics = calculate_metrics_from_arrays(p_true, p_mean, e_true, e_mean)
            summary_metric_rows.append({
                "ensemble": ensemble_name,
                "split": split_name,
                "model_count": int(len(member_names)),
                "member_names": ";".join(member_names),
                "p_score": float(pec50_score_from_metrics(metrics)),
                "eff_score": float(eff_score_from_metrics(metrics)),
                "combined_score": float(combined_from_metrics(metrics)),
                "pec50_mae": float(metrics["pec50_mae"]),
                "pec50_rmse": float(metrics["pec50_rmse"]),
                "pec50_spearman": float(metrics["pec50_spear"]),
                "pec50_ccc": float(metrics["pec50_ccc"]),
                "eff_mae": float(metrics["eff_mae"]),
                "eff_rmse": float(metrics["eff_rmse"]),
                "eff_spearman": float(metrics["eff_spear"]),
                "eff_ccc": float(metrics["eff_ccc"]),
            })

            for row_index, base_row in enumerate(base_rows):
                out_row = dict(base_row)
                out_row.update({
                    "ensemble": ensemble_name,
                    "model_count": int(len(member_names)),
                    "pred_pEC50_mean": float(p_mean[row_index]),
                    "pred_pEC50_std": float(p_std[row_index]),
                    "pred_Efficacy_mean": float(e_mean[row_index]),
                    "pred_Efficacy_std": float(e_std[row_index]),
                })
                for member_index, member_name in enumerate(member_names):
                    out_row[f"pred_pEC50_{member_name}"] = float(p_stack[member_index, row_index])
                    out_row[f"pred_Efficacy_{member_name}"] = float(e_stack[member_index, row_index])
                prediction_rows.append(out_row)

    pd.DataFrame(prediction_rows).to_csv(ensemble_prediction_path, index=False)
    pd.DataFrame(summary_metric_rows).to_csv(ensemble_summary_path, index=False)
    return ensemble_prediction_path, ensemble_summary_path

def run_one_seed(seed):
    print(f"\n========== Start training seed {seed} ==========")
    set_all_seeds(seed)

    seed_results_dir = os.path.join(results_dir, f"seed{seed}")
    os.makedirs(seed_results_dir, exist_ok=True)
    log_path = os.path.join(seed_results_dir, "training_log.txt")
    best_combined_path = os.path.join(seed_results_dir, "best_combined.pt")
    best_eff_raw_path = os.path.join(seed_results_dir, "best_eff_raw.pt")
    best_eff_guarded_path = os.path.join(seed_results_dir, "best_eff_guarded.pt")
    best_pec50_path = os.path.join(seed_results_dir, "best_pec50.pt")
    best_pt_info_path = os.path.join(seed_results_dir, "best_pt_info.csv")
    gradient_diagnostics_path = os.path.join(seed_results_dir, "gradient_diagnostics.csv")
    candidate_dir = os.path.join(seed_results_dir, "_checkpoint_candidates")

    if os.path.isdir(candidate_dir):
        shutil.rmtree(candidate_dir)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)

    train_eval_generator = torch.Generator()
    train_eval_generator.manual_seed(seed + 100000)
    train_eval_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        generator=train_eval_generator,
    )
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    model = UltimateGNN().to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=INITIAL_LR, weight_decay=WEIGHT_DECAY)
    warmup_scheduler = WarmupScheduler(optimizer) if USE_WARMUP else None
    scheduler_plateau = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=SCHEDULER_FACTOR,
        patience=SCHEDULER_PATIENCE, verbose=True
    ) if USE_SCHEDULER else None

    initialize_training_log(log_path, seed, seed_results_dir)

    gradient_columns = [
        "seed", "epoch", "n_batches", "cosine_mean", "cosine_median",
        "negative_fraction", "pec50_grad_norm", "eff_grad_norm", "norm_ratio",
    ]
    pd.DataFrame(columns=gradient_columns).to_csv(gradient_diagnostics_path, index=False)

    losses = []
    combined_scores = []
    pec50_scores = []
    eff_scores = []
    val_pec50_spear = []
    val_eff_spear = []
    val_pec50_ccc = []
    val_eff_ccc = []
    val_pec50_mae = []
    val_eff_mae = []
    val_pec50_rmse = []
    val_eff_rmse = []
    best_combined_score = -float("inf")
    best_eff_raw_score = -float("inf")
    best_pec50_score = -float("inf")
    best_combined_epoch = -1
    best_eff_raw_epoch = -1
    best_pec50_epoch = -1
    best_combined_metrics = None
    best_eff_raw_metrics = None
    best_pec50_metrics = None
    checkpoint_candidates = []
    gradient_rows = []
    patience_counter = 0
    final_best_record_str = "No best model found during training.\n"
    early_stop_monitor_epoch = max(EARLY_STOP_START_EPOCH, WARMUP_EPOCHS if USE_WARMUP else 0)
    shared_parameters = get_shared_parameters(model)

    print("Start training...")

    for epoch in range(TOTAL_EPOCHS):
        model.train()
        total_loss = 0
        total_ranking_loss = 0.0
        batch_gradient_records = []
        run_gradient_diagnostics = (
            ENABLE_GRADIENT_DIAGNOSTICS and epoch % GRAD_DIAG_INTERVAL == 0
        )
        for batch_index, batch in enumerate(train_loader):
            batch = batch.to(DEVICE)
            optimizer.zero_grad()
            pp, ep = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch, batch.mol_features, batch.smiles)
            loss1 = F.smooth_l1_loss(pp, batch.y_pec50, beta=SMOOTH_L1_BETA)
            loss2_pointwise = weighted_pseudo_huber_loss(
                ep, batch.y_eff, batch.final_eff_weight,
                delta=EFFICACY_PSEUDO_HUBER_DELTA
            )
            loss2_ranking = efficacy_pairwise_ranking_loss(ep, batch.y_eff, batch.final_eff_weight)
            loss2 = loss2_pointwise + EFFICACY_RANKING_LOSS_WEIGHT * loss2_ranking

            if run_gradient_diagnostics and batch_index < GRAD_DIAG_MAX_BATCHES:
                batch_gradient_records.append(
                    calculate_task_gradient_diagnostics(loss1, loss2_pointwise, shared_parameters)
                )

            loss = LOSS_PEC50_WEIGHT * loss1 + LOSS_EFFICACY_WEIGHT * loss2
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()
            total_ranking_loss += float(loss2_ranking.detach().cpu().item())

        avg_loss = total_loss / len(train_loader)
        avg_ranking_loss = total_ranking_loss / len(train_loader)
        losses.append(avg_loss)

        val_metrics = evaluate_model(model, val_loader)
        val_loss = evaluate_loss(model, val_loader)
        current_p_score = pec50_score_from_metrics(val_metrics)
        current_eff_score = eff_score_from_metrics(val_metrics)
        combined_score = combined_from_metrics(val_metrics)

        val_pec50_spear.append(val_metrics['pec50_spear'])
        val_eff_spear.append(val_metrics['eff_spear'])
        val_pec50_ccc.append(val_metrics['pec50_ccc'])
        val_eff_ccc.append(val_metrics['eff_ccc'])
        val_pec50_mae.append(val_metrics['pec50_mae'])
        val_eff_mae.append(val_metrics['eff_mae'])
        val_pec50_rmse.append(val_metrics['pec50_rmse'])
        val_eff_rmse.append(val_metrics['eff_rmse'])
        pec50_scores.append(current_p_score)
        eff_scores.append(current_eff_score)
        combined_scores.append(combined_score)

        checkpoint_candidates = update_checkpoint_candidate_frontier(
            checkpoint_candidates, model, candidate_dir, epoch, val_metrics
        )

        saved_checkpoints = []
        monitor_early_stop = epoch >= early_stop_monitor_epoch
        combined_improved = combined_score > best_combined_score + CHECKPOINT_MIN_DELTA

        if combined_improved:
            best_combined_score = combined_score
            best_combined_epoch = epoch
            best_combined_metrics = dict(val_metrics)
            safe_save_state_dict(model.state_dict(), best_combined_path)
            saved_checkpoints.append("best_combined.pt")
            if monitor_early_stop:
                patience_counter = 0
            final_best_record_str = (
                f"Epoch: {epoch}\n"
                f"Combined Score: {best_combined_score:.4f}\n"
                f"p_score: {current_p_score:.4f}\n"
                f"eff_score: {current_eff_score:.4f}\n"
                f"--------------------------------------------------\n"
                f"pEC50 Metrics:\n"
                f"  Spearman: {val_metrics['pec50_spear']:.4f}\n"
                f"  CCC:      {val_metrics['pec50_ccc']:.4f}\n"
                f"  MAE:      {val_metrics['pec50_mae']:.4f}\n"
                f"  RMSE:     {val_metrics['pec50_rmse']:.4f}\n"
                f"--------------------------------------------------\n"
                f"Efficacy Metrics:\n"
                f"  Spearman: {val_metrics['eff_spear']:.4f}\n"
                f"  CCC:      {val_metrics['eff_ccc']:.4f}\n"
                f"  MAE:      {val_metrics['eff_mae']:.4f}\n"
                f"  RMSE:     {val_metrics['eff_rmse']:.4f}\n"
            )
            print(f"New best combined! Score: {best_combined_score:.4f}")
        elif monitor_early_stop:
            patience_counter += 1

        eff_raw_improved = current_eff_score > best_eff_raw_score + CHECKPOINT_MIN_DELTA
        eff_raw_tied_with_lower_mae = (
            abs(current_eff_score - best_eff_raw_score) <= CHECKPOINT_MIN_DELTA
            and best_eff_raw_metrics is not None
            and val_metrics['eff_mae'] < best_eff_raw_metrics['eff_mae']
        )
        if eff_raw_improved or eff_raw_tied_with_lower_mae:
            best_eff_raw_score = current_eff_score
            best_eff_raw_epoch = epoch
            best_eff_raw_metrics = dict(val_metrics)
            safe_save_state_dict(model.state_dict(), best_eff_raw_path)
            saved_checkpoints.append("best_eff_raw.pt")

        pec50_improved = current_p_score > best_pec50_score + CHECKPOINT_MIN_DELTA
        pec50_tied_with_lower_mae = (
            abs(current_p_score - best_pec50_score) <= CHECKPOINT_MIN_DELTA
            and best_pec50_metrics is not None
            and val_metrics['pec50_mae'] < best_pec50_metrics['pec50_mae']
        )
        if pec50_improved or pec50_tied_with_lower_mae:
            best_pec50_score = current_p_score
            best_pec50_epoch = epoch
            best_pec50_metrics = dict(val_metrics)
            safe_save_state_dict(model.state_dict(), best_pec50_path)
            saved_checkpoints.append("best_pec50.pt")

        if USE_WARMUP and epoch < WARMUP_EPOCHS:
            warmup_scheduler.step()
        elif USE_SCHEDULER:
            scheduler_plateau.step(combined_score)

        diagnostic_summary = summarize_gradient_diagnostics(batch_gradient_records)
        if diagnostic_summary is not None:
            diagnostic_row = {"seed": int(seed), "epoch": int(epoch), **diagnostic_summary}
            gradient_rows.append(diagnostic_row)
            pd.DataFrame(gradient_rows, columns=gradient_columns).to_csv(gradient_diagnostics_path, index=False)
            gradient_line = (
                "Gradient diagnostic -> "
                f"cos_mean:{diagnostic_summary['cosine_mean']:.4f} "
                f"cos_median:{diagnostic_summary['cosine_median']:.4f} "
                f"negative_fraction:{diagnostic_summary['negative_fraction']:.3f} "
                f"p_norm:{diagnostic_summary['pec50_grad_norm']:.6f} "
                f"eff_norm:{diagnostic_summary['eff_grad_norm']:.6f} "
                f"norm_ratio:{diagnostic_summary['norm_ratio']:.3f}"
            )
        else:
            gradient_line = "Gradient diagnostic -> not scheduled"

        train_metrics = evaluate_model(model, train_eval_loader)
        train_combined = combined_from_metrics(train_metrics)
        current_lr = optimizer.param_groups[0]['lr']
        header = f"Ep:{epoch:4d} | lr:{current_lr:.1e}"
        score_line = (
            f"scores -> Combined:{combined_score:.4f} "
            f"p_score:{current_p_score:.4f} eff_score:{current_eff_score:.4f} "
            f"rank_loss:{avg_ranking_loss:.4f}"
        )
        saved_line = "Saved checkpoints -> " + (", ".join(saved_checkpoints) if saved_checkpoints else "none")
        train_line = (
            f"train -> | Loss:{avg_loss:6.4f} Cmb:{train_combined:6.4f} "
            f"pEC50[Spearman:{train_metrics['pec50_spear']:.3f} CCC:{train_metrics['pec50_ccc']:.3f} MAE:{train_metrics['pec50_mae']:.3f} RMSE:{train_metrics['pec50_rmse']:.3f}] "
            f"Eff[Spearman:{train_metrics['eff_spear']:.3f} CCC:{train_metrics['eff_ccc']:.3f} MAE:{train_metrics['eff_mae']:.2f} RMSE:{train_metrics['eff_rmse']:.2f}]"
        )
        val_line = (
            f"  val -> | Loss:{val_loss:6.4f} Cmb:{combined_score:6.4f} "
            f"pEC50[Spearman:{val_metrics['pec50_spear']:.3f} CCC:{val_metrics['pec50_ccc']:.3f} MAE:{val_metrics['pec50_mae']:.3f} RMSE:{val_metrics['pec50_rmse']:.3f}] "
            f"Eff[Spearman:{val_metrics['eff_spear']:.3f} CCC:{val_metrics['eff_ccc']:.3f} MAE:{val_metrics['eff_mae']:.2f} RMSE:{val_metrics['eff_rmse']:.2f}]"
        )
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(
                f"{header}\n{score_line}\n{train_line}\n{val_line}\n"
                f"{saved_line}\n{gradient_line}\n{'-' * 220}\n\n"
            )

        if epoch % CONSOLE_LOG_INTERVAL == 0 or epoch == TOTAL_EPOCHS - 1:
            print("-" * 150)
            print(header)
            print(score_line)
            print(train_line)
            print(val_line)
            print(saved_line)
            if diagnostic_summary is not None:
                print(gradient_line)
            print("-" * 150)

        if EARLY_STOP and monitor_early_stop:
            if patience_counter >= EARLY_STOP_PATIENCE:
                print(f"Early stopping at epoch {epoch}!")
                break

    print("\nTraining finished. Selecting guarded Efficacy checkpoint from validation candidates...")
    if best_combined_metrics is None:
        raise RuntimeError("Training finished without a valid best_combined checkpoint.")

    guarded_candidate, guard_p_score_min, guard_p_mae_max = select_guarded_efficacy_checkpoint(
        checkpoint_candidates, best_combined_metrics, best_eff_guarded_path
    )
    if guarded_candidate is None:
        raise RuntimeError("No validation checkpoint satisfied the pEC50 guard; candidate frontier is inconsistent.")
    best_eff_guarded_epoch = int(guarded_candidate["epoch"])

    if os.path.isdir(candidate_dir):
        shutil.rmtree(candidate_dir)

    checkpoint_specs = [
        ("best_combined", best_combined_path, best_combined_epoch),
        ("best_eff_raw", best_eff_raw_path, best_eff_raw_epoch),
        ("best_eff_guarded", best_eff_guarded_path, best_eff_guarded_epoch),
        ("best_pec50", best_pec50_path, best_pec50_epoch),
    ]
    checkpoint_metric_rows = []
    checkpoint_results = {}
    for checkpoint_name, checkpoint_path, checkpoint_epoch in checkpoint_specs:
        model.load_state_dict(torch.load(checkpoint_path, map_location=DEVICE))
        split_metrics = {
            "train": evaluate_model(model, train_eval_loader),
            "val": evaluate_model(model, val_loader),
            "test": evaluate_model(model, test_loader),
        }
        checkpoint_results[checkpoint_name] = split_metrics
        for split_name, metrics in split_metrics.items():
            checkpoint_metric_rows.append({
                "seed": int(seed),
                "checkpoint": checkpoint_name,
                "epoch": int(checkpoint_epoch),
                "split": split_name,
                "p_score": float(pec50_score_from_metrics(metrics)),
                "eff_score": float(eff_score_from_metrics(metrics)),
                "combined_score": float(combined_from_metrics(metrics)),
                "pec50_spearman": float(metrics["pec50_spear"]),
                "pec50_ccc": float(metrics["pec50_ccc"]),
                "pec50_mae": float(metrics["pec50_mae"]),
                "pec50_rmse": float(metrics["pec50_rmse"]),
                "eff_spearman": float(metrics["eff_spear"]),
                "eff_ccc": float(metrics["eff_ccc"]),
                "eff_mae": float(metrics["eff_mae"]),
                "eff_rmse": float(metrics["eff_rmse"]),
                "checkpoint_path": checkpoint_path,
            })
    pd.DataFrame(checkpoint_metric_rows).to_csv(best_pt_info_path, index=False)
    validation_diagnostics_path, validation_diagnostics_summary_path = save_validation_diagnostics_for_checkpoints(
        model, checkpoint_specs, seed, seed_results_dir
    )

    model.load_state_dict(torch.load(best_combined_path, map_location=DEVICE))
    train_metrics = checkpoint_results["best_combined"]["train"]
    val_metrics = checkpoint_results["best_combined"]["val"]
    test_metrics = checkpoint_results["best_combined"]["test"]
    train_combined_score = combined_from_metrics(train_metrics)
    val_combined_score = combined_from_metrics(val_metrics)
    test_combined_score = combined_from_metrics(test_metrics)
    split_assignment_path, split_rows = save_seed_split_assignment_csv(model, seed_results_dir)
    assay_family_metrics_path = save_assay_family_metrics_csv(split_rows, seed, seed_results_dir)

    with open(log_path, "a", encoding="utf-8") as f:
        f.write("=" * 30 + "TRAINING FINISHED!" + "=" * 30 + "\n")
        f.write("Best Validation Model Record (Determined by Combined Score):\n")
        f.write(final_best_record_str)
        f.write("=" * 30 + " pEC50 GUARD " + "=" * 30 + "\n")
        f.write(f"Reference checkpoint: best_combined.pt (epoch {best_combined_epoch})\n")
        f.write(f"Minimum allowed p_score: {guard_p_score_min:.4f}\n")
        f.write(f"Maximum allowed pEC50 MAE: {guard_p_mae_max:.4f}\n")
        f.write(f"Selected best_eff_guarded.pt epoch: {best_eff_guarded_epoch}\n")
        f.write("=" * 30 + " FINAL RESULTS " + "=" * 30 + "\n")
        f.write(f"Train Combined Score: {train_combined_score:.4f}\n")
        f.write(f"Val Combined Score:   {val_combined_score:.4f}\n")
        f.write(f"Test Combined Score:  {test_combined_score:.4f}\n")
        f.write(f"Test pEC50 Spearman: {test_metrics['pec50_spear']:.4f} | CCC: {test_metrics['pec50_ccc']:.4f} | MAE: {test_metrics['pec50_mae']:.4f}\n")
        f.write(f"Test Efficacy Spearman: {test_metrics['eff_spear']:.4f} | CCC: {test_metrics['eff_ccc']:.4f} | MAE: {test_metrics['eff_mae']:.4f}\n")
        f.write(f"split_assignment.csv: {split_assignment_path}\n")
        f.write(f"assay_family_metrics.csv: {assay_family_metrics_path}\n")
        f.write(f"best_pt_info.csv: {best_pt_info_path}\n")
        f.write(f"gradient_diagnostics.csv: {gradient_diagnostics_path}\n")
        f.write(f"validation_diagnostics_by_checkpoint.csv: {validation_diagnostics_path}\n")
        f.write(f"validation_diagnostics_summary_by_checkpoint.csv: {validation_diagnostics_summary_path}\n")
        f.write(f"normalization_params.json: {normalization_params_path}\n")
        f.write("=" * 80 + "\n")

    draw_training_curves(
        seed_results_dir, losses, combined_scores, best_combined_score,
        val_pec50_spear, val_eff_spear, val_pec50_ccc, val_eff_ccc,
        val_pec50_mae, val_eff_mae, val_pec50_rmse, val_eff_rmse
    )

    summary_row = {
        "seed": seed,
        "best_val_combined": float(best_combined_score),
        "best_epoch": int(best_combined_epoch),
        "train_combined": float(train_combined_score),
        "val_combined": float(val_combined_score),
        "test_combined": float(test_combined_score),
        "train_pec50_spearman": float(train_metrics['pec50_spear']),
        "val_pec50_spearman": float(val_metrics['pec50_spear']),
        "test_pec50_spearman": float(test_metrics['pec50_spear']),
        "train_pec50_ccc": float(train_metrics['pec50_ccc']),
        "val_pec50_ccc": float(val_metrics['pec50_ccc']),
        "test_pec50_ccc": float(test_metrics['pec50_ccc']),
        "train_eff_spearman": float(train_metrics['eff_spear']),
        "val_eff_spearman": float(val_metrics['eff_spear']),
        "test_eff_spearman": float(test_metrics['eff_spear']),
        "train_eff_ccc": float(train_metrics['eff_ccc']),
        "val_eff_ccc": float(val_metrics['eff_ccc']),
        "test_eff_ccc": float(test_metrics['eff_ccc']),
        "train_pec50_mae": float(train_metrics['pec50_mae']),
        "val_pec50_mae": float(val_metrics['pec50_mae']),
        "test_pec50_mae": float(test_metrics['pec50_mae']),
        "train_eff_mae": float(train_metrics['eff_mae']),
        "val_eff_mae": float(val_metrics['eff_mae']),
        "test_eff_mae": float(test_metrics['eff_mae']),
        "best_eff_raw_epoch": int(best_eff_raw_epoch),
        "best_eff_raw_val_score": float(best_eff_raw_score),
        "best_eff_guarded_epoch": int(best_eff_guarded_epoch),
        "best_eff_guarded_val_score": float(guarded_candidate["eff_score"]),
        "best_pec50_epoch": int(best_pec50_epoch),
        "best_pec50_val_score": float(best_pec50_score),
        "best_model_path": best_combined_path,
        "best_eff_raw_path": best_eff_raw_path,
        "best_eff_guarded_path": best_eff_guarded_path,
        "best_pec50_path": best_pec50_path,
        "best_pt_info_path": best_pt_info_path,
        "gradient_diagnostics_path": gradient_diagnostics_path,
        "validation_diagnostics_path": validation_diagnostics_path,
        "validation_diagnostics_summary_path": validation_diagnostics_summary_path,
    }

    print(f"Seed {seed} completed! Best Score: {best_combined_score:.4f}")
    print(f"Seed results saved to: {seed_results_dir}")

    del model, optimizer, warmup_scheduler, scheduler_plateau
    del train_loader, train_eval_loader, train_eval_generator, val_loader, test_loader
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return summary_row

branch_smoke_report = run_branch_isolation_smoke_test()
if SMOKE_TEST_ONLY:
    print("ARE_SMOKE_TEST_ONLY=1; branch isolation verified, full training skipped.")
    sys.exit(0)

split_common_saved_path = save_split_assignment_common()
print(f"Common split assignment saved to: {split_common_saved_path}")
print(f"Normalization params saved to: {normalization_params_path}")

summary_rows = []
for train_seed in TRAIN_SEEDS:
    summary_rows.append(run_one_seed(train_seed))

summary_columns = [
    "seed",
    "best_val_combined",
    "best_epoch",
    "train_combined",
    "val_combined",
    "test_combined",
    "train_pec50_spearman",
    "train_pec50_ccc",
    "train_pec50_mae",
    "val_pec50_spearman",
    "val_pec50_ccc",
    "val_pec50_mae",
    "test_pec50_spearman",
    "test_pec50_ccc",
    "test_pec50_mae",
    "train_eff_spearman",
    "train_eff_ccc",
    "train_eff_mae",
    "val_eff_spearman",
    "val_eff_ccc",
    "val_eff_mae",
    "test_eff_spearman",
    "test_eff_ccc",
    "test_eff_mae",
    "best_eff_raw_epoch",
    "best_eff_raw_val_score",
    "best_eff_guarded_epoch",
    "best_eff_guarded_val_score",
    "best_pec50_epoch",
    "best_pec50_val_score",
    "best_model_path",
    "best_eff_raw_path",
    "best_eff_guarded_path",
    "best_pec50_path",
    "best_pt_info_path",
    "gradient_diagnostics_path",
    "validation_diagnostics_path",
    "validation_diagnostics_summary_path"
]
pd.DataFrame(summary_rows, columns=summary_columns).to_csv(summary_path, index=False)
ensemble_prediction_path, ensemble_summary_path = save_seed_checkpoint_ensembles(summary_rows)

assay_family_metric_frames = []
for train_seed in TRAIN_SEEDS:
    metrics_path = os.path.join(results_dir, f"seed{train_seed}", "assay_family_metrics.csv")
    if os.path.exists(metrics_path):
        assay_family_metric_frames.append(pd.read_csv(metrics_path))

if assay_family_metric_frames:
    pd.concat(assay_family_metric_frames, ignore_index=True).to_csv(
        assay_family_metrics_summary_path, index=False
    )

completed_at = datetime.now(timezone.utc)
started_at = datetime.fromisoformat(input_provenance["started_at_utc"])
input_provenance.update({
    "completed_at_utc": completed_at.isoformat(),
    "wall_time_seconds": float((completed_at - started_at).total_seconds()),
    "status": "completed",
    "seed_count_completed": int(len(summary_rows)),
    "ensemble_prediction_path": os.path.abspath(ensemble_prediction_path),
    "ensemble_summary_path": os.path.abspath(ensemble_summary_path),
})
with open(input_provenance_path, "w", encoding="utf-8") as handle:
    json.dump(input_provenance, handle, ensure_ascii=False, indent=2)

print(f"All seeds completed! Summary saved to: {summary_path}")
print(f"Ensemble predictions saved to: {ensemble_prediction_path}")
print(f"Ensemble metrics summary saved to: {ensemble_summary_path}")
print(f"Assay family metrics summary saved to: {assay_family_metrics_summary_path}")
print(f"Results saved to: {results_dir}")

raise SystemExit(0)
