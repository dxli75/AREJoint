from pathlib import Path
import runpy

# ===============================================================
DATA_FILE = 'D:\\AREJointPrediction project\\data\\ARE_curated_data.csv'
SAVE_DIR_ROOT = 'D:\\AREJointPrediction project\\output_result\\Task and Quality Ablation'
_EXPERIMENT_CONFIG = {
    'RUN_NAME': 'RUN_Shuffled Quality Weight Training',
    'USE_SAMPLE_WEIGHT_FOR_EFFICACY_LOSS': True,
    'SHUFFLE_SAMPLE_WEIGHT_WITHIN_TRAIN': True,
    'SANITY_PERMUTE_TRAIN_LABELS': False,
    'SOURCE_DATA_FILE': DATA_FILE,
    'SAVE_DIR_ROOT': SAVE_DIR_ROOT,
}

if __name__ == '__main__':
    runpy.run_path(
        str(Path(__file__).with_name('shared_quality_ablation.py')),
        run_name='__main__',
        init_globals={'_EXPERIMENT_CONFIG': _EXPERIMENT_CONFIG, '_ENTRY_SCRIPT': __file__},
    )
