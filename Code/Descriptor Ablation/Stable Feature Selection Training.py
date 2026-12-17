from pathlib import Path
import runpy

# ===============================================================
DATA_FILE = 'D:\\AREJointPrediction project\\data\\ARE_curated_data.csv'
SAVE_DIR_ROOT = 'D:\\AREJointPrediction project\\output_result\\Descriptor Ablation'
_EXPERIMENT_CONFIG = {
    'RUN_NAME': 'RUN_Stable Feature Selection Training',
    'DESCRIPTOR_SELECTION_MODE': 'supervised_stable_k64',
    'SOURCE_DATA_FILE': DATA_FILE,
    'SAVE_DIR_ROOT': SAVE_DIR_ROOT,
}

if __name__ == '__main__':
    runpy.run_path(
        str(Path(__file__).with_name('shared_feature_selection.py')),
        run_name='__main__',
        init_globals={'_EXPERIMENT_CONFIG': _EXPERIMENT_CONFIG, '_ENTRY_SCRIPT': __file__},
    )
