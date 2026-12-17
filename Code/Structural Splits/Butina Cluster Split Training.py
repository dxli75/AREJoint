from pathlib import Path
import runpy

# ===============================================================
DATA_FILE = 'D:\\AREJointPrediction project\\data\\ARE_curated_data.csv'
SAVE_DIR_ROOT = 'D:\\AREJointPrediction project\\output_result\\Structural Splits'
_EXPERIMENT_CONFIG = {
    'SPLIT_SCHEME': 'butina_t0p5_00data',
    'RUN_NAME': 'RUN_Butina Cluster Split Training',
    'DERIVED_INPUT_FILENAME': 'butina_t0p5_00data_legacyweight.csv',
    'SOURCE_DATA_FILE': DATA_FILE,
    'SAVE_DIR_ROOT': SAVE_DIR_ROOT,
}

if __name__ == '__main__':
    runpy.run_path(
        str(Path(__file__).with_name('shared_structural_split_training.py')),
        run_name='__main__',
        init_globals={'_EXPERIMENT_CONFIG': _EXPERIMENT_CONFIG, '_ENTRY_SCRIPT': __file__},
    )
