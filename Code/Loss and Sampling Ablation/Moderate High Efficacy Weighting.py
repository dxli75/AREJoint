from pathlib import Path
import runpy

# ===============================================================
DATA_FILE = 'D:\\AREJointPrediction project\\data\\ARE_curated_data.csv'
SAVE_DIR_ROOT = 'D:\\AREJointPrediction project\\output_result\\Loss and Sampling Ablation'
_EXPERIMENT_CONFIG = {
    'RUN_NAME': 'RUN_Moderate High Efficacy Weighting',
    'LOSS_PEC50_WEIGHT': 0.5,
    'LOSS_EFFICACY_WEIGHT': 0.5,
    'EFFICACY_RANKING_LOSS_WEIGHT': 0.2,
    'EFFICACY_RANKING_MIN_TARGET_GAP': 0.2,
    'ENABLE_EFFICACY_TAIL_WEIGHT': True,
    'TAIL_WEIGHT_Q90': 1.35,
    'EFF_SCORE_SPEARMAN_WEIGHT': 0.6,
    'EFF_SCORE_CCC_WEIGHT': 0.4,
    'SOURCE_DATA_FILE': DATA_FILE,
    'SAVE_DIR_ROOT': SAVE_DIR_ROOT,
}

if __name__ == '__main__':
    runpy.run_path(
        str(Path(__file__).with_name('shared_loss_training.py')),
        run_name='__main__',
        init_globals={'_EXPERIMENT_CONFIG': _EXPERIMENT_CONFIG, '_ENTRY_SCRIPT': __file__},
    )
