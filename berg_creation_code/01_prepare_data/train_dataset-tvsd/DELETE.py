import os
import numpy as np
from scipy.stats import spearmanr

data_dir = '/scratch/giffordale95/projects/brain-encoding-response-generator/model_training_datasets/train_dataset-tvsd'

for monkey in ['monkeyN']:
    metadata = np.load(os.path.join(data_dir, f'tvsd_{monkey}_metadata.npy'),
        allow_pickle=True).item()
    electrode_order = metadata['utah_array']['electrode_order']

    # Reliability of the neural data, as prepared, and in the original order of
    # THINGS_MUA_trials.mat
    prepared = np.nanmax(metadata['encoding_model']['ncsnr'], 1)
    original = prepared[np.argsort(electrode_order)]

    # Compare it with the electrode metrics of THINGS_normMUA.mat
    for name in ['oracle', 'SNR', 'SNR_max']:
        metric = np.nanmean(np.atleast_2d(metadata['encoding_model'][name]), 0)
        print(monkey, name,
            '| as prepared:', round(spearmanr(metric, prepared, nan_policy='omit')[0], 2),
            '| original order:', round(spearmanr(metric, original, nan_policy='omit')[0], 2))