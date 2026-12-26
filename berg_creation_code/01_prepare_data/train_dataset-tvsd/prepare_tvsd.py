"""Prepare the preprocessed neural data from the THINGS Ventral Stream Spiking
Dataset (Papale et al., Neuron 2025):
 - load the un-normalized, time-resolved responses (THINGS_MUA_trials.mat),
 - sort the electrodes by array and area, using the mapping provided in the TVSD,
   and remove the 64 channels of monkey N's array that was cut during surgery,
 - normalize the responses as in THINGS_normMUA.mat, but keep all time points,
 - split training and test data,
 - create comprehensive metadata mapping,
 - optionally create random training splits,
 - check that the prepared data match THINGS_normMUA.mat.

Normalization: For each electrode and recording day, the mean is subtracted from
the responses, which are then divided by the standard deviation. Mean and standard
deviation are computed across all test trials of that day, and across all time
points within a window that depends on the area of the electrode (V1: 25-125 ms;
V4: 50-150 ms; IT: 75-175 ms). Averaging the normalized responses across this
window results in the responses of THINGS_normMUA.mat.

After preparation, the neural data is saved as:
 - Training data: (Trials x Electrodes x Time points)
 - Test data: (Trials x Electrodes x Time points)
 - Test data (trial average): (100 Test conditions x Electrodes x Time points)
The data is saved in HDF5 format for efficient loading during model training.

Parameters
----------
monkey : str
    Monkey identifier ('monkeyN' or 'monkeyF').
berg_dir : str
    Directory of the Brain Encoding Response Generator (BERG).
tvsd_dir : str
    Directory of the TVSD dataset:
    https://doi.gin.g-node.org/10.12751/g-node.hc7zlv/
batch_size : int
    Batch size for chunked processing to manage memory usage.
create_splits : bool
    Whether to create 4 random training splits (default: True).
    
    
Output Files Created (per monkey):
────────────────────────────────────────────────────────────────
n_electrodes is 960 for monkey N, and 1024 for monkey F.

tvsd_{monkey}_all_training_splits.h5       : (22,248, n_electrodes, 300)
tvsd_{monkey}_split-test.h5                : (3,000, n_electrodes, 300)
tvsd_{monkey}_split-test_averaged.h5       : (100, n_electrodes, 300)

If create_splits=True, additionally:
tvsd_{monkey}_single_training_split_1.h5   : (5,562, n_electrodes, 300)
tvsd_{monkey}_single_training_split_2.h5   : (5,562, n_electrodes, 300)
tvsd_{monkey}_single_training_split_3.h5   : (5,562, n_electrodes, 300)
tvsd_{monkey}_single_training_split_4.h5   : (5,562, n_electrodes, 300)

tvsd_{monkey}_metadata.npy                 : 

    'utah_array':
        times                : (300,)   - Time points (-100 to 199ms)
        electrode_order      : (n_electrodes,) - Channel of each electrode in THINGS_MUA_trials.mat (0-based)
        normalization_windows: (n_electrodes, 2) - Start (excluded) and end (included) of the time window used to normalize each electrode, in ms
        monkey_id            : str      - Monkey identifier
        n_electrodes         : int      - Number of electrodes (960 for monkey N, 1024 for monkey F)
        
    'roi':
        roi_assignments      : (n_electrodes,) - ROI assignment per electrode (0=V1, 1=V4, 2=IT)
        roi_labels           : (3,)     - ROI label names ['V1', 'V4', 'IT']
    
    'encoding_model':
        all_training_splits:                   - Training data and encoding accuracy results for encoding models trained on all training splits
            train_img_ids        : (22248,) - Training stimulus IDs
            train_stimuli        : (22248,) - Training image filenames
            train_concepts       : (22248,) - Training object categories
            train_days           : (22248,) - Recording days for training
            train_sequence_pos   : (22248,) - Position in 4-image sequence
            correlation_results  : (n_electrodes, 300) - Prediction accuracy (Pearson's r) (added by 01_test_encoding.py)
            percent_noise_ceiling: (n_electrodes, 300) - Noise ceiling normalized prediction accuracy (% of noise ceiling) (added by 01_test_encoding.py)
        
        single_training_split_{N}:            - Training data and encoding accuracy results for encoding models trained on training split N
            train_img_ids        : (5562,)  - Training stimulus IDs
            train_stimuli        : (5562,)  - Training image filenames
            train_concepts       : (5562,)  - Training object categories
            train_days           : (5562,)  - Recording days for training
            train_sequence_pos   : (5562,)  - Position in 4-image sequence
            correlation_results  : (n_electrodes, 300) - Prediction accuracy (Pearson's r) (added by 01_test_encoding.py)
            percent_noise_ceiling: (n_electrodes, 300) - Noise ceiling normalized prediction accuracy (% of noise ceiling) (added by 01_test_encoding.py)
        
        test_img_ids         : (3000,)  - Test stimulus IDs (individual trials)
        test_stimuli         : (3000,)  - Test image filenames (individual)
        test_concepts        : (3000,)  - Test object categories (individual)
        test_days            : (3000,)  - Recording days for test
        test_sequence_pos    : (3000,)  - Position in sequence for test
        
        SNR                  : (n_days, n_electrodes) - Signal-to-noise ratio per day per electrode
        SNR_max              : (n_electrodes,) - Signal-to-noise ratio of the response to the preferred test image, per electrode
        oracle               : (n_electrodes,) - Oracle correlation per electrode (i.e., noise ceiling for predicting single trials)
        ncsnr                : (n_electrodes, 300) - Neural signal-to-noise ratio per electrode/timepoint
        noise_ceiling        : (n_electrodes, 300) - Noise Ceiling per electrode for all timepoints
"""

import argparse
from utils import get_electrode_info, split_tvsd_data, create_tvsd_metadata, check_normalization
import os

# =============================================================================
# Input arguments
# =============================================================================
parser = argparse.ArgumentParser()
parser.add_argument("--monkey", required=True, choices=["monkeyN", "monkeyF"], 
                    help="Select which monkey's data to use.")
parser.add_argument('--berg_dir', required=True, type=str,
                    help="Directory of the BERG framework.")
parser.add_argument('--tvsd_dir', required=True, type=str,
                    help="Directory of the TVSD dataset.")
parser.add_argument('--batch_size', default=1000, type=int,
                    help="Batch size for chunked processing.")
parser.add_argument('--create_splits', default=True, type=lambda x: str(x).lower() == 'true',
                    help="Create 4 random training splits (default: True).")
args = parser.parse_args()

print('>>> TVSD Data preparation <<<')
print('\nInput arguments:')
for key, val in vars(args).items():
    print('{:16} {}'.format(key, val))

# Create output directory
output_dir = os.path.join(args.berg_dir, 'model_training_datasets', 'train_dataset-tvsd')
os.makedirs(output_dir, exist_ok=True)


# Create input paths
monkey_path = os.path.join(args.tvsd_dir, args.monkey)
things_mua_trials = os.path.join(monkey_path, "THINGS_MUA_trials.mat")
things_mapping_file = os.path.join(monkey_path, "_logs/things_imgs.mat")

# =============================================================================
# Get the electrode information
# =============================================================================
# Get the channel, area and normalization window of each electrode. The electrodes
# are sorted by array and area, since the channels in THINGS_MUA_trials.mat are in
# the order of the recording system.
electrode_info = get_electrode_info(things_mua_trials, args.monkey)

# =============================================================================
# Split training and test data
# =============================================================================
# Load raw neural data, normalize it, and split it into training and test
# partitions based on stimulus type. Training data contains single presentations
# of 22,248 images, while test data contains 30 repetitions of 100 images for
# noise ceiling estimation.
print("")
print("Normalizing and splitting training and testing data")
shuffled_indices = split_tvsd_data(things_mua_trials, output_dir, args.monkey, args.batch_size, electrode_info, args.create_splits)

# =============================================================================
# Create dataset metadata
# =============================================================================
# Generate comprehensive metadata linking stimulus IDs to image files,
# object categories, experimental conditions, and electrode information.
print("")
print("Creating metadata")
create_tvsd_metadata(
    original_filepath=things_mua_trials,
    things_mapping_file=things_mapping_file, 
    output_dir=output_dir,
    monkey_id=args.monkey,
    electrode_info=electrode_info,
    create_splits=args.create_splits,
    shuffled_indices=shuffled_indices
)

# =============================================================================
# Check the prepared data
# =============================================================================
# Average the normalized responses across time, and make sure that this results
# in the responses of THINGS_normMUA.mat, and in the oracle of the metadata.
print("")
print("Checking the prepared data")
check_normalization(things_mua_trials, output_dir, args.monkey, args.batch_size, electrode_info)