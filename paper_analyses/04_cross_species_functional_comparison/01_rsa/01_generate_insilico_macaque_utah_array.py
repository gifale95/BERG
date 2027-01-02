"""Generate in silico macaque utah array responses to naturalistic images.

Parameters
----------
encoding_model : str
    The name of BERG's encoding model used for generating the in silico macaque
    utah array responses.
subjects : list
    The subject identifiers for the macaque encoding models. Since the used
    encoding models are trained on TVSD data, valid subject identifiers are
    integers 'N' and 'F'.
images : str
    If 'tvsd', use the 100 testing images from TVSD.
    If 'things_eeg_2', use the 200 testing images from THINGS EEG2.
    If 'nsd', use the 515 testing images from NSD.
    If 'object_decoding', use the 400 images from the in silico capture of EEG
    object decoding analysis.
    If 'kriegeskorte_2008', use the 92 images from Kriegeskorte et al. (2008).
    If 'bao_2020', use 500 images from Bao et al. (2020).
berg_dir : str
    Directory of the BERG.
things_dir : str
    Directory of the THINGS database.
    https://osf.io/jum2f/
nsd_dir : str
    Directory of the Natural Scenes Dataset.
    https://naturalscenesdataset.org/

"""

import argparse
import os
import h5py
import numpy as np
from PIL import Image
from tqdm import tqdm
import h5py
from berg import BERG
import gc
import torch

parser = argparse.ArgumentParser()
parser.add_argument('--encoding_model', type=str, default='utah_array-tvsd-vit_b_32')
parser.add_argument('--subjects', default=['N', 'F'], type=list)
parser.add_argument('--images', default='tvsd', type=str)
parser.add_argument('--berg_dir', default='/scratch/giffordale95/projects/brain-encoding-response-generator', type=str)
parser.add_argument('--things_dir', default='/scratch/giffordale95/datasets/image_sets/things_database', type=str)
parser.add_argument('--nsd_dir', default='/scratch/ccn_datasets/natural-scenes-dataset', type=str)
args, unknown = parser.parse_known_args()

print('>>> Generate in silico macaque utah array responses <<<')
print('\nInput arguments:')
for key, val in vars(args).items():
    print('{:16} {}'.format(key, val))


# =============================================================================
# Create the save directory
# =============================================================================
save_dir = os.path.join(args.berg_dir, 'cross_species_functional_comparison',
    'rsa', 'insilico_responses', f'images-{args.images}', 'macaque_utah_array',
    args.encoding_model)
os.makedirs(save_dir, exist_ok=True)


# =============================================================================
# Load the images
# =============================================================================
# Initialize BERG
berg = BERG(berg_dir=args.berg_dir)

# TVSD and THINGS EEG 2 images
# Get the test image file names
if args.images == 'tvsd':
    metadata = berg.get_model_metadata(
        'utah_array-tvsd-vit_b_32',
        subject='N'
        )
    test_img_files = np.unique(metadata['encoding_model']['test_stimuli'])
elif args.images == 'things_eeg_2':
    metadata = berg.get_model_metadata(
        'eeg-things_eeg_2-vit_b_32',
        subject=1
        )
    test_img_files = metadata['encoding_models']['test_img_info']\
        ['test_img_files']
# Load the images
if args.images == 'tvsd' or args.images == 'things_eeg_2':
    # Loop across test image files
    images = []
    for file in tqdm(test_img_files):
        # Find correct subfolder
        img_path = None
        for root, _, files in os.walk(os.path.join(args.things_dir)):
            if file in files:
                img_path = os.path.join(root, file)
                break
        # Load and transform the image
        img = Image.open(img_path)
        img = img.resize((224, 224), Image.Resampling.LANCZOS).convert('RGB')
        img = np.array(img).transpose(2, 0, 1)  # Convert to (C, H, W)
        images.append(img)
    # Format the images to a numpy array
    images = np.array(images)

# NSD images
elif args.images == 'nsd':
    # Get the test image number
    metadata = berg.get_model_metadata(
        'fmri-nsd_fsaverage-huze',
        subject=1
    )
    test_img_num = metadata['encoding_models']['test_img_num']
    # Load the test images
    sf = h5py.File(os.path.join(args.nsd_dir, 'nsddata_stimuli', 'stimuli',
        'nsd', 'nsd_stimuli.hdf5'), 'r')
    sdataset = sf.get('imgBrick')
    images = sdataset[test_img_num]
    images = np.swapaxes(np.swapaxes(images, 1, 3), 2, 3)


# =============================================================================
# Generate the in silico macaque utah array responses
# =============================================================================
# Initialize BERG
berg = BERG(berg_dir=args.berg_dir)

# Loop across subjects
for sub in args.subjects:

    # Load the encoding model
    model = berg.get_encoding_model(
        args.encoding_model,
        subject=sub,
        train_splits='all'
        )

    # Generate the in silico macaque utah array responses
    macaque_utah_array, metadata = berg.encode(model, images,
        return_metadata=True)


# =============================================================================
# Save the in silico macaque utah array responses
# =============================================================================
    data = {
        'macaque_utah_array': macaque_utah_array,
        'metadata': metadata
    }

    file_name = f'insilico_macaque_utah_array_responses_sub-{sub}.npy'
    np.save(os.path.join(save_dir, file_name), data)

    # Delete unused variables
    del macaque_utah_array, data, metadata
    torch.cuda.empty_cache()
    gc.collect()