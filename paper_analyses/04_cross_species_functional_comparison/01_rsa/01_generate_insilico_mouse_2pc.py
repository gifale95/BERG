"""Generate in silico mouse 2-photon calcium imaging (2PC) responses to
naturalistic images.

Parameters
----------
encoding_model : str
    The name of BERG's encoding model used for generating the in silico mouse
    2-photon calcium imaging (2PC) responses.
scan_sessions : str
    Because two-photon imaging does not provide stable neuron identities across
    recording sessions, each session and scan is associated with a distinct
    encoding model readout layer. Different sessions therefore have different
    numbers of neurons and independent readout weights, even when recorded from
    the same animal. Available session and scan configurations are:
    'session-4_scan-7', 'session-5_scan-6', 'session-5_scan-7',
    'session-6_scan-2', 'session-6_scan-4', 'session-6_scan-6',
    'session-6_scan-7', 'session-7_scan-3', 'session-7_scan-5',
    'session-8_scan-5', 'session-9_scan-3', 'session-9_scan-4',
    'session-9_scan-6'.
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
parser.add_argument('--encoding_model', type=str, default='calcium_2p-wang_2025-3DCNN')
parser.add_argument('--scan_session', default='session-4_scan-7', type=str)
parser.add_argument('--images', default='tvsd', type=str)
parser.add_argument('--berg_dir', default='/scratch/giffordale95/projects/brain-encoding-response-generator', type=str)
parser.add_argument('--things_dir', default='/scratch/giffordale95/datasets/image_sets/things_database', type=str)
parser.add_argument('--nsd_dir', default='/scratch/ccn_datasets/natural-scenes-dataset', type=str)
args, unknown = parser.parse_known_args()

print('>>> Generate in silico mouse 2PC responses <<<')
print('\nInput arguments:')
for key, val in vars(args).items():
    print('{:16} {}'.format(key, val))


# =============================================================================
# Create the save directory
# =============================================================================
save_dir = os.path.join(args.berg_dir, 'cross_species_functional_comparison',
    'rsa', 'insilico_responses', f'images-{args.images}', 'mouse_2pc',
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
        img = np.array(img).transpose(2, 0, 1) # Convert to (C, H, W)
        images.append(img) # (B, C, H, W)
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
    images = np.swapaxes(np.swapaxes(images, 1, 3), 2, 3) # Convert to (B, C, H, W)


# =============================================================================
# Convert the images to grayscale, and to video format
# =============================================================================
# The mouse model (Wang et al., 2025, Nature) takes videos as input, not
# images. Hence, each image is turned into a short video: blank screen, static
# image, blank screen. This is also how the original authors present static
# images to their model ("Frame.video" in https://github.com/cajal/foundation).

# Size (in pixels) of the video frames required by the model. Each frame stands
# for the full 16:9 monitor that the mouse were watching.
frame_height = 144
frame_width = 256

# The model was trained on videos at ~30 Hz (29.967 Hz), so each frame
# corresponds to ~33 ms of stimulus. Since the model has no frame rate setting,
# stimulus durations are entirely determined by the number of frames.

# Blank frames before the image (15 frames / 30 Hz = 500 ms). The memory of the
# model is reset to zeros at the start of each video, and its 3D convolutions
# look back 12 frames (400 ms). 15 blank frames let the resulting start-up
# transient fade away, and fill this look-back window with blank screen, so
# that the responses reflect the image onset.
n_frames_pre_blank = 15

# Image frames (15 frames / 30 Hz = 500 ms). The image is repeated across
# frames since the predicted response to a static image builds up and decays
# over several hundred ms (it peaks ~230 ms after image onset for the example
# neuron in the authors' demo), and would be missed by a single frame. 500 ms
# is also the image duration used in the authors' demo.
n_frames_image = 15

# Blank frames after the image (1 frame / 30 Hz = 33 ms). The authors' videos
# of static images end with a single blank frame, at image offset. Hence, the
# last response sample falls 500 ms after image onset. Increase this value to
# also get the responses following image offset.
n_frames_post_blank = 1

n_frames = n_frames_pre_blank + n_frames_image + n_frames_post_blank

# Pixel value of the blank screen: mid-gray, as used by the original authors. A
# black screen would add a large luminance change at image onset.
blank_value = 128

# Create the videos as blank screens, into which the images are then inserted.
# The model requires integer pixel values in the range [0, 255] (uint8).
videos = np.full((len(images), n_frames, frame_height, frame_width),
    blank_value, dtype=np.uint8)
# Shape: (n_images, n_frames, height, width)

# Frames during which the image is on screen
image_frames = slice(n_frames_pre_blank, n_frames_pre_blank+n_frames_image)

# Loop across images
for i, img in enumerate(tqdm(images)):

    # Convert the image to grayscale. The model has a single (luminance) input
    # channel and was trained on grayscale videos, so it cannot process color.
    # PIL's "L" mode (0.299*R + 0.587*G + 0.114*B) is the same conversion that
    # the original authors applied to their training videos.
    img = Image.fromarray(img.transpose(1, 2, 0)).convert('L')

    # Resize the image to the largest size that fits within the video frame,
    # while preserving its aspect ratio. Stretching a square image to 16:9
    # would make its content 1.78 times wider, and cropping it to 16:9 would
    # remove 44% of it. Bilinear resampling is the filter used by the original
    # authors.
    scale = min(frame_height / img.height, frame_width / img.width)
    img_height = round(img.height * scale)
    img_width = round(img.width * scale)
    img = img.resize((img_width, img_height), Image.Resampling.BILINEAR)

    # Insert the image at the center of the image frames. The screen area not
    # covered by the image keeps the same gray as the blank screen, so that
    # nothing changes there at image onset.
    top = (frame_height - img_height) // 2
    left = (frame_width - img_width) // 2
    videos[i,image_frames,top:top+img_height,left:left+img_width] = \
        np.array(img)

# The next section reads the stimuli from the "images" variable
images = videos # Shape: (n_images, n_frames, height, width)
del videos


# =============================================================================
# Generate the in silico mouse 2pc responses
# =============================================================================
# Initialize BERG
berg = BERG(berg_dir=args.berg_dir)

# Load the encoding model
model = berg.get_encoding_model(
    args.encoding_model,
    train_session=args.scan_session
    )

# Generate the in silico mouse 2pc array responses
mouse_2pc, metadata = berg.encode(model, images, return_metadata=True)


# =============================================================================
# Save the in silico mouse 2pc responses
# =============================================================================
data = {
    'mouse_2pc': mouse_2pc,
    'metadata': metadata
}

file_name = f'insilico_mouse_2pc_responses_{args.scan_session}.npy'
np.save(os.path.join(save_dir, file_name), data)

# Delete unused variables
del mouse_2pc, data, metadata
torch.cuda.empty_cache()
gc.collect()