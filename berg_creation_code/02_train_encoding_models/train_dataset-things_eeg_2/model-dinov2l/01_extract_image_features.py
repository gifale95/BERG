"""Extract the DINOv2 features for the THINGS EEG2 images, and downsample them
using PCA.

Parameters
----------
model : str
    Name of the used encoding model.
things_eeg_2_dir : str
    Directory of the THINGS EEG2 dataset.
    https://osf.io/3jk45/
berg_dir : str
    Directory of the Brain Encoding Response Generator (BERG).
    https://github.com/gifale95/BERG
n_gpus : int
    Number of GPUs across which the image features (and PCA weights) are
    split.

"""

import argparse
import torch
import numpy as np
import os
from tqdm import tqdm
from PIL import Image
from enum import Enum


# =============================================================================
# Input arguments
# =============================================================================
parser = argparse.ArgumentParser()
parser.add_argument('--model', type=str, default='dinov2l')
parser.add_argument('--things_eeg_2_dir', default='/localscratch/giffordale95/things_eeg_2', type=str)
parser.add_argument('--berg_dir', default='/home/giffordale95/projects/brain-encoding-response-generator', type=str)
parser.add_argument('--n_gpus', type=int, default=2)
args, _ = parser.parse_known_args()

print('>>> Extract image features <<<')
print('\nInput arguments:')
for key, val in vars(args).items():
    print('{:16} {}'.format(key, val))

# Set random seed for reproducible results
seed = 20200220

# Check for GPUs. The image features (and PCA weights) are split across n_gpus
# GPUs by feature columns, and the DINOv2 model runs on the first GPU
if torch.cuda.is_available():
    assert args.n_gpus <= torch.cuda.device_count()
    devices = [f'cuda:{g}' for g in range(args.n_gpus)]
else:
    devices = ['cpu'] * args.n_gpus


# =============================================================================
# Load the images
# =============================================================================
# Load the training images
img_dir = os.path.join(args.things_eeg_2_dir, 'image_set', 'training_images')
image_list = []
for root, dirs, files in os.walk(img_dir):
    for file in files:
        if file.endswith(".jpg") or file.endswith(".JPEG"):
            image_list.append(os.path.join(root,file))
image_list.sort()
images_train = []
for file in tqdm(image_list):
    img = Image.open(file)
    img = img.resize((224, 224), Image.Resampling.LANCZOS).convert('RGB')
    images_train.append(img)
images_train = np.array(images_train)

# Load the testing images
img_dir = os.path.join(args.things_eeg_2_dir, 'image_set', 'test_images')
image_list = []
for root, dirs, files in os.walk(img_dir):
    for file in files:
        if file.endswith(".jpg") or file.endswith(".JPEG"):
            image_list.append(os.path.join(root,file))
image_list.sort()
images_test = []
for file in tqdm(image_list):
    img = Image.open(file)
    img = img.resize((224, 224), Image.Resampling.LANCZOS).convert('RGB')
    images_test.append(img)
images_test = np.array(images_test)


# =============================================================================
# Load the DINOv2-Large model
# =============================================================================
# Model configuration
class DINOv2Config(Enum):
    """Expected (n_blocks, n_features) of each DINOv2 variant."""
    dinov2_vits14 = (12, 384)
    dinov2_vitb14 = (12, 768)
    dinov2_vitl14 = (24, 1024)
    dinov2_vitg14 = (40, 1536)

# Load the DINOv2 model
model = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitl14')
model.to(devices[0])
model.eval()

# Model size information
n_blocks = len(model.blocks)
n_features = model.embed_dim
patch_size = model.patch_size
# Only the odd layers are used: layers 2, 4, ..., 24 (counting from 1), i.e.,
# the blocks with Python indices 1, 3, ..., 23
blocks_to_take = list(range(1, n_blocks, 2))
assert (n_blocks, n_features) == DINOv2Config['dinov2_vitl14'].value

# DINOv2 uses the ImageNet-1k statistics for input normalization
imagenet_mean = torch.tensor([0.485, 0.456, 0.406], device=devices[0]).view(
    1, 3, 1, 1)
imagenet_std = torch.tensor([0.229, 0.224, 0.225], device=devices[0]).view(
    1, 3, 1, 1)


# =============================================================================
# Activation extraction functions
# =============================================================================
def extract_dinov2l_activations(images, model, blocks_to_take, patch_size,
    n_features, imagenet_mean, imagenet_std, devices, batch_size,
    feature_dtype, final_norm):
    """Extract the unpooled token activations of the given transformer blocks.
 
    Every block of a plain ViT preserves both the token count and the embedding
    dimensionality, so the flattened activations of all blocks have identical
    length and can be stacked along a single block dimension.
 
    Parameters
    ----------
    images : np.ndarray
        Images of shape (batch, height, width, channels), dtype uint8, RGB.
    model : torch.nn.Module
        DINOv2 model in eval mode.
    blocks_to_take : list of int
        Indices of the transformer blocks to extract, in ascending order.
    patch_size : int
        Side length in pixels of the ViT patches.
    n_features : int
        Embedding dimensionality of the model.
    imagenet_mean : torch.Tensor
        Per-channel normalization mean, of shape (1, 3, 1, 1).
    imagenet_std : torch.Tensor
        Per-channel normalization standard deviation, of shape (1, 3, 1, 1).
    devices : list of str
        Devices across which the activations are split, by feature columns.
        The model runs on the first one.
    batch_size : int
        Number of images per forward pass.
    feature_dtype : torch.dtype
        Dtype of the stored activations.
    final_norm : bool
        Whether to apply the ViT's final LayerNorm to the block outputs.
 
    Returns
    -------
    block_features : list of torch.Tensor
        Flattened activations of shape (n_images, n_tokens * n_features *
        n_blocks), split into one contiguous chunk of feature columns per
        device (and stored on that device).
 
    """
 
    assert images.ndim == 4 and images.shape[3] == 3
    n_images = len(images)
    n_tokens = 1 + (images.shape[1] // patch_size) * (images.shape[2] //
        patch_size)
 
    # The activations are stored on the devices, so they never occupy the RAM.
    # Each device stores a contiguous chunk of the flattened feature columns.
    bounds = np.linspace(0, n_tokens * n_features * len(blocks_to_take),
        len(devices) + 1, dtype=int)
    block_features = [torch.zeros((n_images, bounds[g+1] - bounds[g]),
        dtype=feature_dtype, device=devices[g]) for g in range(len(devices))]
 
    for i in tqdm(range(0, n_images, batch_size), leave=False):
        images_batch = torch.from_numpy(np.ascontiguousarray(
            images[i:i+batch_size])).to(devices[0])
        # (batch, height, width, channels) uint8 -> (batch, channels, height,
        # width) float32, scaled to [0, 1] and standardized
        images_batch = images_batch.permute(0, 3, 1, 2).float().div_(255)
        images_batch = (images_batch - imagenet_mean) / imagenet_std
 
        with torch.inference_mode():
            block_outputs = model.get_intermediate_layers(images_batch,
                n=blocks_to_take, reshape=False, return_class_token=True,
                norm=final_norm)
 
        # Get_intermediate_layers returns the patch and class tokens separately,
        # so the class token is concatenated back in front to recover the full
        # [CLS, patches] sequence. Casting before the stack keeps the transient
        # device memory at the target precision.
        tokens = [torch.cat((class_token.unsqueeze(1), patch_tokens),
            dim=1).flatten(start_dim=1).to(feature_dtype)
            for patch_tokens, class_token in block_outputs]
        # The blocks are stacked along the last dimension and the tokens are
        # flattened, after which each device receives its chunk of feature
        # columns.
        # Shape: (batch, n_tokens * n_features * n_blocks)
        tokens = torch.stack(tokens, dim=-1).flatten(start_dim=1)
        for g, features in enumerate(block_features):
            features[i:i+len(images_batch)] = tokens[:, bounds[g]:bounds[g+1]]
        del images_batch, block_outputs, tokens
 
    return block_features


# =============================================================================
# Extract the layerwise DINOv2 activations
# =============================================================================
# Model parameters. The activations are stored on the GPUs as float16, split
# across them by feature columns: with 350 x 350 images (626 tokens) and 12
# blocks, the training features take 254 GB (16540 x 7692288 x 2 bytes), more
# than the ~180 GB of one B200. float16 precision is ample for the PCA (which
# is computed in float32).
feature_dtype = torch.float16
batch_size = 100
final_norm = 1

# Extract the DNN activations for the training images
features_train = extract_dinov2l_activations(images_train, model,
    blocks_to_take, patch_size, n_features, imagenet_mean,
    imagenet_std, devices, batch_size, feature_dtype, bool(final_norm))
# List with one array per GPU, of shape: (n_images, n_feat / n_gpus), with
# n_feat = n_tokens * n_features * n_blocks

# Extract the DNN activations for the testing images
features_test = extract_dinov2l_activations(images_test, model,
    blocks_to_take, patch_size, n_features, imagenet_mean,
    imagenet_std, devices, batch_size, feature_dtype, bool(final_norm))
# List with one array per GPU, of shape: (n_images, n_feat / n_gpus)


# =============================================================================
# Downsample the features with PCA
# =============================================================================
# The PCA transform z-scores the features with the training mean and SD, and
# multiplies them by a single weight matrix W, of shape (n_feat, n_pcs):
# pcs = ((features - mean) / sd) @ W. Since n_images << n_features, W is fitted
# from the eigendecomposition of the (n_train, n_train) Gram matrix of the
# z-scored training features Z, Z @ Z.T = U @ S**2 @ U.T, as
# W = Z.T @ U @ S**-1 (i.e., sklearn's components_.T). Everything runs on the
# GPUs, where the features are stored, over chunks of feature columns, so no
# float32 or z-scored copy of the full training features is ever created.
# Each GPU holds a contiguous chunk of the feature columns (and later the
# matching rows of W), so the only data summed across GPUs are the Gram
# matrices and the testing PC scores.
del images_train, images_test, model

# PCA parameters
n_pcs = 250
chunk_size = 2 ** 15  # Feature columns processed at once on each GPU
n_train = len(features_train[0])
n_cols_gpu = max(features.shape[1] for features in features_train)

# Downsample the training features to 250 PCs. First, the z-scoring parameters
# are computed and the Gram matrix is accumulated, over chunks of feature
# columns. Each GPU processes its own feature columns, in parallel (CUDA calls
# are asynchronous), and the Gram matrices of all GPUs are then summed.
mean = [torch.zeros(features.shape[1], device=features.device)
    for features in features_train]
sd = [torch.zeros(features.shape[1], device=features.device)
    for features in features_train]
gram = [torch.zeros((n_train, n_train), device=features.device)
    for features in features_train]
for j in tqdm(range(0, n_cols_gpu, chunk_size)):
    cols = slice(j, j+chunk_size)
    for g, features in enumerate(features_train):
        chunk_train = features[:, cols].float()
        sd[g][cols], mean[g][cols] = torch.std_mean(chunk_train, 0,
            correction=0)
        # Constant features are left unscaled, as in sklearn's StandardScaler
        sd[g][cols].masked_fill_(sd[g][cols] == 0, 1)
        chunk_train = (chunk_train - mean[g][cols]) / sd[g][cols]
        gram[g].addmm_(chunk_train, chunk_train.T)
del chunk_train
gram = sum(gram_gpu.to(devices[0]) for gram_gpu in gram)

# Eigendecomposition of the Gram matrix (in float64 for numerical precision),
# with the eigenvalues (S**2) sorted in descending order
eigval, eigvec = torch.linalg.eigh(gram.double())
del gram
eigval, eigvec = eigval.flip(0), eigvec.flip(1)
explained_variance_ratio = (eigval[:n_pcs] / eigval.sum()).cpu().numpy()

# PC scores of the training images: U @ S, which equals Z @ W
feat_train = (eigvec[:, :n_pcs] * eigval[:n_pcs].sqrt()).float().cpu().numpy()
# Shape: (n_train, n_pcs)

# PCA weight matrix W = Z.T @ U @ S**-1, built over chunks of feature rows.
# Each GPU builds the rows of W of its own feature columns.
eigvec_scaled = (eigvec[:, :n_pcs] / eigval[:n_pcs].sqrt()).float()
del eigvec
eigvec_scaled = [eigvec_scaled.to(device) for device in devices]
pca_weights = [torch.zeros((features.shape[1], n_pcs), device=features.device)
    for features in features_train]
for j in tqdm(range(0, n_cols_gpu, chunk_size)):
    cols = slice(j, j+chunk_size)
    for g, features in enumerate(features_train):
        chunk_train = ((features[:, cols].float() - mean[g][cols])
            / sd[g][cols])
        pca_weights[g][cols] = chunk_train.T @ eigvec_scaled[g]
del chunk_train, features_train
# Shape per GPU: (n_feat / n_gpus, n_pcs)

# Use the PCA weights learned on the training features to downsample the
# testing features to 250 PCs, summing the projections of the feature columns
# of all GPUs
feat_test = 0
for g, features in enumerate(features_test):
    feat_test += (((features.float() - mean[g]) / sd[g])
        @ pca_weights[g]).cpu()
feat_test = feat_test.numpy()
# Shape: (n_test, n_pcs)

# Z-scoring parameters and PCA weights, gathered from all GPUs (in the
# original feature order)
scaler_param = {
    'mean_': torch.cat([mean_gpu.cpu() for mean_gpu in mean]).numpy(),
    'scale_': torch.cat([sd_gpu.cpu() for sd_gpu in sd]).numpy()
    }
pca_weights = torch.cat([weights_gpu.cpu() for weights_gpu in
    pca_weights]).numpy()


# =============================================================================
# Save
# =============================================================================
# Save the z-scoring parameters, PCA information and PCA weight matrix. Any new
# features are downsampled to 250 PCs as:
# pcs = ((features - mean_) / scale_) @ pca_weights
save_dir = os.path.join(args.berg_dir, 'encoding_models', 'modality-eeg',
    'train_dataset-things_eeg_2', 'model-'+args.model,
    'encoding_models_weights')
os.makedirs(save_dir, exist_ok=True)
weights = {
    'scaler_param': scaler_param,
    'pca_param': pca_weights
    }
file_name = 'pca_weights.npy'
np.save(os.path.join(save_dir, file_name), weights)

# Save the train/test features
features = {
    'feat_train': feat_train,
    'feat_test': feat_test
}
np.save(os.path.join(save_dir, 'image_features.npy'), features)

print(explained_variance_ratio.sum())
print(feat_train.shape)
print(feat_test.shape)