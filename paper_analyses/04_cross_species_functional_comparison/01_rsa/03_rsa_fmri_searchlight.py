"""Perform searchlight RSA between in silico fMRI responses and animal (monkey
or mouse) in silico responses to images.

The RSA is performed independently for each animal ROI, using animal
time-averaged responses.

Parameters
----------
fmri_encoding_model : str
    The name of BERG's encoding model used for generating the in silico fMRI
    responses in fsavarage space.
fmri_subject : int
    The subject identifier for the fMRI encoding models. Since the used
    encoding models are trained on NSD data, valid subject identifiers
    are integers from 1 to 8.
hemisphere : str
    String containing the hemisphere used for the analyses. Possible values 
    are: 'lh' (left hemisphere) and 'rh' (right hemisphere).
criterion : str
    Criterion to define the searchlight neighborhood: 'radius' for all vertices
    within a geodesic radius, 'nearest' for k-nearest neighbors.
radius_mm : float
    Geodesic radius in millimeters (default = 10 mm), if criterion is 'radius'.
k : int
    Number of nearest geodesic neighbors (default = 100), if criterion is
    'nearest'.
macaque_encoding_model : str
    The name of BERG's encoding model used for generating the in silico macaque
    neural responses.
macaque_subjects : list
    List of subject identifiers for the macaque encoding models. Since the used
    encoding models are trained on TVSD data, valid subject identifiers are
    integers 'N' and 'F'.
mouse_encoding_model : str
    The name of BERG's encoding model used for generating the in silico mouse
    neural responses.
mouse_scan_sessions : list
    List of session and scan recording. Because two-photon imaging does not
    provide stable neuron identities across recording sessions, each session
    and scan is associated with a distinct encoding model readout layer.
    Different sessions therefore have different numbers of neurons and
    independent readout weights, even when recorded from the same animal.
    Available session and scan configurations are:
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

"""

import argparse
import os
import numpy as np
from tqdm import tqdm
import h5py
from scipy.stats import zscore

parser = argparse.ArgumentParser()
parser.add_argument('--fmri_encoding_model', type=str, default='fmri-nsd_fsaverage-huze')
parser.add_argument('--fmri_subject', default=1, type=int)
parser.add_argument('--hemisphere', default='lh', type=str)
parser.add_argument('--criterion', default='nearest', type=str)
parser.add_argument('--radius_mm', default=10, type=float)
parser.add_argument('--k', default=100, type=int)
parser.add_argument('--macaque_encoding_model', type=str, default='utah_array-tvsd-vit_b_32')
parser.add_argument('--macaque_subjects', default=['N', 'F'], type=list)
parser.add_argument('--mouse_encoding_model', type=str, default='calcium_2p-wang_2025-3DCNN')
parser.add_argument('--mouse_scan_sessions', type=list, default=['session-4_scan-7',
    'session-5_scan-6', 'session-5_scan-7', 'session-6_scan-2',
    'session-6_scan-4', 'session-6_scan-6', 'session-6_scan-7',
    'session-7_scan-3', 'session-7_scan-5', 'session-8_scan-5',
    'session-9_scan-3', 'session-9_scan-4', 'session-9_scan-6'])
parser.add_argument('--images', default='tvsd', type=str)
parser.add_argument('--berg_dir', default='/scratch/giffordale95/projects/brain-encoding-response-generator', type=str)
args, unknown = parser.parse_known_args()

print('>>> Searchlight fMRI RSA <<<')
print('\nInput arguments:')
for key, val in vars(args).items():
    print('{:16} {}'.format(key, val))


# =============================================================================
# Define the vectorized correlation function
# =============================================================================
def corr_matrix(X):
    """
    Computes the correlation matrix of the input data.
    Parameters
    ----------
    X : (N, M) float array
        Input data matrix with N features and M samples.

    Returns
    -------
    corr : (M, M) float array
        Correlation matrix of the input data.
    """

    Xc = X - X.mean(axis=0)
    Xc /= np.sqrt((Xc**2).sum(axis=0))

    return (Xc.T @ Xc).astype(np.float32)


# =============================================================================
# Load the in silico fMRI responses
# =============================================================================
data_dir = os.path.join(args.berg_dir,
    'cross_species_functional_comparison', 'rsa', 'insilico_responses',
    f'images-{args.images}', 'human_fmri', args.fmri_encoding_model,
    f'insilico_fmri_responses_sub-{args.fmri_subject:02d}.npy')

data = np.load(data_dir, allow_pickle=True).item()

fmri = data[f'fmri_{args.hemisphere}'].astype(np.float32)
metadata_fmri = data['metadata']
del data


# =============================================================================
# Load the animal RDMs
# =============================================================================
# Macaque
rdms_animal = {}
metadata_macaque = {}
data_dir = os.path.join(args.berg_dir, 'cross_species_functional_comparison',
    'rsa', 'rdms', f'images-{args.images}', 'macaque_utah_array',
    args.macaque_encoding_model)
for sub in args.macaque_subjects:
    file_name = f'macaque_utah_array_rdms_sub-{sub}_time-averaged.npy'
    data = np.load(os.path.join(data_dir, file_name), allow_pickle=True).item()
    metadata_macaque[f'sub-{sub}'] = data['metadata']
    for roi in data['rdms'].keys():
        rdms_animal[('macaque',sub,roi)] = data['rdms'][roi]
    del data

# Mouse
metadata_mouse = {}
data_dir = os.path.join(args.berg_dir, 'cross_species_functional_comparison',
    'rsa', 'rdms', f'images-{args.images}', 'mouse_2pc',
    args.mouse_encoding_model)
for ses in args.mouse_scan_sessions:
    file_name = f'mouse_2pc_rdms_{ses}_time-averaged.npy'
    data = np.load(os.path.join(data_dir, file_name), allow_pickle=True).item()
    metadata_mouse[ses] = data['metadata']
    for roi in data['rdms'].keys():
        rdms_animal[('mouse',ses,roi)] = data['rdms'][roi]
    del data


# =============================================================================
# Perform searchlight RSA
# =============================================================================
# Empty RSA results arrays
rsa = {}
for key in rdms_animal.keys():
    rsa[key] = np.zeros(fmri.shape[1], dtype=np.float32)

# Access the precomputed geodesic distances
data_dir = os.path.join(args.berg_dir, 'geodesic_vertex_distances',
    'geodesic_vertex_distances_'+args.hemisphere+'.h5')
geodesic_distances = h5py.File(data_dir, 'r')['geodesic_distances']

# Lower triangle RDM indices
idx_tril = np.tril_indices(len(fmri), -1)

# Z-score the animal RDMs, so that Pearson's r with a z-scored fMRI RDM is the
# mean of their product. RDMs with NaN values result in NaN scores
rdms_animal_z = zscore(np.array(list(rdms_animal.values()), dtype=np.float32),
    axis=1)
# Shape: (n_animal_rdms, n_image_pairs)

# Loop across fMRI vertices
for v in tqdm(range(fmri.shape[1])):

    # Select the neighborhood based on the chosen criterion
    if args.criterion == 'nearest':
        # Get k-smallest distances (including the target vertex)
        neighborhood = np.argsort(geodesic_distances[v])[:args.k]
    elif args.criterion == 'radius':
        # Select all vertices whose distance is within the radius
        mask = geodesic_distances[v] <= args.radius_mm
        neighborhood = np.where(mask)[0]

    # Create the fMRI RDM
    fmri_rdm = 1 - corr_matrix(fmri[:,neighborhood].T)

    # Perform RSA with all animal RDMs at once
    fmri_rdm_z = zscore(fmri_rdm[idx_tril].astype(np.float32))
    scores = rdms_animal_z @ fmri_rdm_z / len(fmri_rdm_z)
    for key, score in zip(rdms_animal.keys(), scores):
        rsa[key][v] = score


# =============================================================================
# Save the results
# =============================================================================
results = {
    'rsa': rsa,
    'metadata_fmri': metadata_fmri,
    'metadata_macaque': metadata_macaque,
    'metadata_mouse': metadata_mouse
}

save_dir = os.path.join(args.berg_dir, 'cross_species_functional_comparison',
    'rsa', 'searchlight_rsa_results', f'images-{args.images}',
    f'macaque-{args.macaque_encoding_model}_mouse-{args.mouse_encoding_model}')
os.makedirs(save_dir, exist_ok=True)

file_name = 'searchlight_rsa_fmri_sub-' + format(args.fmri_subject, '02') + \
    '_' + args.hemisphere +  '.npy'

np.save(os.path.join(save_dir, file_name), results)