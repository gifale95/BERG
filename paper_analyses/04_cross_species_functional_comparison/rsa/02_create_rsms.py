"""Create the representational similarity matrices (RSMs) later used for RSA.
To reduce data storage and memory usage, only the lower triangle of the RSMs is
saved.

For human fMRI, one RSM is build for each of the 8 subjects and for each of the
180 HCP ROIS, using vertices with above-threshold NCSNR scores (at least 50
vertices per ROI; if no vertices with above-threshold NCSNR scores are
available, pick the 50 vertices with highest NCSNR scores). For searchlight
RSA, the RSMs are created directly in the RSA analysis code and not saved.

For human EEG, one RSM is built for each of the 8 subjects and for each time
point, using responses from occipital and parietal channels.

For monkey utah array, one RSM is built for each of the 2 monkeys and for each
ROI, using electrodes with above-threshold noise ceiling scores.

For mice 2PC, one RSM is built for each ROI and for each scan session model,
using neurons with above-threshold noise ceiling scores and with
above-threshold variance (to exclude neurons with peripheral receptive fields
which do not respond to centrally-presented images). The RSMs are then averaged
across scan sessions to obtain one RSM per ROI.

Parameters
----------
neural_data_type : str
    The neural data type (i.e., species, neural recording modality) of the in
    silico neural responses. Possible values are: 'human_fmri', 'human_eeg',
    'monkey_utah_array', 'mice_2pc'.
encoding_model : str
    The name of BERG's encoding model used for generating the in silico neural
    responses.
human_subject : int
    The subject identifier for the human fMRI (integers 1-8) or EEG (integers
    1-10) encoding models.
human_fmri_ncsnr_threshold : float
    The threshold on the noise ceiling signal-to-noise ratio (NCSNR) for
    human fMRI vertex selection.
human_eeg_channels : string
    String containing the human EEG EEG channel type(s) retained for the
    analyses, separated by a comma. Possible values are: 'O' (occipital), 'P'
    (posterior), 'T' (temporal), 'C' (central), 'F' (frontal). Alternatively,
    the list can also contain the names of the individual channels used.
monkey_subject : str
    The subject identifiers for the macaque encoding models. Since the used
    encoding models are trained on TVSD data, valid subject identifiers are
    integers 'N' and 'F'.
monkey_noise_ceiling_threshold : float
    The threshold on the noise ceiling for monkey utah array electrode
    selection.
mice_scan_sessions : list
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
mice_noise_ceiling_threshold : float
    The threshold on the noise ceiling for mice 2PC neuron selection.
animal_time : str
    If 'resolved', use the resolved monkey and mice neural response time
    courses. If 'averaged', use time-averaged responses.
images : str
    If 'tvsd', use the 100 testing images from TVSD.
    If 'things_eeg_2', use the 200 testing images from THINGS EEG2.
    If 'nsd', use the 515 testing images from NSD.
berg_dir : str
    Directory of the BERG.

"""

import argparse
import os
import numpy as np
from tqdm import tqdm
from scipy.stats import pearsonr

parser = argparse.ArgumentParser()
parser.add_argument('--neural_data_type', type=str, default='human_fmri')
parser.add_argument('--encoding_model', type=str, default='fmri-nsd_fsaverage-huze')
parser.add_argument('--human_subject', default=1, type=int)
parser.add_argument('--human_fmri_ncsnr_threshold', default=0.2, type=float)
parser.add_argument('--human_eeg_channels', default='O,P', type=lambda s: s.split(','))
parser.add_argument('--monkey_subject', type=str, default='N')
parser.add_argument('--monkey_noise_ceiling_threshold', type=float, default=) !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
parser.add_argument('--mice_scan_sessions', default=['session-4_scan-7',
    'session-5_scan-6', 'session-5_scan-7', 'session-6_scan-2',
    'session-6_scan-4', 'session-6_scan-6', 'session-6_scan-7',
    'session-7_scan-3', 'session-7_scan-5', 'session-8_scan-5',
    'session-9_scan-3', 'session-9_scan-4', 'session-9_scan-6'], type=list)
parser.add_argument('--mice_noise_ceiling_threshold', type=float, default=) !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
parser.add_argument('--animal_time', type=str, default='resolved')
parser.add_argument('--images', default='tvsd', type=str)
parser.add_argument('--berg_dir', default='/scratch/giffordale95/projects/brain-encoding-response-generator', type=str)
args, unknown = parser.parse_known_args()

print('>>> Create RSMs <<<')
print('\nInput arguments:')
for key, val in vars(args).items():
    print('{:16} {}'.format(key, val))


# =============================================================================
# Load the in silico neural responses
# =============================================================================
if args.neural_data_type == 'human_fmri':
    data_dir = os.path.join(args.berg_dir,
        'cross_species_functional_comparison', 'rsa', 'insilico_responses',
        f'images-{args.images}', 'human_fmri', args.encoding_model,
        f'insilico_fmri_responses_sub-{args.human_subject:02d}.npy')
elif args.neural_data_type == 'human_eeg':
    data_dir = os.path.join(args.berg_dir,
        'cross_species_functional_comparison', 'rsa', 'insilico_responses',
        f'images-{args.images}', 'human_eeg', args.encoding_model,
        f'insilico_eeg_responses_sub-{args.human_subject:02d}.npy')
elif args.neural_data_type == 'human_eeg':
    data_dir = os.path.join(args.berg_dir,
        'cross_species_functional_comparison', 'rsa', 'insilico_responses',
        f'images-{args.images}', 'human_fmri', args.encoding_model,
        f'insilico_eeg_responses_sub-{args.human_subject:02d}.npy')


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
# Load the test image number
# =============================================================================
# The test images consist of the 515 images that all NSD subjects saw for three
# times, and which were used to test BERG's encoding models

# Initialize BERG
berg = BERG(berg_dir=args.berg_dir)

# Get the test image number
metadata = berg.get_model_metadata(
    'fmri-nsd_fsaverage-huze',
    subject=1
)
test_img_num = metadata['encoding_models']['test_img_num']


# =============================================================================
# Load the in silico fMRI responses
# =============================================================================
data_dir = os.path.join(args.berg_dir, 'insilico_capture_of_neural_signatures',
    'fmri', 'llm_modeling', 'insilico_fmri_responses', args.encoding_model,
    'insilico_fmri_responses_sub-'+format(args.subject, '02')+'_'+
    args.hemisphere+'.npy')

data = np.load(data_dir, allow_pickle=True).item()
fmri = data['fmri'].astype(np.float32)
metadata = data['metadata']


# =============================================================================
# Create the LLM RDM
# =============================================================================
# Load the LLM
embedding_model = SentenceTransformer('all-mpnet-base-v2')

# Load the NSD image COCO IDs
info_dir = os.path.join(args.nsd_dir, 'nsddata', 'experiments', 'nsd',
    'nsd_stim_info_merged.csv') 
nsd_stim_info = np.array(pd.read_csv(info_dir, sep=',', header=0))
cocoId = nsd_stim_info[:,1]
cocoSplit = nsd_stim_info[:,2]

# Loop across test images
llm_embeddings = []
cocoSplit_img = ''
for img in tqdm(test_img_num):

    # Initialize the COCO api
    if cocoSplit[img] != cocoSplit_img:
        cocoSplit_img = cocoSplit[img]
        annFile = os.path.join(args.coco_dir, 'annotations', 'annotations',
            'captions_'+cocoSplit[img]+'.json')
        coco = COCO(annFile)

    # Get the 5 captions instances for each images
    annIds = coco.getAnnIds(imgIds=[cocoId[img]])
    annotations = coco.loadAnns(annIds)
    captions = []
    for ann in annotations:
        captions.append(ann['caption'])

    # Get the embeddings of the captions, and average them across caption
    # instances
    llm_embeddings.append(np.mean(embedding_model.encode(captions), 0))

# Format the embeddings to numpy array
llm_embeddings = np.array(llm_embeddings).astype(np.float32)

# Create the RDM
llm_rdm = 1 - corr_matrix(llm_embeddings.T)


# =============================================================================
# Perform searchlight RSA
# =============================================================================
# Empty RSA results array
rsa = np.zeros(fmri.shape[1], dtype=np.float32)

# Take the lower triangle of the behavior RDM
idx_tril = np.tril_indices(len(llm_rdm), -1)
llm_rdm_tril = llm_rdm[idx_tril]

# Access the precomputed geodesic distances
data_dir = os.path.join(args.berg_dir, 'geodesic_vertex_distances',
    'geodesic_vertex_distances_'+args.hemisphere+'.h5')
geodesic_distances = h5py.File(data_dir, 'r')['geodesic_distances']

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

    # Take the lower triangle of the fMRI RDM
    fmri_rdm_tril = fmri_rdm[idx_tril]

    # Perform RSA
    rsa[v] = pearsonr(llm_rdm_tril, fmri_rdm_tril)[0]


# =============================================================================
# Save the results
# =============================================================================
results = {
    'rsa': rsa,
    'metadata': metadata
}

save_dir = os.path.join(args.berg_dir, 'insilico_capture_of_neural_signatures',
    'fmri', 'llm_modeling', 'rsa', args.encoding_model)
os.makedirs(save_dir, exist_ok=True)

file_name = 'rsa_sub-' + format(args.subject, '02') + '_' + args.hemisphere + \
    '.npy'

np.save(os.path.join(save_dir, file_name), results)