"""Create the representational similarity matrices (RDMs) later used for RSA.
To reduce data storage and memory usage, only the lower triangle of the RDMs is
saved.

For human fMRI, one correlation-based RDM is build for each of the 8 subjects
and for each of the 180 HCP ROIS, using vertices with above-threshold NCSNR
scores (at least 50 vertices per ROI; if no vertices with above-threshold NCSNR
scores are available, pick the 50 vertices with highest NCSNR scores). For
searchlight RSA, the RDMs are created directly in the RSA analysis code and not
saved.

For human EEG, one pairwise-decoding-based RDM is built for each of the 10
subjects and for each time point, using responses from occipital and parietal
channels.

For monkey utah array, one correlation-based RDM is built for each of the 2
monkeys and for each ROI, using electrodes with above-threshold noise ceiling
scores.

For mice 2PC, one correlation-based RDM is built for each ROI and for each scan
session model, using neurons with above-threshold noise ceiling scores and with
above-threshold variance (to exclude neurons with peripheral receptive fields
which do not respond to centrally-presented images). The RDMs are then averaged
across scan sessions to obtain one RDM per ROI.

Parameters
----------
neural_data_type : str
    The neural data type (i.e., species, neural recording modality) of the in
    silico neural responses. Possible values are: 'human_fmri', 'human_eeg',
    'monkey_utah_array', 'mice_2pc'.
encoding_model : str
    The name of BERG's encoding model used for generating the in silico neural
    responses.
human_fmri_subjects : list
    The subject identifiers for the fMRI encoding models. Since the used
    encoding models are trained on NSD data, valid subject identifiers are
    integers from 1 to 8.
human_eeg_subject : int
    The subject identifier for the EEG encoding models. Since the used
    encoding models are trained on THINGS EEG2 data, valid subject identifiers
    are integers from 1 to 10.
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
nsd_dir : str
    Directory of the Natural Scenes Dataset.
    https://naturalscenesdataset.org/

"""

import argparse
import os
import numpy as np
import pandas as pd
import nibabel as nib
from tqdm import tqdm
from sklearn.svm import SVC

parser = argparse.ArgumentParser()
parser.add_argument('--neural_data_type', type=str, default='human_fmri')
parser.add_argument('--encoding_model', type=str, default='fmri-nsd_fsaverage-huze')
parser.add_argument('--human_fmri_subjects', default=[1, 2, 3, 4, 5, 6, 7, 8], type=list)
parser.add_argument('--human_eeg_subject', type=int, default=1)
parser.add_argument('--human_fmri_ncsnr_threshold', default=0.2, type=float)
parser.add_argument('--human_eeg_channels', default='O,P', type=lambda s: s.split(','))
parser.add_argument('--monkey_subject', type=str, default='N')
parser.add_argument('--monkey_noise_ceiling_threshold', type=float, default=20) # !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
parser.add_argument('--mice_scan_sessions', default=['session-4_scan-7',
    'session-5_scan-6', 'session-5_scan-7', 'session-6_scan-2',
    'session-6_scan-4', 'session-6_scan-6', 'session-6_scan-7',
    'session-7_scan-3', 'session-7_scan-5', 'session-8_scan-5',
    'session-9_scan-3', 'session-9_scan-4', 'session-9_scan-6'], type=list)
parser.add_argument('--mice_noise_ceiling_threshold', type=float, default=20) # !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
parser.add_argument('--animal_time', type=str, default='resolved')
parser.add_argument('--images', default='tvsd', type=str)
parser.add_argument('--berg_dir', default='/scratch/giffordale95/projects/brain-encoding-response-generator', type=str)
parser.add_argument('--nsd_dir', default='/scratch/ccn_datasets/natural-scenes-dataset', type=str)
args, unknown = parser.parse_known_args()

print('>>> Create RDMs <<<')
print('\nInput arguments:')
for key, val in vars(args).items():
    print('{:16} {}'.format(key, val))


# =============================================================================
# Vectorized correlation functions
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
# Create the human fMRI RDMs
# =============================================================================
# For human fMRI, one correlation-based RDM is build for each of the 8 subjects
# and for each of the 180 HCP ROIS, using vertices with above-threshold NCSNR
# scores (at least 50 vertices per ROI; if no vertices with above-threshold
# NCSNR scores are available, pick the 50 vertices with highest NCSNR scores).
# For searchlight RSA, the RDMs are created directly in the RSA analysis code
# and not saved.

if args.neural_data_type == 'human_fmri':

    # Loop across subjects
    for sub in tqdm(args.human_fmri_subjects):

        # Load the in silico human fMRI responses
        data_dir = os.path.join(args.berg_dir,
            'cross_species_functional_comparison', 'rsa', 'insilico_responses',
            f'images-{args.images}', args.neural_data_type, args.encoding_model,
            f'insilico_fmri_responses_sub-{sub:02d}.npy')
        insilico_resp = np.load(data_dir, allow_pickle=True).item()

        # Load the HCP ROI labels
        roi_label_file = os.path.join(args.nsd_dir, 'nsddata', 'freesurfer',
            'fsaverage', 'label', 'HCP_MMP1.mgz.ctab')
        roi_label = pd.read_csv(roi_label_file, sep=r"\s+", header=None,
            names=["id", "label"])
        hcp_rois = roi_label['label'].to_list()
        hcp_rois.remove("Unknown")

        # Load the HCP ROI maps
        roi_map = {}
        lh_roi_file = os.path.join(args.nsd_dir, 'nsddata', 'freesurfer',
            'fsaverage', 'label', 'lh.HCP_MMP1.mgz')
        roi_map['lh'] = np.squeeze(nib.load(lh_roi_file).get_fdata())
        rh_roi_file = os.path.join(args.nsd_dir, 'nsddata', 'freesurfer',
            'fsaverage', 'label', 'rh.HCP_MMP1.mgz')
        roi_map['rh'] = np.squeeze(nib.load(rh_roi_file).get_fdata())

        # Get the RDM lower triangle indices
        tril_idx = np.tril_indices(len(insilico_resp['fmri_lh']), k=-1)

        # Loop across all HCP ROIs
        rdms = {}
        for roi in hcp_rois:

            # ROI vertex selection
            roi_id = roi_label[roi_label['label'] == roi].iloc[0, 0]
            for h, hemi in enumerate(['lh', 'rh']):
                idx_roi = np.zeros(163842, dtype=bool)
                idx_roi[np.where(roi_map[hemi] == roi_id)[0]] = True
                if h == 0:
                    roi_resp = insilico_resp[f'fmri_{hemi}'][:,idx_roi]
                    roi_ncsnr = \
                        insilico_resp['metadata']['fmri'][f'{hemi}_ncsnr'][idx_roi]
                else:
                    roi_resp = np.append(
                        roi_resp, insilico_resp[f'fmri_{hemi}'][:,idx_roi], 1)
                    roi_ncsnr = np.append(roi_ncsnr,
                        insilico_resp['metadata']['fmri'][f'{hemi}_ncsnr'][idx_roi])

            # NCSNR thresholding
            min_vertex = 50
            idx_ncsnr = roi_ncsnr >= args.human_fmri_ncsnr_threshold
            if np.sum(idx_ncsnr) < min_vertex:
                idx_ncsnr = np.argsort(roi_ncsnr)[-min_vertex:]
            roi_resp = roi_resp[:,idx_ncsnr]

            # Compute the RDM, and store its lower triangle
            rdm = 1 - corr_matrix(roi_resp.T)
            rdms[roi] = rdm[tril_idx]
            del roi_resp, rdm

        # Save the RDMs
        data = {
            'rdms': rdms,
            'metadata': insilico_resp['metadata']
            }
        save_dir = os.path.join(args.berg_dir,
            'cross_species_functional_comparison', 'rsa', 'rdms',
            f'images-{args.images}', args.neural_data_type, args.encoding_model)
        os.makedirs(save_dir, exist_ok=True)
        file_name = f'fmri_rdms_sub-{sub:02d}.npy'
        np.save(os.path.join(save_dir, file_name), data)
        del data, rdms, insilico_resp


# =============================================================================
# Create the human EEG RDMs
# =============================================================================
# For human EEG, one pairwise-decoding-based RDM is built for each of the 10
# subjects and for each time point, using responses from occipital and parietal
# channels.

if args.neural_data_type == 'human_eeg':

    # Load the in silico human fMRI responses
    data_dir = os.path.join(args.berg_dir,
        'cross_species_functional_comparison', 'rsa', 'insilico_responses',
        f'images-{args.images}', args.neural_data_type, args.encoding_model,
        f'insilico_eeg_responses_sub-{args.human_eeg_subject:02d}.npy')
    insilico_resp = np.load(data_dir, allow_pickle=True).item()

    # EEG channel selection
    ch_names = insilico_resp['metadata']['eeg']['ch_names']
    ch_idx = []
    for c, chan in enumerate(ch_names):
        for ch_select in args.human_eeg_channels:
            if ch_select in chan:
                ch_idx.append(c)
                break
    eeg = insilico_resp['eeg'][:,:,ch_idx]

    # RDM array of shape:
    # (Image conditions × Image conditions × EEG time points)
    rdms = np.zeros((len(eeg), len(eeg), eeg.shape[3]), dtype=np.float32)

    # Get the RDM lower triangle indices
    tril_idx = np.tril_indices(len(rdms), k=-1)

    # Create the RDMs through pairwise decoding
    # Loop over EEG time points and images
    for t in tqdm(range(eeg.shape[3])):
        for i1 in range(len(eeg)):
            for i2 in range(i1):
                # Select the image condition data
                eeg_cond_1 = eeg[i1,:,:,t]
                eeg_cond_2 = eeg[i2,:,:,t]
                # SVM target vectors
                y_train = np.zeros(((len(eeg_cond_1)-1)*2))
                y_train[int(len(y_train)/2):] = 1
                y_test = np.asarray((0, 1))
                scores = np.zeros(len(eeg_cond_1))
                # Loop across repeats (leave-one-repeat-out cross-decoding)
                for r in range(len(eeg_cond_1)):
                    # Define the train/test partitions
                    X_train = np.append(np.delete(eeg_cond_1, r, 0),
                        np.delete(eeg_cond_2, r, 0), 0)
                    X_test = np.append(np.expand_dims(eeg_cond_1[r], 0),
                        np.expand_dims(eeg_cond_2[r], 0), 0)
                    # Train the classifier
                    dec_svm = SVC(kernel='linear')
                    dec_svm.fit(X_train, y_train)
                    # Test the classifier
                    y_pred = dec_svm.predict(X_test)
                    scores[r] = sum(y_pred == y_test) / len(y_test)
                # Store the accuracy
                rdms[i1,i2,t] = np.mean(scores)
                rdms[i2,i1,t] = rdms[i1,i2,t]

    # Save the RDMs
    data = {
        'rdms': rdms[tril_idx],
        'metadata': insilico_resp['metadata']
        }
    save_dir = os.path.join(args.berg_dir,
        'cross_species_functional_comparison', 'rsa', 'rdms',
        f'images-{args.images}', args.neural_data_type, args.encoding_model)
    os.makedirs(save_dir, exist_ok=True)
    file_name = f'eeg_rdms_sub-{args.human_eeg_subject:02d}.npy'
    np.save(os.path.join(save_dir, file_name), data)


# =============================================================================
# Load the in silico neural responses
# =============================================================================
# # Load human fMRI and EEG, and monkey utah array in silico neural responses
# elif args.neural_data_type == 'monkey_utah_array':
#     data_dir = os.path.join(args.berg_dir,
#         'cross_species_functional_comparison', 'rsa', 'insilico_responses',
#         f'images-{args.images}', args.neural_data_type, args.encoding_model,
#         f'insilico__macaque_utah_array_responses_sub-{args.monkey_subject}.npy')
# if args.neural_data_type == 'human_fmri' or args.neural_data_type == 'human_eeg' or args.neural_data_type == 'monkey_utah_array':
#     insilico_resp = np.load(data_dir, allow_pickle=True).item()

# # Load mice 2PC in silico neural responses
# if args.neural_data_type == 'mice_2pc':
#     insilico_resp = []
#     for ses in args.mice_scan_sessions:
#         data_dir = os.path.join(args.berg_dir,
#             'cross_species_functional_comparison', 'rsa', 'insilico_responses',
#             f'images-{args.images}', args.neural_data_type, args.encoding_model,
#             f'insilico__mice_2pc_responses_{ses}.npy')
#         insilico_resp.append(np.load(data_dir, allow_pickle=True).item())