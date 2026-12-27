"""Create the representational similarity matrices (RDMs) later used for RSA.
To reduce data storage and memory usage, only the lower triangle of the RDMs is
saved.

For human fMRI, one correlation-based RDM is build for each of the 8 subjects
and for each of the 180 HCP ROIS, using vertices with above-threshold
prediction accuracy scores (at least 25 vertices per ROI; if no vertices with
above-threshold prediction accuracy scores are available, pick the 25 vertices
with highest prediction accuracy scores). For searchlight RSA, the RDMs are
created directly in the RSA analysis code and not saved.

For human EEG, one pairwise-decoding-based RDM is built for each of the 10
subjects and for each time point, using responses from occipital and parietal
channels.

For macaque utah array, one correlation-based RDM is built for each of the 2
macaques and for each ROI, using electrodes with above-threshold prediction
accuracy scores. The RDMs are created using either time-resolved in silico
macaque utah array responses, or using responses averaged across time windows
centered on the peak response of each ROI (these time windows are provided in
the TVSD paper). 

For mice 2PC, one correlation-based RDM is built for each ROI and for each scan
session model, using neurons with above-threshold prediction accuracy scores
and with above-threshold variance (to exclude neurons with peripheral receptive
fields which do not respond to centrally-presented images). If the model of a
given scan session doesn't have at least 10 neurons surviving the threshold for
a given ROI, then the RDM is not computed for that ROI. The RDMs are then
averaged across scan sessions to obtain one RDM per ROI. The RDMs are created
using either time-resolved in silico mice 2CP responses, or using responses
averaged from 67 ms after image onset until the end of the response.

Parameters
----------
neural_data_type : str
    The neural data type (i.e., species, neural recording modality) of the in
    silico neural responses. Possible values are: 'human_fmri', 'human_eeg',
    'macaque_utah_array', 'mice_2pc'.
encoding_model : str
    The name of BERG's encoding model used for generating the in silico neural
    responses.
human_fmri_subjects : list
    The subject identifiers for the fMRI encoding models. Since the used
    encoding models are trained on NSD data, valid subject identifiers are
    integers from 1 to 8.
human_fmri_prediction_accuracy_threshold : float
    The threshold on the prediction accuracy (Pearson's r) for human fMRI
    vertex selection.
human_eeg_subject : int
    The subject identifier for the EEG encoding models. Since the used
    encoding models are trained on THINGS EEG2 data, valid subject identifiers
    are integers from 1 to 10.
human_eeg_channels : string
    String containing the human EEG EEG channel type(s) retained for the
    analyses, separated by a comma. Possible values are: 'O' (occipital), 'P'
    (posterior), 'T' (temporal), 'C' (central), 'F' (frontal). Alternatively,
    the list can also contain the names of the individual channels used.
macaque_subjects : list
    List of subject identifiers for the macaque encoding models. Since the used
    encoding models are trained on TVSD data, valid subject identifiers are
    integers 'N' and 'F'.
macaque_prediction_accuracy_threshold : float
    The threshold on the prediction accuracy (Pearson's r) for macaque utah
    array electrode selection.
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
mice_prediction_accuracy_threshold : float
    The threshold on the prediction accuracy (Pearson's r) for mice 2PC neuron
    selection.
animal_time : str
    If 'resolved', use the resolved macaque and mice neural response time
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
from scipy.stats import zscore

parser = argparse.ArgumentParser()
parser.add_argument('--neural_data_type', type=str, default='mice_2pc')
parser.add_argument('--encoding_model', type=str, default='calcium_2p-wang_2025-3DCNN')
parser.add_argument('--human_fmri_subjects', type=list, default=[1, 2, 3, 4, 5, 6, 7, 8])
parser.add_argument('--human_fmri_prediction_accuracy_threshold', type=float, default=0.5)
parser.add_argument('--human_eeg_subject', type=int, default=1)
parser.add_argument('--human_eeg_channels', default='O,P', type=lambda s: s.split(','))
parser.add_argument('--macaque_subjects', type=list, default=['N', 'F'])
parser.add_argument('--macaque_prediction_accuracy_threshold', type=float, default=0.5)
parser.add_argument('--mice_scan_sessions', type=list, default=['session-4_scan-7',
    'session-5_scan-6', 'session-5_scan-7', 'session-6_scan-2',
    'session-6_scan-4', 'session-6_scan-6', 'session-6_scan-7',
    'session-7_scan-3', 'session-7_scan-5', 'session-8_scan-5',
    'session-9_scan-3', 'session-9_scan-4', 'session-9_scan-6'])
parser.add_argument('--mice_prediction_accuracy_threshold', type=float, default=0.5)
parser.add_argument('--animal_time', type=str, default='resolved')
parser.add_argument('--images', type=str, default='tvsd')
parser.add_argument('--berg_dir', type=str, default='/scratch/giffordale95/projects/brain-encoding-response-generator')
parser.add_argument('--nsd_dir', type=str, default='/scratch/ccn_datasets/natural-scenes-dataset')
args, unknown = parser.parse_known_args()

print('>>> Create RDMs <<<')
print('\nInput arguments:')
for key, val in vars(args).items():
    print('{:16} {}'.format(key, val))


# =============================================================================
# Vectorized correlation functions
# =============================================================================
def corr_matrix_2d(X):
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


def corr_matrix_3d(X):
    """
    Computes the correlation matrix of the input data.
    Parameters
    ----------
    X : (M, N, T) float array
        Input data matrix with M samples, N features and T time points.

    Returns
    -------
    corr : (M, M, T) float array
        Correlation matrix of the input data.
    """

    X = np.ascontiguousarray(X.transpose(2, 0, 1), dtype=np.float32) # (Times, Images, Vertices)
    X -= X.mean(-1, keepdims=True)
    X /= np.linalg.norm(X, axis=-1, keepdims=True)

    return (X @ X.transpose(0, 2, 1)).transpose(1, 2, 0)


# =============================================================================
# Create the human fMRI RDMs
# =============================================================================
# For human fMRI, one correlation-based RDM is build for each of the 8 subjects
# and for each of the 180 HCP ROIS, using vertices with above-threshold
# prediction_accuracy scores (at least 25 vertices per ROI; if no vertices with
# above-threshold prediction_accuracy scores are available, pick the 25
# vertices with highest prediction_accuracy scores). For searchlight RSA, the
# RDMs are created directly in the RSA analysis code and not saved.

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
                    roi_acc = np.nan_to_num(
                        insilico_resp['metadata']['encoding_models']\
                        [f'{hemi}_correlation_nsdcore'][idx_roi])
                else:
                    roi_resp = np.append(
                        roi_resp, insilico_resp[f'fmri_{hemi}'][:,idx_roi], 1)
                    roi_acc = np.nan_to_num(np.append(roi_acc,
                        insilico_resp['metadata']['encoding_models']\
                        [f'{hemi}_correlation_nsdcore'][idx_roi]))

            # Prediction accuracy thresholding
            min_vertex = 25
            idx_acc = roi_acc >= args.human_fmri_prediction_accuracy_threshold
            if np.sum(idx_acc) < min_vertex:
                idx_acc = np.argsort(roi_acc)[-min_vertex:]
            roi_resp = roi_resp[:,idx_acc]

            # Compute the RDM, and store its lower triangle
            rdm = 1 - corr_matrix_2d(roi_resp.T)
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
        file_name = f'human_fmri_rdms_sub-{sub:02d}.npy'
        np.save(os.path.join(save_dir, file_name), data)
        del data, rdms, insilico_resp


# =============================================================================
# Create the human EEG RDMs
# =============================================================================
# For human EEG, one pairwise-decoding-based RDM is built for each of the 10
# subjects and for each time point, using responses from occipital and parietal
# channels.

if args.neural_data_type == 'human_eeg':

    # Load the in silico human EEG responses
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
    file_name = f'human_eeg_rdms_sub-{args.human_eeg_subject:02d}.npy'
    np.save(os.path.join(save_dir, file_name), data)


# =============================================================================
# Create the macaque utah array RDMs
# =============================================================================
# For macaque utah array, one correlation-based RDM is built for each of the 2
# macaques and for each ROI, using electrodes with above-threshold prediction
# accuracy scores. The RDMs are created using either time-resolved in silico
# macaque utah array responses, or using responses averaged across time windows
# centered on the peak response of each ROI (these time windows are provided
# in the TVSD paper). 

if args.neural_data_type == 'macaque_utah_array':

    # Loop across subjects
    for sub in tqdm(args.macaque_subjects):

        # Load the in silico macaque utah array responses
        data_dir = os.path.join(args.berg_dir,
            'cross_species_functional_comparison', 'rsa', 'insilico_responses',
            f'images-{args.images}', args.neural_data_type, args.encoding_model,
            f'insilico_macaque_utah_array_responses_sub-{sub}.npy')
        insilico_resp = np.load(data_dir, allow_pickle=True).item()

        # Get the RDM lower triangle indices
        tril_idx = np.tril_indices(len(insilico_resp['macaque_utah_array']),
            k=-1)

        # Divide the in silico neural responses and prediction accuracy into
        # ROIs
        roi_resp = {}
        roi_acc = {}
        rois = {
            'V1': 0,
            'V4': 1,
            'IT': 2
        }
        roi_assignments = insilico_resp['metadata']['roi']['roi_assignments']
        for key, val in rois.items():
            idx_roi = roi_assignments == val
            roi_resp[key] = insilico_resp['macaque_utah_array'][:,idx_roi]
            roi_acc[key] = \
                insilico_resp['metadata']['encoding_model']\
                ['all_training_splits']['correlation_results'][idx_roi]

        # Prediction accuracy electrode selection (each electrode is scored
        # using its prediction accuracy score across a time window centered on
        # the peak response of the ROI that the electrode belongs to)
        time_windows = { # in milliseconds
            'V1': (25, 125),
            'V4': (50, 150),
            'IT': (75, 175)
        }
        times = insilico_resp['metadata']['utah_array']['times']
        for roi, (start, end) in time_windows.items():
            idx_time = (times >= start) & (times <= end)
            roi_acc[roi] = np.mean(roi_acc[roi][:,idx_time], 1)
        for key, val in roi_acc.items():
            idx = val >= args.macaque_prediction_accuracy_threshold
            roi_resp[key] = roi_resp[key][:,idx]

        # If requested, average the macaque utah array responses of each ROI
        # using time windows centered on the peak response of each ROI (these
        # time windows are provided in the TVSD paper)
        if args.animal_time == 'averaged':
            for roi, (start, end) in time_windows.items():
                idx_time = (times >= start) & (times <= end)
                roi_resp[roi] = np.mean(roi_resp[roi][:,:,idx_time], 2)

        # Create the RDMs
        rdms = {}
        if args.animal_time == 'resolved':
            for roi in rois.keys():
                rdm = 1 - corr_matrix_3d(roi_resp[roi])
                rdms[roi] = rdm[tril_idx]
                del rdm
        elif args.animal_time == 'averaged':
            for roi in rois.keys():
                rdm = 1 - corr_matrix_2d(roi_resp[roi].T)
                rdms[roi] = rdm[tril_idx]
                del rdm

        # Save the RDMs
        data = {
            'rdms': rdms,
            'metadata': insilico_resp['metadata']
            }
        save_dir = os.path.join(args.berg_dir,
            'cross_species_functional_comparison', 'rsa', 'rdms',
            f'images-{args.images}', args.neural_data_type, args.encoding_model)
        os.makedirs(save_dir, exist_ok=True)
        file_name = f'macaque_utah_array_rdms_sub-{sub}_time-{args.animal_time}.npy'
        np.save(os.path.join(save_dir, file_name), data)
        del data, rdms, insilico_resp, roi_resp, roi_acc


# =============================================================================
# Load the in silico neural responses
# =============================================================================
# For mice 2PC, one correlation-based RDM is built for each ROI and for each
# scan session model, using neurons with above-threshold prediction accuracy
# scores and with above-threshold variance (to exclude neurons with peripheral
# receptive fields which do not respond to centrally-presented images). If the
# model of a given scan session doesn't have at least 10 neurons surviving the
# threshold for a given ROI, then the RDM is not computed for that ROI. The
# RDMs are then averaged across scan sessions to obtain one RDM per ROI. The
# RDMs are created using either time-resolved in silico mice 2CP responses,
# or using responses averaged from 67 ms after image onset until the end of the
# response.

if args.neural_data_type == 'mice_2pc':

    # Loop across mice scan sessions
    rdms = {
        'V1': [],
        'LM': [],
        'AL': [],
        'RL': []
    }
    metadata = []
    for s, ses in enumerate(tqdm(args.mice_scan_sessions)):

        # Load the in silico macaque utah array responses
        data_dir = os.path.join(args.berg_dir,
            'cross_species_functional_comparison', 'rsa', 'insilico_responses',
            f'images-{args.images}', args.neural_data_type, args.encoding_model,
            f'insilico_mice_2pc_responses_{ses}.npy')
        insilico_resp = np.load(data_dir, allow_pickle=True).item()
        metadata.append(insilico_resp['metadata'])

        # Get the RDM lower triangle indices
        tril_idx = np.tril_indices(len(insilico_resp['mice_2pc']), k=-1)

        # Divide the in silico neural responses and prediction accuracy into
        # ROIs
        roi_resp = {}
        roi_acc = {}
        roi_masks = insilico_resp['metadata']['calcium_2p']['roi']
        for key, val in roi_masks.items():
            idx_roi = np.where(val)[0]
            roi_resp[key] = insilico_resp['mice_2pc'][:,:,idx_roi]
            roi_acc[key] = \
                insilico_resp['metadata']['encoding_model']['cc_abs'][idx_roi]

        # Prediction accuracy neuron selection
        for key, val in roi_acc.items():
            idx = val >= args.mice_prediction_accuracy_threshold
            roi_resp[key] = roi_resp[key][:,:,idx]

        # Exclude neurons with peripheral receptive fields which do not respond
        # to centrally-presented images. Select good neurons based on the SD of
        # the responses across images: since the model has no noise, any SD
        # above zero is image signal
        for roi in roi_masks.keys():
            image_signal = roi_resp[roi].std(0)
            # Only use image-presentation frames (exclude the first 15 frames
            # of pre-image blank presentation)
            n_frames_pre_blank = 15
            start = n_frames_pre_blank + 2
            image_signal = np.mean(image_signal[start:], 0)
            idx = image_signal > 0.5
            roi_resp[roi] = roi_resp[roi][:,:,idx]

        # If requested, average the mice 2PC responses of each ROI from 67 to
        # 500 ms after image onset. The first two image frames (0 and 33 ms)
        # are left out, since V1 starts responding at ~40-50 ms
        if args.animal_time == 'averaged':
            n_frames_pre_blank = 15
            start = n_frames_pre_blank + 2
            for roi in roi_masks.keys():
                roi_resp[roi] = np.mean(roi_resp[roi][:,start:], 1)
            # Shape: (n_images, n_neurons)
        # Otherwise, only keep the frames from image onset (0 to 500 ms).
        # Before that the responses are identical for all images, so that the
        # RDMs are not defined
        elif args.animal_time == 'resolved':
            for roi in roi_masks.keys():
                roi_resp[roi] = roi_resp[roi][:,n_frames_pre_blank:]
            # Shape: (n_images, n_frames, n_neurons)

        # Z-score the responses of each neuron (and time point) across images
        for key, val in roi_resp.items():
            roi_resp[key] = zscore(val, 0)

        # Create the RDMs
        # Create the RDMs. Leave out ROIs with too few neurons in this scan
        # session, since correlations across a handful of neurons are
        # unreliable (and not defined for a single neuron)
        min_neurons = 10
        rois = [r for r in roi_masks.keys()
            if roi_resp[r].shape[-1] >= min_neurons]
        if args.animal_time == 'resolved':
            for roi in rois:
                rdm = 1 - corr_matrix_3d(roi_resp[roi].transpose(0, 2, 1))
                rdms[roi].append(rdm[tril_idx])
                del rdm
        elif args.animal_time == 'averaged':
            for roi in rois:
                rdm = 1 - corr_matrix_2d(roi_resp[roi].T)
                rdms[roi].append(rdm[tril_idx])
                del rdm

    # Average the RDMs across scan sessions
    for roi in rdms.keys():
        rdms[roi] = np.nanmean(rdms[roi], 0)

    # Save the RDMs
    data = {
        'rdms': rdms,
        'metadata': metadata
        }
    save_dir = os.path.join(args.berg_dir,
        'cross_species_functional_comparison', 'rsa', 'rdms',
        f'images-{args.images}', args.neural_data_type, args.encoding_model)
    os.makedirs(save_dir, exist_ok=True)
    file_name = f'mice_2pc_rdms_time-{args.animal_time}.npy'
    np.save(os.path.join(save_dir, file_name), data)
    del data, rdms, insilico_resp, roi_resp, roi_acc