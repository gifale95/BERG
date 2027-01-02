"""Perform RSA between human (fMRI or EEG) and animal (monkey or mouse) in
silico responses to images.

The RSA is performed independently for each human fMRI ROI or EEG time point,
and independently for each animal ROI (and optionally time point if using
time-resolved animal data).

This code additionally computes partial correlation scores for each animal ROI,
isolating the human neural response variance uniquely explained by each animal
ROI (i.e., the human variance explained beyond the remaining animal ROIs). 

For speed, the scores of all human ROIs (or time points) and all animal time
points are computed at once using matrix products, instead of fitting separate
linear regressions for each score.

Parameters
----------
human_neural_data_type : str
    Whether the human neural data is fMRI ('human_fmri') or EEG ('human_eeg').
human_encoding_model : str
    The name of BERG's encoding model used for generating the in silico human
    neural responses.
human_fmri_subjects : list
    The subject identifiers for the fMRI encoding models. Since the used
    encoding models are trained on NSD data, valid subject identifiers are
    integers from 1 to 8.
human_eeg_subjects : list
    The subject identifiers for the EEG encoding models. Since the used
    encoding models are trained on THINGS EEG2 data, valid subject identifiers
    are integers from 1 to 10.
animal_neural_data_type : str
    Whether the anmial neural data is macaque ('macaque_utah_array') or mouse
    ('mouse_2pc').
animal_encoding_model : str
    The name of BERG's encoding model used for generating the in silico animal
    neural responses.
macaque_subjects : list
    List of subject identifiers for the macaque encoding models. Since the used
    encoding models are trained on TVSD data, valid subject identifiers are
    integers 'N' and 'F'.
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
animal_time : str
    If 'resolved', use the resolved macaque and mouse neural response time
    courses. If 'averaged', use time-averaged responses.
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

parser = argparse.ArgumentParser()
parser.add_argument('--human_neural_data_type', type=str, default='human_fmri')
parser.add_argument('--human_encoding_model', type=str, default='fmri-nsd_fsaverage-huze')
parser.add_argument('--human_fmri_subjects', default=[1, 2, 3, 4, 5, 6, 7, 8], type=list)
parser.add_argument('--human_eeg_subjects', default=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10], type=list)
parser.add_argument('--animal_neural_data_type', type=str, default='mouse_2pc')
parser.add_argument('--animal_encoding_model', type=str, default='calcium_2p-wang_2025-3DCNN')
parser.add_argument('--macaque_subjects', default=['N', 'F'], type=list)
parser.add_argument('--mouse_scan_sessions', type=list, default=['session-4_scan-7',
    'session-5_scan-6', 'session-5_scan-7', 'session-6_scan-2',
    'session-6_scan-4', 'session-6_scan-6', 'session-6_scan-7',
    'session-7_scan-3', 'session-7_scan-5', 'session-8_scan-5',
    'session-9_scan-3', 'session-9_scan-4', 'session-9_scan-6'])
parser.add_argument('--animal_time', type=str, default='resolved')
parser.add_argument('--images', default='tvsd', type=str)
parser.add_argument('--berg_dir', default='/scratch/giffordale95/projects/brain-encoding-response-generator', type=str)
args, unknown = parser.parse_known_args()

print('>>> RSA <<<')
print('\nInput arguments:')
for key, val in vars(args).items():
    print('{:16} {}'.format(key, val))


# =============================================================================
# Load the RDMs
# =============================================================================
# Load the human RDMs
human_rdms = []
human_metadata = []
data_dir = os.path.join(args.berg_dir, 'cross_species_functional_comparison',
    'rsa', 'rdms', f'images-{args.images}', args.human_neural_data_type,
    args.human_encoding_model)
if args.human_neural_data_type == 'human_fmri':
    subjects = args.human_fmri_subjects
elif args.human_neural_data_type == 'human_eeg':
    subjects = args.human_eeg_subjects
for sub in subjects:
    file_name = f'{args.human_neural_data_type}_rdms_sub-{sub:02d}.npy'
    data = np.load(os.path.join(data_dir, file_name), allow_pickle=True).item()
    human_rdms.append(data['rdms'])
    human_metadata.append(data['metadata'])
    del data

# Load the animal RDMs
animal_rdms = []
animal_metadata = []
data_dir = os.path.join(args.berg_dir, 'cross_species_functional_comparison',
    'rsa', 'rdms', f'images-{args.images}', args.animal_neural_data_type,
    args.animal_encoding_model)
if args.animal_neural_data_type == 'macaque_utah_array':
    for sub in args.macaque_subjects:
        file_name = \
            f'macaque_utah_array_rdms_sub-{sub}_time-{args.animal_time}.npy'
        data = np.load(os.path.join(data_dir, file_name),
            allow_pickle=True).item()
        animal_rdms.append(data['rdms'])
        animal_metadata.append(data['metadata'])
        del data
elif args.animal_neural_data_type == 'mouse_2pc':
    for ses in args.mouse_scan_sessions:
        file_name = f'mouse_2pc_rdms_{ses}_time-{args.animal_time}.npy'
        data = np.load(os.path.join(data_dir, file_name),
            allow_pickle=True).item()
        animal_rdms.append(data['rdms'])
        animal_metadata.append(data['metadata'])
        del data


# =============================================================================
# Correlation and partial correlation functions
# =============================================================================
def standardize_rdms(rdms):
    """
    Center the RDMs and scale them to unit length, so that the dot product of
    two RDMs is their Pearson correlation.

    Parameters
    ----------
    rdms : float
        RDMs of shape (n_image_pairs,) or (n_image_pairs, n_rdms).

    Returns
    -------
    rdms : float
        Standardized RDMs of shape (n_image_pairs, n_rdms).
    """

    # Use double precision, since the correlations are sums over many image
    # pairs
    rdms = rdms.reshape(len(rdms), -1).astype(np.float64)
    rdms -= rdms.mean(0)
    rdms /= np.linalg.norm(rdms, axis=0)

    return rdms


def rsa_scores(rdms_human, rdms_animal, animal_time):
    """
    Compute the correlation between human and animal RDMs, and the partial
    correlation given the RDMs of the remaining animal ROIs.

    The partial correlations are derived from the correlations between all
    RDMs. This is equivalent to regressing the RDMs of the remaining animal ROIs
    out of the human and animal RDMs, and correlating the residuals.

    Parameters
    ----------
    rdms_human : float
        Standardized human RDMs of shape (n_image_pairs, n_human_rdms).
    rdms_animal : dict
        Standardized animal RDMs of all ROIs, each of shape
        (n_image_pairs, n_animal_times).
    animal_time : str
        Whether the animal RDM time is 'averaged' or 'resolved'.

    Returns
    -------
    corr : float
        RSA correlation scores of shape (n_human_rdms, n_animal_rois) if
        'averaged', or (n_human_rdms, n_animal_rois, n_animal_times) if
        'resolved'.
    part_corr : float
        RSA partial correlation scores, with the same shape.
    """

    rdms_animal = list(rdms_animal.values())
    n_rois = len(rdms_animal)

    # Correlations between human and animal RDMs
    corr = np.stack([rdms_human.T @ rdm for rdm in rdms_animal], 1)
    # Shape: (n_human_rdms, n_animal_rois, n_animal_times)

    # Correlations between the RDMs of different animal ROIs
    corr_animal = np.array([[np.sum(rdm_1 * rdm_2, 0) for rdm_2 in rdms_animal]
        for rdm_1 in rdms_animal])
    # Shape: (n_animal_rois, n_animal_rois, n_animal_times)

    part_corr = np.zeros(corr.shape)
    for t in range(corr.shape[2]):
        for r in range(n_rois):

            # Correlations of the human RDMs and of the animal RDM of interest
            # with the RDMs of the other animal ROIs
            others = np.delete(np.arange(n_rois), r)
            corr_hum_oth = corr[:,others,t].T
            corr_ani_oth = corr_animal[others,r,t]
            corr_oth = corr_animal[np.ix_(others, others, [t])][:,:,0]

            # Regression weights of the other animal ROIs
            weights_hum = np.linalg.solve(corr_oth, corr_hum_oth)
            weights_ani = np.linalg.solve(corr_oth, corr_ani_oth)

            # Covariance and variances of the residuals
            cov = corr[:,r,t] - weights_ani @ corr_hum_oth
            var_hum = 1 - np.sum(weights_hum * corr_hum_oth, 0)
            var_ani = 1 - weights_ani @ corr_ani_oth
            part_corr[:,r,t] = cov / np.sqrt(var_hum * var_ani)

    if animal_time == 'averaged':
        corr = corr[:,:,0]
        part_corr = part_corr[:,:,0]

    return corr, part_corr


# =============================================================================
# Compute the RSA correlation and partial correlation scores (human fMRI)
# =============================================================================
if args.human_neural_data_type == 'human_fmri':

    # Create the RSA correlation and partial correlation empty dictionaries
    n_human_sub = len(human_rdms)
    human_rois = list(human_rdms[0].keys())
    n_animal_sub = len(animal_rdms)
    animal_rois = list(animal_rdms[0].keys())
    if args.animal_time == 'resolved':
        n_animal_times = animal_rdms[0][animal_rois[0]].shape[1]
    rsa_corr = {}
    rsa_part_corr = {}
    for roi_hum in human_rois:
        rsa_corr[roi_hum] = {}
        rsa_part_corr[roi_hum] = {}
        for roi_ani in animal_rois:
            if args.animal_time == 'resolved':
                rsa_corr[roi_hum][roi_ani] = np.zeros((n_human_sub,
                    n_animal_sub, n_animal_times))
                rsa_part_corr[roi_hum][roi_ani] = np.zeros((n_human_sub,
                    n_animal_sub, n_animal_times))
            elif args.animal_time == 'averaged':
                rsa_corr[roi_hum][roi_ani] = np.zeros((n_human_sub,
                    n_animal_sub))
                rsa_part_corr[roi_hum][roi_ani] = np.zeros((n_human_sub,
                    n_animal_sub))

    # Loop across animal subjects (or scan sessions for mouse)
    for s_ani, rdms_ani in enumerate(tqdm(animal_rdms)):
        rdms_ani = {roi: standardize_rdms(rdm) for roi, rdm in rdms_ani.items()}

        # Loop across human subjects
        for s_hum, rdms_hum in enumerate(human_rdms):

            # Compute the scores of all human ROIs at once
            rdms_hum = standardize_rdms(np.stack(
                [rdms_hum[roi] for roi in human_rois], 1))
            corr, part_corr = rsa_scores(rdms_hum, rdms_ani, args.animal_time)

            # Store the scores
            for r_hum, roi_hum in enumerate(human_rois):
                for r_ani, roi_ani in enumerate(rdms_ani.keys()):
                    rsa_corr[roi_hum][roi_ani][s_hum,s_ani] = corr[r_hum,r_ani]
                    rsa_part_corr[roi_hum][roi_ani][s_hum,s_ani] = \
                        part_corr[r_hum,r_ani]


# =============================================================================
# Compute the RSA correlation and partial correlation scores (human EEG)
# =============================================================================
if args.human_neural_data_type == 'human_eeg':

    # Create the RSA correlation and partial correlation empty dictionaries
    n_human_sub = len(human_rdms)
    n_human_times = human_rdms[0].shape[1]
    n_animal_sub = len(animal_rdms)
    animal_rois = list(animal_rdms[0].keys())
    if args.animal_time == 'resolved':
        n_animal_times = animal_rdms[0][animal_rois[0]].shape[1]
    rsa_corr = {}
    rsa_part_corr = {}
    for roi_ani in animal_rois:
        if args.animal_time == 'resolved':
            rsa_corr[roi_ani] = np.zeros((n_human_sub, n_human_times,
                n_animal_sub, n_animal_times))
            rsa_part_corr[roi_ani] = np.zeros((n_human_sub, n_human_times,
                n_animal_sub, n_animal_times))
        elif args.animal_time == 'averaged':
            rsa_corr[roi_ani] = np.zeros((n_human_sub, n_human_times,
                n_animal_sub))
            rsa_part_corr[roi_ani] = np.zeros((n_human_sub, n_human_times,
                n_animal_sub))

    # Loop across animal subjects (or scan sessions for mouse)
    for s_ani, rdms_ani in enumerate(tqdm(animal_rdms)):
        rdms_ani = {roi: standardize_rdms(rdm) for roi, rdm in rdms_ani.items()}

        # Loop across human subjects
        for s_hum, rdms_hum in enumerate(human_rdms):

            # Compute the scores of all human time points at once
            rdms_hum = standardize_rdms(rdms_hum)
            corr, part_corr = rsa_scores(rdms_hum, rdms_ani, args.animal_time)

            # Store the scores
            for r_ani, roi_ani in enumerate(rdms_ani.keys()):
                rsa_corr[roi_ani][s_hum,:,s_ani] = corr[:,r_ani]
                rsa_part_corr[roi_ani][s_hum,:,s_ani] = part_corr[:,r_ani]


# =============================================================================
# Save the RSA correlation and partial correlation results
# =============================================================================
results = {
    'rsa_corr': rsa_corr,
    'rsa_part_corr': rsa_part_corr,
    'human_metadata': human_metadata,
    'animal_metadata': animal_metadata
}

save_dir = os.path.join(args.berg_dir, 'cross_species_functional_comparison',
    'rsa', 'rsa_results', f'images-{args.images}',
    f'{args.human_neural_data_type}_{args.human_encoding_model}',
    f'{args.animal_neural_data_type}_{args.animal_encoding_model}')
os.makedirs(save_dir, exist_ok=True)

file_name = f'rsa_time-{args.animal_time}.npy'

np.save(os.path.join(save_dir, file_name), results)