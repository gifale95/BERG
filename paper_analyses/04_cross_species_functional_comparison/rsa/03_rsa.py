"""Perform RSA between human (fMRI or EEG) and animal (monkey or mice) in
silico responses to images.

The RSA is performed independently for each human fMRI ROI or EEG time point,
and independently for each animal ROI (and optionally time point if using
time-resolved animal data).

This code additionally computes partial correlation scores for each animal ROI,
isolating the human neural response variance uniquely explained by each animal
ROI (i.e., the human variance explained beyond the remaining animal ROIs). 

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
    Whether the anmial neural data is macaque ('macaque_utah_array') or mice
    ('mice_2pc').
animal_encoding_model : str
    The name of BERG's encoding model used for generating the in silico animal
    neural responses.
macaque_subjects : list
    List of subject identifiers for the macaque encoding models. Since the used
    encoding models are trained on TVSD data, valid subject identifiers are
    integers 'N' and 'F'.
animal_time : str
    If 'resolved', use the resolved macaque and mice neural response time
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
from sklearn.linear_model import LinearRegression

parser = argparse.ArgumentParser()
parser.add_argument('--human_neural_data_type', type=str, default='human_fmri')
parser.add_argument('--human_encoding_model', type=str, default='fmri-nsd_fsaverage-huze')
parser.add_argument('--human_fmri_subjects', default=[1, 2, 3, 4, 5, 6, 7, 8], type=list)
parser.add_argument('--human_eeg_subjects', default=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10], type=list)
parser.add_argument('--animal_neural_data_type', type=str, default='macaque_utah_array')
parser.add_argument('--animal_encoding_model', type=str, default='utah_array-tvsd-vit_b_32')
parser.add_argument('--macaque_subjects', type=list, default=['N', 'F'])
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
elif args.animal_neural_data_type == 'mice_2pc':
    file_name = f'mice_2pc_rdms_time-{args.animal_time}.npy'
    data = np.load(os.path.join(data_dir, file_name), allow_pickle=True).item()
    animal_rdms.append(data['rdms'])
    animal_metadata.append(data['metadata'])
    del data


# =============================================================================
# Correlation and partial correlation functions
# =============================================================================
def correlation(rdm_human, rdm_animal, animal_time):
    """
    Compute the correlation between human and animal RDMs.
    ----------
    rdm_human : float
        The human RDM.
    rdm_animal : float
        The animal RDM.
    animal_time : str
        Whether the animal RDM time is 'averaged' or 'resolved'.

    Returns
    -------
    corr : float
        RSA correlation score
    """

    if animal_time == 'averaged':
        corr = pearsonr(rdm_human, rdm_animal)[0]
    elif animal_time == 'resolved':
        n_times = rdm_animal.shape[1]
        corr = np.zeros(n_times)
        for t in range(n_times):
            corr[t] = pearsonr(rdm_human, rdm_animal[:,t])[0]

    return corr


def partial_correlation(rdm_human, rdms_animal, roi_animal, animal_time):
    """
    Compute the partial correlation between human and animal RDMs to quantify
    the human variance uniquely explained by each animal ROI.
    ----------
    rdm_human : float
        The human RDM.
    rdms_animal : float
        The animal RDMs (all ROIs).
    roi_animal : str
        The animal ROI for which the partial correlation is computed.
    animal_time : str
        Whether the animal RDM time is 'averaged' or 'resolved'.

    Returns
    -------
    part_corr : float
        RSA partial correlation score
    """

    # Get the animal RDM for the ROI of interest and for the other ROIs
    rdm_ani_roi = rdms_animal[roi_animal]
    other_rois = [roi for roi in rdms_animal.keys() if roi != roi_animal]
    rdm_ani_other = np.transpose(np.array(
        [rdms_animal[roi] for roi in other_rois]), (1,0,2))

    if animal_time == 'averaged':
        # Regress out the variance of the other animal ROIs from the human and
        # animal RDMs
        reg = LinearRegression()
        reg.fit(rdm_ani_other, np.expand_dims(rdm_human, -1))
        rdm_human_resid = rdm_human - np.squeeze(reg.predict(rdm_ani_other))
        reg.fit(rdm_ani_other, np.expand_dims(rdm_ani_roi, -1))
        rdm_ani_roi_resid = rdm_ani_roi - np.squeeze(reg.predict(rdm_ani_other))
        # Compute the partial correlation results on the residuals
        part_corr = pearsonr(rdm_human_resid, rdm_ani_roi_resid)[0]

    if animal_time == 'resolved':
        # Loop across animal time points
        n_times = rdm_ani_roi.shape[1]
        part_corr = np.zeros(n_times)
        for t in range(n_times):
            # Regress out the variance of the other animal ROIs from the human
            # and animal RDMs
            reg = LinearRegression()
            reg.fit(rdm_ani_other[:,:,t], np.expand_dims(rdm_human, -1))
            rdm_human_resid = rdm_human - \
                np.squeeze(reg.predict(rdm_ani_other[:,:,t]))
            reg.fit(rdm_ani_other[:,:,t], np.expand_dims(rdm_ani_roi[:,t], -1))
            rdm_ani_roi_resid = rdm_ani_roi[:,t] - \
                np.squeeze(reg.predict(rdm_ani_other[:,:,t]))
            # Compute the partial correlation results on the residuals
            part_corr[t] = pearsonr(rdm_human_resid, rdm_ani_roi_resid)[0]

    return part_corr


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

    # Loop across human subjects
    for s_hum, rdms_hum in enumerate(tqdm(human_rdms)):

        # Loop across human ROIs
        for roi_hum, rdm_hum in rdms_hum.items():

            # Loop across animal subjects
            for s_ani, rdms_ani in enumerate(animal_rdms):

                # Loop across animal ROIs
                for roi_ani, rdm_ani in rdms_ani.items():

                    # Compute the RSA correlation score
                    rsa_corr[roi_hum][roi_ani][s_hum,s_ani] = correlation(
                        rdm_hum, rdm_ani, args.animal_time)

                    # Compute the RSA partial correlation score
                    rsa_part_corr[roi_hum][roi_ani][s_hum,s_ani] = \
                        partial_correlation(rdm_hum, rdms_ani, roi_ani,
                        args.animal_time)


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

    # Loop across human subjects
    for s_hum, rdms_hum in enumerate(tqdm(human_rdms)):

        # Loop across human time points
        for t_hum in range(n_human_times):

            # Loop across animal subjects
            for s_ani, rdms_ani in enumerate(animal_rdms):

                # Loop across animal ROIs
                for roi_ani, rdm_ani in rdms_ani.items():

                    # Compute the RSA correlation score
                    rsa_corr[roi_ani][s_hum,t_hum,s_ani] = correlation(
                        rdms_hum[:,t_hum], rdm_ani, args.animal_time)

                    # Compute the RSA partial correlation score
                    rsa_part_corr[roi_ani][s_hum,t_hum,s_ani] = \
                        partial_correlation(rdms_hum[:,t_hum], rdms_ani,
                        roi_ani, args.animal_time)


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