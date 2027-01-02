"""Plot the results of the RSA between human (fMRI or EEG) and animal (macaque
and mouse) in silico responses to images.

For human fMRI, the RSA correlation and partial correlation scores are plotted
on flat cortical surfaces, separately for each animal ROI (and for each animal
time point, if using time-resolved animal data). Each of the 180 HCP ROIs is
outlined and labeled, and colored based on its score. The ROIs with NaN scores
are left transparent. If using time-averaged animal data, the searchlight RSA
correlation scores are also plotted, with the vertices below the NCSNR
threshold left transparent.

For human EEG, the RSA correlation and partial correlation scores are plotted
as time courses if using time-averaged animal data (one plot for each animal
species, with one curve for each animal ROI, and with bootstrapped 95%
confidence intervals across EEG subjects), or as heatmaps if using
time-resolved animal data (one plot for each animal ROI).

All scores are averaged across human subjects, and across macaques or mouse
scan sessions, ignoring the NaN scores.

The colorbar and y-axis limits are the same across all animal ROIs and time
points, and optionally also across the two animal species. The correlation and
partial correlation scores have different limits.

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
fmri_ncsnr_threshold : float
    The threshold on the noise ceiling signal-to-noise ratio (NCSNR) for fMRI
    vertex selection.
macaque_encoding_model : str
    The name of BERG's encoding model used for generating the in silico macaque
    neural responses.
mouse_encoding_model : str
    The name of BERG's encoding model used for generating the in silico mouse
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
    If 'resolved', plot the results of the resolved macaque and mouse neural
    response time courses. If 'averaged', plot the results of the time-averaged
    responses.
shared_limits : int
    Whether to share [1] or not [0] the colorbar and y-axis limits across the
    two animal species.
macaque_time_step : int
    Plot one flat cortical surface every N macaque time points. The macaque
    responses consist of 300 time points (one per ms), resulting in 1,800 plots
    if all of them are plotted. Only used for human fMRI and time-resolved
    animal data.
images : str
    If 'tvsd', use the 100 testing images from TVSD.
    If 'things_eeg_2', use the 200 testing images from THINGS EEG2.
    If 'nsd', use the 515 testing images from NSD.
    If 'object_decoding', use the 400 images from the in silico capture of EEG
    object decoding analysis.
    If 'kriegeskorte_2008', use the 92 images from Kriegeskorte et al. (2008).
    If 'bao_2020', use 500 images from Bao et al. (2020).
eeg_n_iter : int
    Amount of iterations for creating the EEG confidence intervals bootstrapped
    distribution. Only used for human EEG and time-averaged animal data.
berg_dir : str
    Directory of the BERG.
nsd_dir : str
    Directory of the Natural Scenes Dataset.
    https://naturalscenesdataset.org/

"""

import argparse
import gc
import os
import numpy as np
import pandas as pd
import nibabel as nib
from scipy import ndimage
from sklearn.utils import resample
from tqdm import tqdm
import cortex
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection


# =============================================================================
# Input arguments
# =============================================================================
parser = argparse.ArgumentParser()
parser.add_argument('--human_neural_data_type', type=str, default='human_fmri')
parser.add_argument('--human_encoding_model', type=str, default='fmri-nsd_fsaverage-huze')
parser.add_argument('--human_fmri_subjects', default=[1, 2, 3, 4, 5, 6, 7, 8], type=list)
parser.add_argument('--fmri_ncsnr_threshold', default=0.2, type=float)
parser.add_argument('--macaque_encoding_model', type=str, default='utah_array-tvsd-vit_b_32')
parser.add_argument('--mouse_encoding_model', type=str, default='calcium_2p-wang_2025-3DCNN')
parser.add_argument('--macaque_subjects', default=['N', 'F'], type=list)
parser.add_argument('--mouse_scan_sessions', type=list, default=['session-4_scan-7',
    'session-5_scan-6', 'session-5_scan-7', 'session-6_scan-2',
    'session-6_scan-4', 'session-6_scan-6', 'session-6_scan-7',
    'session-7_scan-3', 'session-7_scan-5', 'session-8_scan-5',
    'session-9_scan-3', 'session-9_scan-4', 'session-9_scan-6'])
parser.add_argument('--animal_time', type=str, default='averaged')
parser.add_argument('--shared_limits', type=int, default=0)
parser.add_argument('--macaque_time_step', type=int, default=10)
parser.add_argument('--images', type=str, default='tvsd')
parser.add_argument('--eeg_n_iter', type=int, default=100000)
parser.add_argument('--berg_dir', type=str, default='/scratch/giffordale95/projects/brain-encoding-response-generator')
parser.add_argument('--nsd_dir', type=str, default='/scratch/ccn_datasets/natural-scenes-dataset')
args, unknown = parser.parse_known_args()

print('>>> Plot the RSA results <<<')
print('\nInput arguments:')
for key, val in vars(args).items():
    print('{:16} {}'.format(key, val))

# Set random seed for reproducible results
seed = 20200220
np.random.seed(seed)


# =============================================================================
# Create the plots save directory
# =============================================================================
save_dir = os.path.join(args.berg_dir, 'cross_species_functional_comparison',
    'rsa', 'plots', f'images-{args.images}',
    f'{args.human_neural_data_type}_{args.human_encoding_model}',
    f'shared_limits-{args.shared_limits}')
os.makedirs(save_dir, exist_ok=True)


# =============================================================================
# Load the RSA results, and average them across subjects
# =============================================================================
score_types = {
    'rsa_corr': "RSA score (Pearson's $r$)",
    'rsa_part_corr': "Partial RSA score\n(Pearson's $r$)"
}
animals = {
    'macaque_utah_array': args.macaque_encoding_model,
    'mouse_2pc': args.mouse_encoding_model
}

rsa = {}
rsa_eeg_subjects = {}
animal_rois = {
    'macaque_utah_array': ['V1', 'V4', 'IT'],
    'mouse_2pc': ['V1', 'LM', 'AL', 'RL']
}
animal_times = {}
for animal, animal_model in animals.items():

    # Load the RSA results
    results_dir = os.path.join(args.berg_dir,
        'cross_species_functional_comparison', 'rsa', 'rsa_results',
        f'images-{args.images}',
        f'{args.human_neural_data_type}_{args.human_encoding_model}',
        f'{animal}_{animal_model}', f'rsa_time-{args.animal_time}.npy')
    results = np.load(results_dir, allow_pickle=True).item()

    # Average the scores across human subjects, and across macaques or mouse
    # scan sessions
    for score_type in score_types.keys():
        scores = results[score_type]
        if args.human_neural_data_type == 'human_fmri':
            human_rois = list(scores.keys())
            for roi in animal_rois[animal]:
                rsa[score_type,animal,roi] = np.array(
                    [np.nanmean(scores[roi_human][roi], (0, 1))
                    for roi_human in human_rois])
                # Shape: (n_human_rois,) or (n_human_rois, n_animal_times)
        elif args.human_neural_data_type == 'human_eeg':
            for roi in animal_rois[animal]:
                rsa[score_type,animal,roi] = np.nanmean(scores[roi], (0, 2))
                # Shape: (n_human_times,) or (n_human_times, n_animal_times)
                # Keep the scores of the single EEG subjects for the CIs
                if args.animal_time == 'averaged':
                    rsa_eeg_subjects[score_type,animal,roi] = \
                        np.nanmean(scores[roi], 2)
                    # Shape: (n_human_subjects, n_human_times)

    # Get the animal time points (in milliseconds)
    if args.animal_time == 'resolved':
        if animal == 'macaque_utah_array':
            animal_times[animal] = \
                results['animal_metadata'][0]['utah_array']['times']
        elif animal == 'mouse_2pc':
            # The mouse RDMs start from image onset, with one time point for
            # each video frame (30 Hz)
            n_times = rsa[score_type,animal,roi].shape[1]
            animal_times[animal] = np.arange(n_times) * 1000 / 30

# Get the human EEG time points (in seconds)
if args.human_neural_data_type == 'human_eeg':
    human_times = results['human_metadata'][0]['eeg']['times']


# =============================================================================
# Bootstrap the EEG confidence intervals (CIs)
# =============================================================================
# The CIs are only computed for the time-averaged animal data, across EEG
# subjects
ci_rsa = {}
if args.human_neural_data_type == 'human_eeg' and \
    args.animal_time == 'averaged':

    # Resample the EEG subjects with replacement. The same resampled subjects
    # are used for all score types, animals and animal ROIs
    n_sub = len(results['human_metadata'])
    idx_all = [resample(np.arange(n_sub)) for i in range(args.eeg_n_iter)]

    for key, scores in tqdm(rsa_eeg_subjects.items()):
        rsa_dist = np.zeros((args.eeg_n_iter, len(human_times)))
        for i, idx in enumerate(idx_all):
            rsa_dist[i] = np.mean(scores[idx], 0)
        ci_rsa[key] = np.zeros((2, len(human_times)))
        ci_rsa[key][0] = np.percentile(rsa_dist, 2.5, axis=0)
        ci_rsa[key][1] = np.percentile(rsa_dist, 97.5, axis=0)
        del rsa_dist


# =============================================================================
# Load the searchlight RSA results, and average them across subjects
# =============================================================================
if args.human_neural_data_type == 'human_fmri' and args.animal_time == 'averaged':

    # Empty searchlight RSA results dictionaries
    macaque_rois = ['V1', 'V4', 'IT']
    mouse_rois = ['V1', 'LM', 'AL', 'RL']
    lh_rsa_searchlight = {}
    rh_rsa_searchlight = {}
    for mac_roi in macaque_rois:
        lh_rsa_searchlight[('macaque', mac_roi)] = []
        rh_rsa_searchlight[('macaque', mac_roi)] = []
    for mou_roi in mouse_rois:
        lh_rsa_searchlight[('mouse', mou_roi)] = []
        rh_rsa_searchlight[('mouse', mou_roi)] = []

    # Load the searchlight RSA results
    fmri_metadata = []
    for s, sub in enumerate(tqdm(args.human_fmri_subjects)):
        data_dir = os.path.join(args.berg_dir,
            'cross_species_functional_comparison', 'rsa',
            'searchlight_rsa_results', f'images-{args.images}',
            f'macaque-{args.macaque_encoding_model}_mouse-{args.mouse_encoding_model}')
        lh_data = np.load(os.path.join(data_dir,
            f'searchlight_rsa_fmri_sub-{sub:02d}_lh.npy'), allow_pickle=True).item()
        rh_data = np.load(os.path.join(data_dir,
            f'searchlight_rsa_fmri_sub-{sub:02d}_rh.npy'), allow_pickle=True).item()
        fmri_metadata.append(lh_data['metadata_fmri'])

        # Average the results across macaque subjects
        for mac_roi in macaque_rois:
            lh_res = []
            rh_res = []
            for mac_sub in args.macaque_subjects:
                if ('macaque', mac_sub, mac_roi) in lh_data['rsa'].keys():
                    lh_res.append(lh_data['rsa'][('macaque',mac_sub,mac_roi)])
                    rh_res.append(rh_data['rsa'][('macaque',mac_sub,mac_roi)])
            lh_rsa_searchlight[('macaque', mac_roi)].append(
                np.nanmean(lh_res, axis=0))
            rh_rsa_searchlight[('macaque', mac_roi)].append(
                np.nanmean(rh_res, axis=0))
            del lh_res, rh_res

        # Average the results across mouse scan sessions
        for mou_roi in mouse_rois:
            lh_res = []
            rh_res = []
            for mou_scan in args.mouse_scan_sessions:
                if ('mouse', mou_scan, mou_roi) in lh_data['rsa'].keys():
                    lh_res.append(lh_data['rsa'][('mouse', mou_scan, mou_roi)])
                    rh_res.append(rh_data['rsa'][('mouse', mou_scan, mou_roi)])
            lh_rsa_searchlight[('mouse', mou_roi)].append(
                np.nanmean(lh_res, axis=0))
            rh_rsa_searchlight[('mouse', mou_roi)].append(
                np.nanmean(rh_res, axis=0))
            del lh_res, rh_res

    # NCSNR vertex thresholding
    for s, sub in enumerate(tqdm(args.human_fmri_subjects)):
        lh_idx = fmri_metadata[s]['fmri']['lh_ncsnr'] >= args.fmri_ncsnr_threshold
        rh_idx = fmri_metadata[s]['fmri']['rh_ncsnr'] >= args.fmri_ncsnr_threshold
        for key in lh_rsa_searchlight.keys():
            lh_rsa_searchlight[key][s][~lh_idx] = np.nan
            rh_rsa_searchlight[key][s][~rh_idx] = np.nan

    # Average the RSA scores across human fMRI subjects
    for key in lh_rsa_searchlight.keys():
        lh_rsa_searchlight[key] = np.nanmean(lh_rsa_searchlight[key], 0)
        rh_rsa_searchlight[key] = np.nanmean(rh_rsa_searchlight[key], 0)


# =============================================================================
# Get the plot limits
# =============================================================================
# The limits are the same for all ROIs and time points of an animal species and,
# if requested, for both animal species
vmin = {}
vmax = {}
for score_type in score_types.keys():
    for animal in animals.keys():
        if args.shared_limits == 1:
            limit_animals = list(animals.keys())
        elif args.shared_limits == 0:
            limit_animals = [animal]
        all_scores = [rsa[score_type,a,roi].flatten()
            for a in limit_animals for roi in animal_rois[a]]
        # Include the CIs, so that they are not cut off
        all_scores += [ci_rsa[score_type,a,roi].flatten()
            for a in limit_animals for roi in animal_rois[a]
            if (score_type, a, roi) in ci_rsa]
        all_scores = np.concatenate(all_scores)
        # If all scores are NaN, plot empty surfaces, curves and heatmaps
        if np.all(np.isnan(all_scores)):
            all_scores = np.array([0, 1])
        vmin[score_type,animal] = np.nanmin(all_scores)
        vmax[score_type,animal] = np.nanmax(all_scores)


# =============================================================================
# Plot the human fMRI results
# =============================================================================
if args.human_neural_data_type == 'human_fmri':

    # Plot parameters
    fontsize = 60
    matplotlib.rcParams['font.sans-serif'] = 'DejaVu Sans'
    plt.rc('xtick', labelsize=fontsize)
    plt.rc('ytick', labelsize=fontsize)
    matplotlib.use("svg")
    plt.rcParams["text.usetex"] = False
    plt.rcParams['svg.fonttype'] = 'none'
    subject = 'fsaverage_nsd_sub-01'
    height = 2000 # Increase resolution of map and ROI contours
    cmap = 'magma_r'

    # Load the HCP ROI labels
    label_dir = os.path.join(args.nsd_dir, 'nsddata', 'freesurfer',
        'fsaverage', 'label')
    roi_label = pd.read_csv(os.path.join(label_dir, 'HCP_MMP1.mgz.ctab'),
        sep=r"\s+", header=None, names=["id", "label"])
    roi_ids = dict(zip(roi_label['label'], roi_label['id']))

    # Load the HCP ROI maps, and append them across left and right hemispheres
    roi_map = []
    for hemi in ['lh', 'rh']:
        roi_file = os.path.join(label_dir, f'{hemi}.HCP_MMP1.mgz')
        roi_map.append(np.squeeze(nib.load(roi_file).get_fdata()))
    roi_map = np.concatenate(roi_map)

    # Get the HCP ROI of each pixel of the flat cortical surface
    roi_img, extents = cortex.quickflat.make_flatmap_image(
        cortex.Vertex(roi_map, subject=subject), height=height)
    pixel_size = (extents[1] - extents[0]) / roi_img.shape[1]

    # Get the outlines of the ROIs, and the positions and sizes of their labels
    outlines = []
    roi_names = []
    fig = plt.figure()
    for roi in tqdm(human_rois):
        roi_pixels = roi_img == roi_ids[roi]
        # ROIs consist of multiple pieces, due to the two hemispheres and the
        # cuts of the flat surface
        pieces, _ = ndimage.label(roi_pixels)
        for p, window in enumerate(ndimage.find_objects(pieces)):
            # Pad with zeros, so that the outline of the piece is closed
            piece = np.pad(pieces[window] == p + 1, 1).astype(np.float32)
            x = extents[0] + pixel_size * (.5 +
                np.arange(window[1].start-1, window[1].stop+1))
            y = extents[3] - pixel_size * (.5 +
                np.arange(window[0].start-1, window[0].stop+1))
            for outline in plt.contour(x, y, piece, levels=[.5]).allsegs[0]:
                outlines.append((roi, outline))
            # Label all large pieces, at the pixel furthest from the outline
            if np.sum(piece) > .05 * np.sum(roi_pixels):
                dist = ndimage.distance_transform_edt(piece)
                row, col = np.unravel_index(np.argmax(dist), dist.shape)
                # Font size at which the name fits into the piece
                size = 2 * np.max(dist) * .72 / np.hypot(.6 * len(roi), 1)
                roi_names.append((roi, x[col], y[row], np.clip(size, 7, 40)))
    plt.close(fig)
    # Free the memory of the figure, which otherwise adds up
    gc.collect()

    # Loop across score types, animals and animal ROIs
    for score_type, score_label in score_types.items():
        for animal in animals.keys():
            for roi_animal in animal_rois[animal]:

                # Select the scores, and the animal time points to plot
                scores = rsa[score_type,animal,roi_animal]
                scores = np.reshape(scores, (len(human_rois), -1))
                times = np.arange(scores.shape[1])
                if animal == 'macaque_utah_array':
                    times = times[::args.macaque_time_step]

                for t in tqdm(times):

                    # Assign the scores to the vertices of the HCP ROIs.
                    # Vertices with NaN values are plotted as transparent
                    data = np.full(len(roi_map), np.nan)
                    for r, roi in enumerate(human_rois):
                        data[roi_map == roi_ids[roi]] = scores[r,t]

                    # Create the flat brain surface
                    vertex_data = cortex.Vertex(
                        data,
                        subject=subject,
                        cmap=cmap,
                        vmin=0,
                        vmax=vmax[score_type,animal]
                        )

                    # Plot the flat brain surface
                    fig = cortex.quickshow(
                        vertex_data,
                        height=height,
                        with_curvature=True,
                        with_rois=False,
                        curvature_brightness=0.4,
                        with_colorbar=False
                        )
                    ax = fig.axes[0]

                    # Plot the ROI outlines and names, in white for dark ROIs
                    # and in black for bright ROIs
                    is_bright = scores[:,t] < .45 * vmax[score_type,animal]
                    colors = dict(zip(human_rois,
                        np.where(is_bright, 'k', 'w')))
                    ax.add_collection(LineCollection(
                        [outline for _, outline in outlines],
                        colors=[colors[roi] for roi, _ in outlines],
                        linewidths=2))
                    for roi, x, y, size in roi_names:
                        ax.text(x, y, roi, fontsize=size, color=colors[roi],
                            ha='center', va='center')

                    # Plot the colorbar
                    cax = fig.add_axes([.4, -.05, .2, .03])
                    cbar = fig.colorbar(ax.images[0], cax=cax,
                        orientation='horizontal')
                    cbar.set_label(score_label, fontsize=fontsize)

                    # Save the figure
                    file_name = f'{score_type}_{animal}_roi-{roi_animal}'
                    if args.animal_time == 'averaged':
                        file_dir = save_dir
                        file_name += '_time-averaged.png'
                    elif args.animal_time == 'resolved':
                        time = int(np.round(animal_times[animal][t]))
                        ax.set_title(f'{time} ms', fontsize=80)
                        file_dir = os.path.join(save_dir, file_name)
                        file_name += f'_time-{t:03d}_{time}ms.png'
                    os.makedirs(file_dir, exist_ok=True)
                    fig.savefig(os.path.join(file_dir, file_name),
                        bbox_inches='tight', transparent=True, format='png')
                    plt.close(fig)
                    # Free the memory of the figure, which otherwise adds up
                    gc.collect()


# =============================================================================
# Plot the human fMRI results (RSA searchlight)
# =============================================================================
if args.human_neural_data_type == 'human_fmri' and args.animal_time == 'averaged':

    # Get the colorbar limits, which are the same for all ROIs of an animal
    # species and, if requested, for both animal species
    species_rois = [('macaque', macaque_rois), ('mouse', mouse_rois)]
    vmax_searchlight = {}
    for animal, _ in species_rois:
        scores = [np.append(lh_rsa_searchlight[key], rh_rsa_searchlight[key])
            for key in lh_rsa_searchlight.keys()
            if key[0] == animal or args.shared_limits == 1]
        vmax_searchlight[animal] = np.nanmax(scores)

    # Loop across animal species and ROIs
    for animal, rois in species_rois:
        for roi in rois:

            # Append the searchlight RSA scores across left and right
            # hemishperes
            data = np.append(lh_rsa_searchlight[(animal, roi)],
                rh_rsa_searchlight[(animal, roi)])

            # Create the flat brain surface
            vertex_data = cortex.Vertex(
                data,
                subject=subject,
                cmap=cmap,
                vmin=0,
                vmax=vmax_searchlight[animal]
                )

            # Plot the flat brain surface
            fig = cortex.quickshow(
                vertex_data,
                height=height,
                with_curvature=True,
                with_rois=True,
                roi_list=['E', 'I', 'V', 'L', 'D'], # 'Early', 'Intermediate', 'Ventral', 'Lateral', 'Dorsal'
                linewidth=5,
                linecolor=(1, 1, 1),
                with_labels=True,
                labelsize=60,
                curvature_brightness=0.4,
                with_colorbar=True
                )

            # Save the figure
            file_name = f'fmri_searchlight_rsa_{animal}_roi-{roi}.png'
            fig.savefig(os.path.join(save_dir, file_name),
                bbox_inches='tight', transparent=True, format='png')
            plt.close(fig)
            # Free the memory of the figure, which otherwise adds up
            gc.collect()


# =============================================================================
# Plot the human EEG results
# =============================================================================
if args.human_neural_data_type == 'human_eeg':

    # Plot parameters
    fontsize = 25
    matplotlib.rcParams['font.sans-serif'] = 'DejaVu Sans'
    matplotlib.rcParams["font.weight"] = "normal"
    matplotlib.rcParams["axes.labelweight"] = "normal"
    matplotlib.rcParams['font.size'] = fontsize
    plt.rc('xtick', labelsize=fontsize)
    plt.rc('ytick', labelsize=fontsize)
    matplotlib.rcParams['axes.linewidth'] = 1
    matplotlib.rcParams['xtick.major.width'] = 0
    matplotlib.rcParams['xtick.major.size'] = 5
    matplotlib.rcParams['ytick.major.width'] = 0
    matplotlib.rcParams['ytick.major.size'] = 5
    matplotlib.rcParams['axes.spines.right'] = False
    matplotlib.rcParams['axes.spines.top'] = False
    matplotlib.rcParams['lines.markersize'] = 3
    matplotlib.rcParams['axes.grid'] = False
    matplotlib.rcParams['grid.linewidth'] = 2
    matplotlib.rcParams['grid.alpha'] = .3
    matplotlib.use("svg")
    plt.rcParams["text.usetex"] = False
    plt.rcParams['svg.fonttype'] = 'none'
    xticks = [0, .2, .4, .595]
    xlabels = [0, 200, 400, 600]

    # Get the plot colors
    def sample_cmap(N):
        cmap = plt.get_cmap('inferno')
        values = np.linspace(0, 1, N+2)
        colors = cmap(values)[1:-1]
        return colors


# =============================================================================
# Plot the human EEG results (time-averaged animal data)
# =============================================================================
if args.human_neural_data_type == 'human_eeg' and \
    args.animal_time == 'averaged':

    # Loop across score types and animals
    for score_type, score_label in score_types.items():
        for animal in animals.keys():

            # Create the figure
            fig, axs = plt.subplots(nrows=1, ncols=1, sharex=True, sharey=True,
                figsize=(7, 5))
            axs = np.reshape(axs, (-1))

            # Plot the chance and stimulus onset dashed lines
            axs[0].plot([-10, 10], [0, 0], 'k--', [0, 0], [100, -100], 'k--',
                linewidth=2, alpha=.25, label='_nolegend_')

            # Plot the subject-average RSA scores of each animal ROI
            colors = sample_cmap(len(animal_rois[animal]))
            for r, roi in enumerate(animal_rois[animal]):
                axs[0].plot(human_times, rsa[score_type,animal,roi],
                    color=colors[r], linewidth=2, label=roi)

                # Plot the confidence intervals
                ci = ci_rsa[score_type,animal,roi]
                axs[0].fill_between(human_times, ci[1], ci[0], color=colors[r],
                    alpha=.2)

            # x-axis parameters
            axs[0].set_xlabel('Time (ms)', fontsize=fontsize)
            plt.xticks(ticks=xticks, labels=xlabels)
            axs[0].set_xlim(left=min(human_times), right=max(human_times))

            # y-axis parameters
            axs[0].set_ylabel(score_label, fontsize=fontsize)
            bottom = vmin[score_type,animal]
            top = vmax[score_type,animal]
            margin = .05 * (top - bottom)
            axs[0].set_ylim(bottom=bottom-margin, top=top+margin)

            # Legend
            axs[0].legend(fontsize=15, ncol=1, loc=0, frameon=False)

            # Save the figure
            file_name = os.path.join(save_dir,
                f'{score_type}_{animal}_time-averaged.svg')
            fig.savefig(file_name, bbox_inches='tight', transparent=True,
                format='svg')
            plt.close(fig)
            # Free the memory of the figure, which otherwise adds up
            gc.collect()


# =============================================================================
# Plot the human EEG results (time-resolved animal data)
# =============================================================================
if args.human_neural_data_type == 'human_eeg' and \
    args.animal_time == 'resolved':

    # Loop across score types, animals and animal ROIs
    for score_type, score_label in score_types.items():
        for animal in animals.keys():
            for roi in animal_rois[animal]:

                # Create the figure
                fig, axs = plt.subplots(nrows=1, ncols=1, sharex=True,
                    sharey=True, figsize=(7, 5))
                axs = np.reshape(axs, (-1))

                # Get the heatmap edges, so that each cell is centered on its
                # human and animal time points
                times = animal_times[animal]
                half_x = (human_times[1] - human_times[0]) / 2
                half_y = (times[1] - times[0]) / 2
                extent = [human_times[0] - half_x, human_times[-1] + half_x,
                    times[0] - half_y, times[-1] + half_y]

                # Plot the subject-average RSA scores
                im = axs[0].imshow(
                    rsa[score_type,animal,roi].T,
                    cmap='magma_r',
                    vmin=0,
                    vmax=vmax[score_type,animal],
                    origin='lower',
                    aspect='auto',
                    interpolation='nearest',
                    extent=extent
                    )

                # Plot the stimulus onset dashed lines
                axs[0].plot([-10, 10], [0, 0], 'k--', [0, 0], [-1000, 1000],
                    'k--', linewidth=2, alpha=.25)

                # x-axis parameters
                axs[0].set_xlabel('Human EEG time (ms)', fontsize=fontsize)
                plt.xticks(ticks=xticks, labels=xlabels)
                axs[0].set_xlim(left=extent[0], right=extent[1])

                # y-axis parameters
                if animal == 'macaque_utah_array':
                    axs[0].set_ylabel('Macaque time (ms)', fontsize=fontsize)
                elif animal == 'mouse_2pc':
                    axs[0].set_ylabel('Mouse time (ms)', fontsize=fontsize)
                axs[0].set_ylim(bottom=extent[2], top=extent[3])

                # Colorbar
                cbar = fig.colorbar(im, ax=axs[0])
                cbar.set_label(score_label, fontsize=fontsize)

                # Save the figure
                file_name = os.path.join(save_dir,
                    f'{score_type}_{animal}_roi-{roi}_time-resolved.svg')
                fig.savefig(file_name, bbox_inches='tight', transparent=True,
                    format='svg')
                plt.close(fig)
                # Free the memory of the figure, which otherwise adds up
                gc.collect()