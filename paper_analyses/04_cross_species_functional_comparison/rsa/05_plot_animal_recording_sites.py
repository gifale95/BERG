"""Plot the recording sites of the in silico mouse and macaque responses on
template brains, colored based on their area.

For mouse 2-photon calcium imaging (2PC), the neurons are plotted on a top view
of the Allen Mouse Brain Common Coordinate Framework (CCFv3). The metadata has
the position of each neuron within the recording window, but not within the
brain. The recording window is therefore shifted and rotated on the template
brain, until as many neurons as possible are located in the template area with
the same name. One shift and one rotation are used for all scan sessions, since
these come from the same mouse, and share the same neuron coordinates.

For macaque utah array, the electrodes are plotted on a side view of the
Yerkes19 macaque template, separately for each macaque. The metadata does not
have the electrode positions. These come from "template_brains.json": the
position of each array was read from the surgical photos in Fig. S1 of Papale et
al., 2025, and transferred to the template brain by aligning the sulci (expected
error: 1-3 mm). The template areas come from an atlas, and not from the two
macaques. Some electrodes are therefore located outside the template area with
the same name. For more information, see the notes in "template_brains.json".

Parameters
----------
mouse_encoding_model : str
    The name of BERG's encoding model used for generating the in silico mouse
    neural responses.
mouse_scan_sessions : list
    List of session and scan recording. Available session and scan
    configurations are:
    'session-4_scan-7', 'session-5_scan-6', 'session-5_scan-7',
    'session-6_scan-2', 'session-6_scan-4', 'session-6_scan-6',
    'session-6_scan-7', 'session-7_scan-3', 'session-7_scan-5',
    'session-8_scan-5', 'session-9_scan-3', 'session-9_scan-4',
    'session-9_scan-6'.
macaque_encoding_model : str
    The name of BERG's encoding model used for generating the in silico macaque
    neural responses.
macaque_subjects : list
    List of subject identifiers for the macaque encoding models. Since the used
    encoding models are trained on TVSD data, valid subject identifiers are
    'N' and 'F'.
berg_dir : str
    Directory of the BERG.

"""

import argparse
import json
import os
from itertools import product
import numpy as np
from tqdm import tqdm
from berg import BERG
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.path import Path


# =============================================================================
# Input arguments
# =============================================================================
parser = argparse.ArgumentParser()
parser.add_argument('--mouse_encoding_model', type=str, default='calcium_2p-wang_2025-3DCNN')
parser.add_argument('--mouse_scan_sessions', type=list, default=['session-4_scan-7',
    'session-5_scan-6', 'session-5_scan-7', 'session-6_scan-2',
    'session-6_scan-4', 'session-6_scan-6', 'session-6_scan-7',
    'session-7_scan-3', 'session-7_scan-5', 'session-8_scan-5',
    'session-9_scan-3', 'session-9_scan-4', 'session-9_scan-6'])
parser.add_argument('--macaque_encoding_model', type=str, default='utah_array-tvsd-vit_b_32')
parser.add_argument('--macaque_subjects', type=list, default=['N', 'F'])
parser.add_argument('--berg_dir', type=str, default='/scratch/giffordale95/projects/brain-encoding-response-generator')
args, unknown = parser.parse_known_args()

print('>>> Plot the recording sites on template brains <<<')
print('\nInput arguments:')
for key, val in vars(args).items():
    print('{:16} {}'.format(key, val))


# =============================================================================
# Create the plots save directory
# =============================================================================
save_dir = os.path.join(args.berg_dir, 'cross_species_functional_comparison',
    'rsa', 'plots', 'recording_sites')
os.makedirs(save_dir, exist_ok=True)


# =============================================================================
# Load the template brains
# =============================================================================
# The template brains are in the same directory as this script. All coordinates
# are in mm (mouse: x increases to the right, y to the front; macaque: x
# increases to the back, y to the top).
script_dir = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(script_dir, 'template_brains.json')) as file:
    template = json.load(file)


# =============================================================================
# Load the mouse neuron positions
# =============================================================================
berg = BERG(berg_dir=args.berg_dir)

mouse_rois = ['V1', 'LM', 'AL', 'RL']
mouse_pos = []
mouse_roi_idx = []

for ses in tqdm(args.mouse_scan_sessions):
    metadata = berg.get_model_metadata(
        args.mouse_encoding_model,
        subject=ses
    )

    # Convert the neuron coordinates from µm to mm, and from the axes of the
    # recordings (x: posterior to anterior; y: lateral to medial) to the axes
    # of the template brain (x: left to right; y: posterior to anterior). The
    # recordings come from the right hemisphere, so lateral is on the right.
    coordinates = metadata['calcium_2p']['coordinates']
    mouse_pos.append(
        np.column_stack((-coordinates[:,1], coordinates[:,0])) / 1000)
    # Shape: (n_neurons, 2)

    # Get the index of each neuron's area
    roi_masks = metadata['calcium_2p']['roi']
    mouse_roi_idx.append(np.argmax([roi_masks[roi] for roi in mouse_rois], 0))
    # Shape: (n_neurons,)


# =============================================================================
# Place the recording window on the mouse template brain
# =============================================================================
def place_window(pos, shift_x, shift_y, angle):
    """Rotate the neuron positions around the center of the recording window,
    and shift this center to a given point of the template brain.

    Parameters
    ----------
    pos : array
        Neuron positions relative to the center of the recording window, of
        shape (n_neurons, 2).
    shift_x : float
        x-coordinate of the window center on the template brain (mm).
    shift_y : float
        y-coordinate of the window center on the template brain (mm).
    angle : float
        Counter-clockwise rotation (degrees).

    Returns
    -------
    pos_placed : array
        Neuron positions on the template brain, of shape (n_neurons, 2).
    """
    angle = np.deg2rad(angle)
    rotation = np.array([[np.cos(angle), -np.sin(angle)],
        [np.sin(angle), np.cos(angle)]])
    pos_placed = pos @ rotation.T + np.array([shift_x, shift_y])
    return pos_placed

# Create a map with the area index of each point of the right visual cortex (-1
# if the point is in none of the areas)
resolution = 0.01
map_x = np.arange(0, 6, resolution)
map_y = np.arange(-6, 0, resolution)
map_points = np.stack(np.meshgrid(map_x, map_y), -1).reshape(-1, 2)
roi_map = np.full(len(map_points), -1)
for r, roi in enumerate(mouse_rois):
    for outline in template['mouse']['areas'][roi]:
        roi_map[Path(outline).contains_points(map_points)] = r
roi_map = np.reshape(roi_map, (len(map_y), len(map_x)))

# Position of all neurons relative to the center of the recording window
all_pos = np.concatenate(mouse_pos)
all_roi_idx = np.concatenate(mouse_roi_idx)
window_center = (np.min(all_pos, 0) + np.max(all_pos, 0)) / 2
all_pos = all_pos - window_center

# Find the placement with the highest share of neurons in the area with the same
# name, using a grid search which is repeated with increasingly smaller steps
best_placement = np.array([3, -3, 0]) # x (mm), y (mm), angle (degrees)
steps = np.array([.4, .4, 15])
for i in tqdm(range(7)):
    placements = best_placement + steps * np.array(
        list(product(range(-3, 4), repeat=3)))
    overlap = np.zeros(len(placements), dtype=np.float32)
    for p, placement in enumerate(placements):
        pos = place_window(all_pos, *placement)
        idx_x = np.clip(np.round(pos[:,0] / resolution), 0, len(map_x)-1)
        idx_y = np.clip(np.round((pos[:,1] - map_y[0]) / resolution), 0,
            len(map_y)-1)
        overlap[p] = np.mean(
            roi_map[idx_y.astype(int),idx_x.astype(int)] == all_roi_idx)
    best_placement = placements[np.argmax(overlap)]
    steps = steps / 2
print('\nmouse neurons in the template area with the same name: {:.1f}%'.format(
    np.max(overlap) * 100))

# Place the neurons of each scan session on the template brain
for s in range(len(mouse_pos)):
    mouse_pos[s] = place_window(mouse_pos[s] - window_center, *best_placement)


# =============================================================================
# Get the macaque electrode positions
# =============================================================================
macaque_rois = {'V1': 0, 'V4': 1, 'IT': 2}
macaque_pos = {}
macaque_roi_idx = {}

for sub in args.macaque_subjects:
    metadata = berg.get_model_metadata(
        args.macaque_encoding_model,
        subject=sub
    )
    # The electrodes have the same order in the metadata and in the template
    macaque_roi_idx[sub] = metadata['roi']['roi_assignments']
    macaque_pos[sub] = np.array(template['macaque']['electrodes'][sub])
    # Shape: (n_electrodes, 2)

    # Get the percentage of electrodes in the template area with the same name
    print(f'\nMonkey {sub} electrodes in the template area with the same name:')
    for roi, r in macaque_rois.items():
        pos = macaque_pos[sub][macaque_roi_idx[sub] == r]
        inside = np.any([Path(outline).contains_points(pos)
            for outline in template['macaque']['areas'][roi]], 0)
        print('{}: {:.0f}%'.format(roi, np.mean(inside) * 100))


# =============================================================================
# Plot parameters
# =============================================================================
fontsize = 20
matplotlib.rcParams['font.sans-serif'] = 'DejaVu Sans'
matplotlib.rcParams['font.size'] = fontsize
matplotlib.rcParams['axes.linewidth'] = 1
matplotlib.rcParams['axes.grid'] = False
matplotlib.use("svg")
plt.rcParams["text.usetex"] = False
plt.rcParams['svg.fonttype'] = 'none'


# =============================================================================
# Plotting functions
# =============================================================================
def sample_cmap(N):
    cmap = plt.get_cmap('inferno')
    values = np.linspace(0, 1, N+2)
    colors = cmap(values)[1:-1]
    return colors


def plot_template_brain(ax, template, rois, colors):
    """Plot a template brain, and tint the areas that contain recording sites.

    Parameters
    ----------
    ax : Axes
        Matplotlib axes.
    template : dict
        Shapes and area outlines of the template brain.
    rois : list
        Names of the areas.
    colors : array
        Color of each area.
    """
    for shape in template['shapes']:
        x, y = np.array(shape['xy']).T
        if shape['facecolor'] is not None:
            ax.fill(x, y, color=shape['facecolor'], linewidth=0, zorder=1)
        if shape['edgecolor'] is not None:
            ax.plot(x, y, color=shape['edgecolor'], linewidth=1.5, zorder=1)
    for roi, color in zip(rois, colors):
        for outline in template['areas'][roi]:
            x, y = np.array(outline).T
            ax.fill(x, y, color=color, alpha=.25, linewidth=0, zorder=2)
            ax.plot(x, y, color=color, linewidth=1.5, zorder=2)
    ax.set_aspect('equal')
    ax.axis('off')


def plot_recording_sites(ax, pos, roi_idx, colors, s, rasterized):
    """Plot the recording sites, colored based on their area.

    Parameters
    ----------
    ax : Axes
        Matplotlib axes.
    pos : array
        Position of each recording site, of shape (n_sites, 2).
    roi_idx : array
        Area index of each recording site, of shape (n_sites,).
    colors : array
        Color of each area.
    s : float
        Marker size.
    rasterized : bool
        If True, save the recording sites as an image within the SVG file. This
        is necessary for the neurons, which are too many for a vector graphic.
    """
    ax.scatter(pos[:,0], pos[:,1], s=s, c=colors[roi_idx], edgecolors='none',
        rasterized=rasterized, zorder=3)


def plot_scale_bar(ax, x, y, length, label):
    """Plot a horizontal scale bar.

    Parameters
    ----------
    ax : Axes
        Matplotlib axes.
    x : float
        x-coordinate of the left end of the scale bar (mm).
    y : float
        y-coordinate of the scale bar (mm).
    length : float
        Length of the scale bar (mm).
    label : str
        Label of the scale bar.
    """
    ax.plot([x, x+length], [y, y], color='k', linewidth=3,
        solid_capstyle='butt', zorder=4)
    ax.annotate(label, (x+length/2, y), xytext=(0, 5),
        textcoords='offset points', ha='center', va='bottom', zorder=4)


def plot_directions(ax, x, y, length, labels):
    """Plot a cross indicating the anatomical directions.

    Parameters
    ----------
    ax : Axes
        Matplotlib axes.
    x : float
        x-coordinate of the center of the cross (mm).
    y : float
        y-coordinate of the center of the cross (mm).
    length : float
        Length of the arms of the cross (mm).
    labels : list
        Labels of the left, right, bottom and top arms.
    """
    ax.plot([x-length, x+length], [y, y], color='k', linewidth=1.5)
    ax.plot([x, x], [y-length, y+length], color='k', linewidth=1.5)
    d = length * 1.2
    ax.text(x-d, y, labels[0], ha='right', va='center')
    ax.text(x+d, y, labels[1], ha='left', va='center')
    ax.text(x, y-d, labels[2], ha='center', va='top')
    ax.text(x, y+d, labels[3], ha='center', va='bottom')


# =============================================================================
# Plot the mouse neurons (all scan sessions together)
# =============================================================================
colors = sample_cmap(len(mouse_rois))
all_pos = np.concatenate(mouse_pos)

# Part of the template brain shown when zooming in on the recording window
zoom_center = best_placement[:2]
zoom_size = 0.9
zoom_x = (zoom_center[0] - zoom_size, zoom_center[0] + zoom_size)
zoom_y = (zoom_center[1] - zoom_size, zoom_center[1] + zoom_size)

# Create the figure
fig, axs = plt.subplots(nrows=1, ncols=2, figsize=(17, 9),
    gridspec_kw={'width_ratios': [1, 1.05], 'wspace': .12})
axs = np.reshape(axs, (-1))

# Plot the neurons on the whole brain
plot_template_brain(axs[0], template['mouse'], mouse_rois, colors)
plot_recording_sites(axs[0], all_pos, all_roi_idx, colors, s=.2,
    rasterized=True)
plot_directions(axs[0], -4.1, 4.2, .5, ['L', 'R', 'P', 'A'])
plot_scale_bar(axs[0], 4.3, -7.9, 1, '1 mm')

# Plot the neurons within the recording window
plot_template_brain(axs[1], template['mouse'], mouse_rois, colors)
plot_recording_sites(axs[1], all_pos, all_roi_idx, colors, s=1,
    rasterized=True)
axs[1].set_xlim(zoom_x)
axs[1].set_ylim(zoom_y)
for r, roi in enumerate(mouse_rois):
    x, y = np.median(all_pos[all_roi_idx == r], 0)
    axs[1].text(x, y, roi, ha='center', va='center', zorder=4,
        bbox=dict(facecolor='w', edgecolor='none', alpha=.8, pad=3))
plot_scale_bar(axs[1], zoom_x[1]-.36, zoom_y[0]+.06, .2, '200 µm')

# Outline the zoomed part of the brain
for ax in axs:
    ax.plot(np.array(zoom_x)[[0,1,1,0,0]], np.array(zoom_y)[[0,0,1,1,0]],
        color='k', linewidth=1.5, clip_on=False, zorder=4)
for y in zoom_y:
    axs[1].annotate('', xy=(zoom_x[0], y), xycoords=axs[1].transData,
        xytext=(zoom_x[1], y), textcoords=axs[0].transData, zorder=4,
        arrowprops=dict(arrowstyle='-', color='k', linewidth=1, shrinkA=0,
        shrinkB=0))

# Save the figure
fig.savefig(os.path.join(save_dir, 'mouse_2pc_neurons_all_sessions.svg'),
    dpi=300, bbox_inches='tight', transparent=True, format='svg')
plt.close()


# =============================================================================
# Plot the mouse neurons (separately for each scan session)
# =============================================================================
# Create the figure
fig, axs = plt.subplots(nrows=3, ncols=5, figsize=(25, 17),
    gridspec_kw={'wspace': .06, 'hspace': .22})
axs = np.reshape(axs, (-1))

# Plot the neurons of each scan session within the recording window
for s, ses in enumerate(tqdm(args.mouse_scan_sessions)):
    plot_template_brain(axs[s], template['mouse'], mouse_rois, colors)
    plot_recording_sites(axs[s], mouse_pos[s], mouse_roi_idx[s], colors, s=5,
        rasterized=True)
    axs[s].set_xlim(zoom_x)
    axs[s].set_ylim(zoom_y)
    session, scan = ses.replace('session-', '').split('_scan-')
    axs[s].set_title(
        f'Session {session}, scan {scan}\n{len(mouse_pos[s]):,} neurons',
        fontsize=fontsize)
plot_scale_bar(axs[0], zoom_x[1]-.36, zoom_y[0]+.06, .2, '200 µm')

# Use the first empty axes as legend, and remove the other ones
for ax in axs[len(args.mouse_scan_sessions):]:
    ax.axis('off')
for r, roi in enumerate(mouse_rois):
    axs[len(args.mouse_scan_sessions)].text(.1, .8-r*.15, roi, color=colors[r],
        fontsize=fontsize*1.5, fontweight='bold')

# Save the figure
fig.savefig(os.path.join(save_dir, 'mouse_2pc_neurons_single_sessions.svg'),
    dpi=200, bbox_inches='tight', transparent=True, format='svg')
plt.close()


# =============================================================================
# Plot the macaque electrodes
# =============================================================================
colors = sample_cmap(len(macaque_rois))

# Create the figure
fig, axs = plt.subplots(nrows=1, ncols=len(args.macaque_subjects),
    figsize=(12*len(args.macaque_subjects), 8), gridspec_kw={'wspace': .05})
axs = np.reshape(axs, (-1))

# Plot the electrodes of each macaque
label_pos = {'V1': (39, -1), 'V4': (28.6, 14.8), 'IT': (10.5, -13)}
for ax, sub in zip(axs, args.macaque_subjects):
    plot_template_brain(ax, template['macaque'], macaque_rois.keys(), colors)
    plot_recording_sites(ax, macaque_pos[sub], macaque_roi_idx[sub], colors,
        s=5, rasterized=False)
    for roi, (x, y) in label_pos.items():
        ax.text(x, y, roi, ha='center', va='center', zorder=4)
    ax.set_title(f'Monkey {sub}', fontsize=fontsize)
plot_directions(axs[0], -24, 22.5, 2.5, ['A', 'P', 'V', 'D'])
plot_scale_bar(axs[0], 37, -25, 10, '1 cm')

# Save the figure
fig.savefig(os.path.join(save_dir, 'macaque_utah_array_electrodes.svg'),
    dpi=300, bbox_inches='tight', transparent=True, format='svg')
plt.close()
