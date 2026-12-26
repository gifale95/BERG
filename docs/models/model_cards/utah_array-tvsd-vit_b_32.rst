========================
utah_array-tvsd-vit_b_32
========================

Model Summary
------------

.. list-table::
   :widths: 30 70
   :stub-columns: 1

   * - Modality
     - Utah arrays
   * - Training Dataset
     - THINGS Ventral Stream Spiking Dataset (TVSD)
   * - Species
     - Macaque
   * - Stimuli
     - Images
   * - Model Type
     - Vision transformer (ViT-B/32)
   * - Creator
     - Domenic Bersch

Description
----------

This encoding model consists of a linear mapping through linear regression of a vision transformer
(Dosovitskiy et al., 2020) image features onto intracortical spiking activity. The ViT-B/32 model extracts
features from all 12 transformer layers, using all 50 tokens per layer (49 patch tokens and the class token). Prior to
mapping onto neural responses, the image features have been downsampled to 250 principal components using
principal component analysis. The encoding models were trained on the THINGS Ventral Stream Spiking Dataset
(TVSD) (Papale et al., Neuron 2025), simultaneous intracortical recordings from 960 (monkey N) and 1,024 (monkey F)
electrodes across macaque ventral stream areas (V1, V4, IT) in response to natural images from the THINGS database
(Hebart et al., 2019).
The encoding models are trained on either the full training data, or on four independent training data random splits.

**Neural data.** Encoding models were trained on the trial-wise multi-unit activity (MUA) provided in the TVSD
(``THINGS_MUA_trials.mat``), preprocessed identically to the normalized MUA provided in the TVSD (``THINGS_normMUA.mat``).
The only difference is that the responses were not averaged across time, and are therefore time-resolved.

The data in ``THINGS_MUA_trials.mat`` had already undergone the following steps, applied by the TVSD authors:

- **MUA extraction.** The raw broadband signals (30 kHz) were band-pass filtered (500–5,000 Hz), full-wave rectified, low-pass filtered (200 Hz), band-stop filtered to remove 50 Hz and 60 Hz noise (and their harmonics), and downsampled to 1 kHz. The resulting MUA reflects the summed spiking activity of the neurons around each electrode, without spike detection or sorting.
- **Epoching.** The data were epoched from -100 ms to +199 ms relative to stimulus onset, resulting in 300 time points.

The following steps were then applied, to reproduce the preprocessing of ``THINGS_normMUA.mat``:

- **Electrode sorting.** The channels in ``THINGS_MUA_trials.mat`` are in the order of the recording system, which does not follow the arrays and areas. They were sorted by array and area using the channel mapping provided in the TVSD (``1024chns_mapping_20220105.mat``), which is the same for both monkeys. The resulting electrode order is the same as in ``THINGS_normMUA.mat``, with every 64 consecutive electrodes belonging to the same array.
- **Normalization.** Independently for each electrode and recording day, the mean was subtracted from the responses, which were then divided by the standard deviation. The mean and standard deviation were computed across all test image trials of that day, and across all time points within the time window of the electrode's area (V1: 25–125 ms, V4: 50–150 ms, IT: 75–175 ms). These are the same time windows across which the responses in ``THINGS_normMUA.mat`` were averaged. Averaging each electrode's normalized responses across the time window of its area therefore results in the responses of ``THINGS_normMUA.mat``.

Finally, 64 channels were removed from the V1 data of monkey N, since they belong to an array that was cut during surgery, and contain no neural signal.
This results in 960 electrodes (15 arrays) for monkey N, and 1,024 electrodes (16 arrays) for monkey F.

Some IT electrodes (52 in monkey N, 7 in monkey F) show a brief transient response of unknown origin between stimulus onset and
the regular response (Papale et al., 2025). This transient response falls outside the time window of IT, but it is part of the
time-resolved responses.

More detailed preprocessing steps are described in the TVSD paper.

**Model training partition.** Single-trial spiking responses to 22,248 unique images from the THINGS database, each
presented once during passive fixation, were used for training. One set of encoding models are trained on the full training data. Another set of encoding
models are trained on four independent training data random splits (of 5,562 trials each), therefore generating
four different in silico spiking response predictions (i.e., repetitions) per image. A unique PCA random seed is derived for each combination of monkey and training split, ensuring independent PCA bases across encoding models.

**Model testing partition.** Spiking responses to 100 unique images, each repeated 30 times.

**Training procedure.** Independent encoding models were trained for each monkey (monkeyN and monkeyF).

**Noise ceiling.** The noise ceiling was computed from the 30 repeated presentations of each test image,
following the analytical procedure described in the Natural Scenes Dataset (NSD) paper (Allen et al., 2022).
The metadata additionally contains the oracle correlation provided in the TVSD (``oracle``). This is the correlation between the
responses to a single repetition of the test images and the average responses across the remaining 29 repetitions, averaged
across all 30 repetitions. It is based on the responses of ``THINGS_normMUA.mat`` (i.e., averaged across time), and estimates
the noise ceiling for predicting single trials.

**Output.** Each encoding model predicts time-resolved, normalized MUA responses (in units of standard deviations) for all
electrodes (960 for monkey N, 1,024 for monkey F), or for user-specified subsets, across 300 time points for each input image.

Metadata
--------

**utah_array**

    **times** : ``(300,)`` - Time points (-100ms to 199ms)

    **electrode_order** : ``(n_electrodes,)`` - Channel of each electrode in THINGS_MUA_trials.mat (0-based)

    **normalization_windows** : ``(n_electrodes, 2)`` - Start (excluded) and end (included) of the time window used to normalize each electrode (in ms)

    **monkey_id** : ``str`` - Monkey identifier

    **n_electrodes** : ``int`` - Number of electrodes (960 for monkey N, 1024 for monkey F)
**roi**

    **roi_assignments** : ``(n_electrodes,)`` - ROI assignment per electrode (0=V1, 1=V4, 2=IT)

    **roi_labels** : ``(3,)`` - ROI label names ['V1', 'V4', 'IT']
**encoding_model**


    **all_training_splits**: *Training data and encoding accuracy results for encoding models trained on all training splits*


    **train_img_ids** : ``(22248,)`` - Training stimulus IDs

    **train_stimuli** : ``(22248,)`` - Training image filenames

    **train_concepts** : ``(22248,)`` - Training object categories

    **train_days** : ``(22248,)`` - Recording days for training

    **train_sequence_pos** : ``(22248,)`` - Position in 4-image sequence

    **correlation_results** : ``(n_electrodes, 300)`` - Prediction accuracy (Pearson's r)

    **percent_noise_ceiling** : ``(n_electrodes, 300)`` - Noise ceiling normalized prediction accuracy (% of noise ceiling)

    **single_training_split_{N}**: *Training data and encoding accuracy results for encoding models trained on training split N (N=1,2,3,4)*


    **train_img_ids** : ``(5562,)`` - Training stimulus IDs

    **train_stimuli** : ``(5562,)`` - Training image filenames

    **train_concepts** : ``(5562,)`` - Training object categories

    **train_days** : ``(5562,)`` - Recording days for training

    **train_sequence_pos** : ``(5562,)`` - Position in 4-image sequence

    **correlation_results** : ``(n_electrodes, 300)`` - Prediction accuracy (Pearson's r)

    **percent_noise_ceiling** : ``(n_electrodes, 300)`` - Noise ceiling normalized prediction accuracy (% of noise ceiling)

    **test_img_ids** : ``(3000,)`` - Test stimulus IDs (individual trials)

    **test_stimuli** : ``(3000,)`` - Test image filenames (individual)

    **test_concepts** : ``(3000,)`` - Test object categories (individual)

    **test_days** : ``(3000,)`` - Recording days for test

    **test_sequence_pos** : ``(3000,)`` - Position in sequence for test

    **SNR** : ``(n_days, n_electrodes)`` - Signal-to-noise ratio per day per electrode (provided in the TVSD)

    **SNR_max** : ``(n_electrodes,)`` - Signal-to-noise ratio of the response to the preferred test image, per electrode (provided in the TVSD)

    **oracle** : ``(n_electrodes,)`` - Oracle correlation (Pearson's r) per electrode (provided in the TVSD)

    **ncsnr** : ``(n_electrodes, 300)`` - Noise ceiling signal-to-noise ratio per electrode/timepoint

    **noise_ceiling** : ``(n_electrodes, 300)`` - Noise ceiling per electrode/timepoint (in % of explained variance)

Input
-----

.. list-table::
   :widths: 20 80
   :stub-columns: 1

   * - Type
     - ``numpy.ndarray``
   * - Shape
     - ``['batch_size', 3, 'height', 'width']``
   * - Description
     - The input should be a batch of RGB images.
   * - Constraints
     - * Image values should be integers in range [0, 255].
       * Image dimensions (height, width) should be equal (square).
       * Minimum recommended image size: 224×224 pixels.

Output
------

.. list-table::
   :widths: 20 80
   :stub-columns: 1

   * - Type
     - ``numpy.ndarray``
   * - Shape
     - ``[batch_size, n_electrodes, n_timepoints] or [batch_size, repeats, n_electrodes, n_timepoints]``
   * - Description
     - | The output is a 3D or 4D array containing in silico utah-array responses.
       | The second dimension varies based on train_splits parameter:
       |   - When train_splits="all": shape is [batch_size, n_electrodes, n_timepoints]
       |   - When train_splits="single": shape is [batch_size, repeats, n_electrodes, n_timepoints]
       | 
       | The n_electrodes dimension corresponds to the number of electrodes in the selected ROI,
       | which varies by ROI and monkey.
       | The last dimension corresponds to the timepoints (300).
       | 
       | Monkey N electrode count:
       |   - V1: 448
       |   - V4: 256
       |   - IT: 256
       | 
       | Monkey F electrode count:
       |   - V1: 512
       |   - V4: 192
       |   - IT: 320
   * - Dimensions
     - | **batch_size**: Number of stimuli in the batch
       | **repeats**: Number of simulated repetitions of the same stimulus (always 4; only applies when using the encoding models trained on single training data splits)
       | **n_electrodes**: Number of electrodes in the selection
       | **timepoints**: Timepoints of recording

Parameters
---------

Parameters used in ``get_encoding_model``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

This function loads the encoding model.

.. list-table::
   :widths: 20 80
   :header-rows: 0

   * - **model_id**
     - | **Type:** str
       | **Required:** Yes
       | **Description:** Unique identifier of the model to load.
       | **Valid Values:** utah_array-tvsd-vit_b_32
       | **Example:** "utah_array-tvsd-vit_b_32"
   * - **subject**
     - | **Type:** str
       | **Required:** Yes
       | **Description:** Monkey ID
       | **Valid Values:** "N", "F"
       | **Example:** "N"
   * - **train_splits**
     - | **Type:** str
       | **Required:** No
       | **Description:** Specifies the training data split on which the encoding model is trained.
       | - "all": Use an encoding model trained on all training data splits.
       | - "single": Use encoding models trained on four independent training data random splits, therefore generating four different in silico spiking response predictions (i.e., repetitions) per image.
       | **Valid Values:** "all", "single"
       | **Example:** "single"
   * - **selection**
     - | **Type:** dict
       | **Required:** No
       | **Description:** Specifies which outputs to include in the model responses.
       | Can include specific electrodes and/or timepoints. If not provided,
       | utah-array responses are generated for all electrodes and time points.
       | 
       | **Properties:**
       | 
       | **roi**
       |     **Type:** list[str]
       |     **Description:** List of ROIs to include in the output
       |     **Valid values:** "V1", "V4", "IT"
       |     **Example:** ['V1', 'IT']
       | 
       | **electrodes**
       |     **Type:** numpy.ndarray
       |     **Description:** Binary one-hot encoded vector indicating which electrodes to include.
       |     Must have exactly the same length as the number of available electrodes (960 for monkey N, 1024 for monkey F).
       |     Each position set to 1 indicates that electrode should be included.
       |     **Example:** [0, 0, '...', 1, 1, 0]
       | 
       | **timepoints**
       |     **Type:** numpy.ndarray
       |     **Description:** Binary one-hot encoded vector indicating which timepoints to include.
       |     Must have exactly the same length as the number of available timepoints (300).
       |     Each position set to 1 indicates that timepoint should be included.
       |     **Example:** [0, 0, '...', 1, 1, 0]
   * - **device**
     - | **Type:** str
       | **Required:** No
       | **Description:** Device to run the model on. 'auto' will use CUDA if available, otherwise CPU.
       | **Valid Values:** "cpu", "cuda", "auto"
       | **Example:** "auto"

Parameters used in ``encode``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

This function generates in silico neural responses using the encoding model previously loaded.

.. list-table::
   :widths: 20 80
   :header-rows: 0

   * - **model**
     - | **Type:** BaseModelInterface
       | **Required:** Yes
       | **Description:** An instantiated and loaded encoding model.
   * - **stimulus**
     - | **Type:** numpy.ndarray
       | **Required:** Yes
       | **Description:** A batch of RGB images to be encoded. Images should be in integer format with values in the range [0, 255], and square dimensions (e.g. 224×224).
       | **Example:** "An array of shape [100, 3, 224, 224] representing 100 RGB images."
   * - **return_metadata**
     - | **Type:** bool
       | **Required:** No
       | **Description:** Whether to return the encoding model's metadata together with the in silico neural responses.
       | **Example:** True
   * - **show_progress**
     - | **Type:** bool
       | **Required:** No
       | **Description:** Whether to show a progress bar during encoding (for large batches).
       | **Example:** True

Parameters used in ``get_model_metadata``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

This function loads the encoding model's metadata without having to load the model itself.

.. list-table::
   :widths: 20 80
   :header-rows: 0

   * - **model_id**
     - | **Type:** str
       | **Required:** Yes
       | **Description:** Unique identifier of the model to load.
       | **Valid Values:** utah_array-tvsd-vit_b_32
       | **Example:** "utah_array-tvsd-vit_b_32"
   * - **subject**
     - | **Type:** str
       | **Required:** Yes
       | **Description:** Monkey ID
       | **Valid Values:** "N", "F"
       | **Example:** "N"

Performance
----------

**Accuracy Plots (AWS directory):**

* ``brain-encoding-response-generator/encoding_models/modality-utah_array/train_dataset-tvsd/model-vit_b_32/encoding_models_accuracy``

Example Usage
------------


.. code-block:: python

    from berg import BERG
    
    # Initialize BERG
    berg = BERG(berg_dir="path/to/brain-encoding-response-generator")
    
    # Load the model
    model = berg.get_encoding_model(
        "utah_array-tvsd-vit_b_32",
        subject="N",
        train_splits="single",
        selection={
            "roi": ["V1", "IT"],
            "electrodes": [0, 0, '...', 1, 1, 0],
            "timepoints": [0, 0, '...', 1, 1, 0]
        }
    )
    
    # Prepare the stimulus images
    # Image shape should be [batch_size, 3 RGB channels, height, width]
    stimulus = np.random.randint(0, 255, (100, 3, 256, 256))
    
    # Generates the in silico neural responses using the encoding model previously loaded
    responses = berg.encode(
        model,
        stimulus,
        show_progress=True
    )
    
    # The in silico fMRI responses will be a numpy.ndarray of shape:
    # [batch_size, n_electrodes, n_timepoints] or [batch_size, repeats, n_electrodes, n_timepoints]
    # where:
    # - repeats: Number of simulated repetitions of the same stimulus (always 4; only applies when using the encoding models trained on single training data splits)
    # - n_electrodes: Number of electrodes in the selection
    # - timepoints: Timepoints of recording
    
    # Generate in silico neural responses with metadata
    responses, metadata = berg.encode(
        model,
        stimulus,
        return_metadata=True
    )
    
    # Load the encoding model's metadata without having to load the model itself
    metadata = berg.get_model_metadata(
        "utah_array-tvsd-vit_b_32",
        subject="N"
    )
    

References
---------

* Model building code: https://github.com/gifale95/BERG/tree/main/berg_creation_code/02_train_encoding_models/train_dataset-tvsd/model-vit_b_32
* TVSD Paper (Papale et al., 2025): https://www.sciencedirect.com/science/article/pii/S089662732400881X
* TVSD Data (Papale et al., 2025): https://gin.g-node.org/paolo_papale/TVSD
* ViT-B/32 (Dosovitskiy et al., 2020): https://arxiv.org/abs/2010.11929