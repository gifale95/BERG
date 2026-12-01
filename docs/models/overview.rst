===================
Available Models
===================
This page provides an overview of the brain encoding models currently available in BERG.

Model Naming Convention
----------------------
BERG contains several encoding models, defined by the following model ID naming convention:

``{modality}-{dataset}-{model}``

where

* ``modality``: The neural recording modality on which the encoding model was trained.
* ``dataset``: The neural dataset on which the encoding model was trained.
* ``model``: The type of encoding model used.

For example:

- ``fmri-nsd-fwrf``: An fMRI encoding model trained on the NSD using feature-weighted receptive fields.
- ``eeg-things_eeg_2-vit_b_32``: An EEG model trained on the THINGS-EEG2 dataset using the ViT-B/32 visual transformer architecture.

Model Naming Convention (BrainScore models)
----------------------
BERG additionally contains a special class of encoding models that are trained on `BrainScore <https://www.brain-score.org>`_ benchmarks.
These models have a slightly different naming convention:

``brainscore_{modality}-{model}``

where

* ``modality``: The neural recording modality of the BrainScore benchmark on which the encoding model was trained (i.e. vision, language).
* ``model``: The specific BrainScore model used (e.g. AlexNet, GPT2-XL).

For example:

- ``brainscore_vision-alexnet``: A vision model trained on the BrainScore vision benchmark using the AlexNet architecture.
- ``brainscore_language-gpt2``: A language model trained on the BrainScore language benchmark using GPT-2.


Get Model Information
------------------------
You can get detailed information about any model using:

.. code-block:: python

   from berg import BERG
   
   berg = BERG("path/to/brain-encoding-response-generator")
   
   # List all available models
   all_models = berg.list_models()
   
   # Get detailed model information
   model_info = berg.describe("fmri-nsd-fwrf")

Available models
----------------------
Following is a list of all available models, grouped by ``modality``. The 🏆 icon indicates the best model for each ``dataset``.

modality-fmri
~~~~~~~~~~~~~
Encoding models trained on neural responses recorded with functional Magnetic Resonance Imaging (fMRI).

.. list-table::
   :header-rows: 1
   :widths: 3 60 40 20 10 10 10
   :class: wrap-table

   * - Best model
     - Model ID
     - Description
     - Training dataset
     - Species
     - Stimuli
     - Encoding accuracy
   * - 🏆
     - :doc:`model_cards/fmri-nsd_fsaverage-huze`
     - Mapping of vision transformer image features onto fMRI responses.
     - Natural Scenes Dataset (surface space)
     - Human
     - Images
     - `Accuracy plots <https://brain-encoding-response-generator.s3.us-west-2.amazonaws.com/index.html#encoding_models/modality-fmri/train_dataset-nsd_fsaverage/model-huze/encoding_models_accuracy/>`_
   * - 
     - :doc:`model_cards/fmri-nsd_fsaverage-vit_b_32`
     - Linear mapping of vision transformer image features onto fMRI responses.
     - Natural Scenes Dataset (surface space)
     - Human
     - Images
     - `Accuracy plots <https://brain-encoding-response-generator.s3.us-west-2.amazonaws.com/index.html#encoding_models/modality-fmri/train_dataset-nsd_fsaverage/model-vit_b_32/encoding_models_accuracy/>`_
   * - 
     - :doc:`model_cards/fmri-nsd_fsaverage-alexnet`
     - Linear mapping of AlexNet image features onto fMRI responses.
     - Natural Scenes Dataset (surface space)
     - Human
     - Images
     - `Accuracy plots <https://brain-encoding-response-generator.s3.us-west-2.amazonaws.com/index.html#encoding_models/modality-fmri/train_dataset-nsd_fsaverage/model-alexnet/encoding_models_accuracy/>`_
   * - 
     - :doc:`model_cards/fmri-nsd_fsaverage-alexnet_untrained`
     - Linear mapping of an untrained AlexNet image features onto fMRI responses.
     - Natural Scenes Dataset (surface space)
     - Human
     - Images
     - `Accuracy plots <https://brain-encoding-response-generator.s3.us-west-2.amazonaws.com/index.html#encoding_models/modality-fmri/train_dataset-nsd_fsaverage/model-alexnet_untrained/encoding_models_accuracy/>`_
   * - 🏆
     - :doc:`model_cards/fmri-nsd-fwrf`
     - Feature-weighted receptive fields, convolutional neural networks trained end-to-end to predict fMRI responses from input images.
     - Natural Scenes Dataset (volume space)
     - Human
     - Images
     - `Accuracy plots <https://brain-encoding-response-generator.s3.us-west-2.amazonaws.com/index.html#encoding_models/modality-fmri/train_dataset-nsd/model-fwrf/encoding_models_accuracy/>`_
   * - 🏆
     - :doc:`model_cards/fmri-bmd-s3d`
     - Linear mapping of 3D CNN video features onto fMRI responses.
     - BOLD Moments Dataset (MNI152 volume space)
     - Human
     - Videos
     - `Accuracy plots <https://brain-encoding-response-generator.s3.us-west-2.amazonaws.com/index.html#encoding_models/modality-fmri/train_dataset-bmd/model-s3d/encoding_models_accuracy/>`_
   * - 🏆
     - :doc:`model_cards/fmri-things_fmri_1-vit_b_32`
     - Linear mapping of vision transformer image features onto whole-brain fMRI responses.
     - THINGS fMRI1
     - Human
     - Images
     - `Accuracy plots <https://brain-encoding-response-generator.s3.us-west-2.amazonaws.com/index.html#encoding_models/modality-fmri/train_dataset-things_fmri_1/model-vit_b_32/encoding_models_accuracy/>`_
   * - 🏆
     - :doc:`model_cards/fmri-mosaic-CNN8_multihead_subAll_verticesVisual`
     - CNN predicting visual cortex responses (7,831 vertices) for 93 subjects across 8 datasets.
     - MOSAIC (all datasets)
     - Human
     - Images
     - `Accuracy plots <https://brain-encoding-response-generator.s3.us-west-2.amazonaws.com/index.html#encoding_models/modality-fmri/train_dataset-mosaic/model-CNN8_multihead_subAll_verticesVisual/encoding_models_accuracy/>`_
   * - 🏆
     - :doc:`model_cards/fmri-mosaic-CNN8_multihead_subNSD_verticesAll`
     - CNN predicting whole-cortex responses (57,051 vertices) for 8 NSD subjects.
     - MOSAIC (NSD)
     - Human
     - Images
     - `Accuracy plots <https://brain-encoding-response-generator.s3.us-west-2.amazonaws.com/index.html#encoding_models/modality-fmri/train_dataset-mosaic/model-CNN8_multihead_subNSD_verticesAll/encoding_models_accuracy/>`_
   * - 
     - :doc:`model_cards/fmri-tuckute_2024-GPT2_XL`
     - GPT2-XL–based linear encoding model (LLM embeddings + ridge regression) predicting brain responses to sentences.
     - `Tuckute et al., 2024 <https://www.nature.com/articles/s41562-023-01783-7>`_
     - Human
     - Text
     - `Accuracy plots <https://brain-encoding-response-generator.s3.us-west-2.amazonaws.com/index.html#encoding_models/modality-fmri/train_dataset-tuckute_2024/model-GPT2_XL/encoding_models_accuracy/>`_
   * - 
     - :doc:`model_cards/fmri-cneuromod_algo2025-text2fmri`
     - Transformer-based encoding model predicting whole-brain fMRI from video transcripts using LLM features
     - `CNeuromod/Algonauts 2025 <https://doi.org/10.48550/arXiv.2501.00504>`_
     - Human
     - Text
     - `Hugging Face Collection <https://huggingface.co/collections/ShreyDixit/text2fmri>`_
   * - 🏆
     - :doc:`model_cards/fmri-cneuromod_algo2025-vibe`
     - Multimodal fMRI encoding model fusing video, audio, and text features via a two-stage Transformer architecture
     - `Algonauts 2025 Challenge <https://algonautsproject.com/2025/braindata.html>`_
     - Human
     - Video + Audio + Text
     - `Accuracy Plots <https://brain-encoding-response-generator.s3.us-west-2.amazonaws.com/index.html#encoding_models/modality-fmri/train_dataset-cneuromod_algo2025/model-vibe/encoding_models_accuracy>`_
   * - 🏆
     - :doc:`model_cards/brainscore_language`
     - Gateway to 10+ GPT-family language models from BrainScore, mapped to human fMRI responses (9 subjects, 384 sentences) via PLS regression. Model weights hosted by BrainScore — not BERG.
     - `Pereira et al., 2018 <https://doi.org/10.1038/s41467-018-03068-4>`_
     - Human
     - Text
     - `BrainScore leaderboard <https://www.brain-score.org>`_
   * - 🏆
     - :doc:`model_cards/fmri-dascoli_2026-tribe_v2`
     - Tri-modal (video, audio, language) Transformer encoding model predicting whole-brain fMRI (20,484 vertices). First place in Algonauts 2025 (263 teams).
     - `Multi-study naturalistic fMRI <https://github.com/facebookresearch/tribev2>`_
     - Human
     - Video + Audio + Text
     - `TRIBE v2 paper <https://ai.meta.com/research/publications/a-foundation-model-of-vision-audition-and-language-for-in-silico-neuroscience/>`_
   * - 🏆
     - :doc:`model_cards/fmri-lebel2023-opt_1_3b`
     - OPT-1.3B–based linear encoding model (contextual LLM embeddings + ridge regression) predicting brain responses to spoken narratives, following `Antonello et al., 2023 <https://arxiv.org/abs/2305.11863>`_.
     - `LeBel et al., 2023 <https://doi.org/10.1038/s41597-023-02437-z>`_
     - Human
     - Text
     - `Accuracy plots <https://brain-encoding-response-generator.s3.us-west-2.amazonaws.com/index.html#encoding_models/modality-fmri/train_dataset-lebel2023/model-opt_1_3b_ridge/encoding_models_accuracy/>`_
  

modality-eeg
~~~~~~~~~~~~
Encoding models trained on neural responses recorded with Electroencephalography (EEG).

.. list-table::
   :header-rows: 1
   :widths: 3 60 40 20 10 10 10
   :class: wrap-table

   * - Best model
     - Model ID
     - Description
     - Training dataset
     - Species
     - Stimuli
     - Encoding accuracy
   * - 🏆
     - :doc:`model_cards/eeg-things_eeg_2-dinov2l`
     - Linear mapping of vision DINOv2-large image features onto EEG responses.
     - THINGS EEG2
     - Human
     - Images
     - `Accuracy plots <https://brain-encoding-response-generator.s3.us-west-2.amazonaws.com/index.html#encoding_models/modality-eeg/train_dataset-things_eeg_2/model-dinov2l/encoding_models_accuracy/>`_
   * -
     - :doc:`model_cards/eeg-things_eeg_2-vit_b_32`
     - Linear mapping of vision transformer image features onto EEG responses.
     - THINGS EEG2
     - Human
     - Images
     - `Accuracy plots <https://brain-encoding-response-generator.s3.us-west-2.amazonaws.com/index.html#encoding_models/modality-eeg/train_dataset-things_eeg_2/model-vit_b_32/encoding_models_accuracy/>`_
   * - 
     - :doc:`model_cards/eeg-things_eeg_2-alexnet`
     - Linear mapping of AlexNet image features onto EEG responses.
     - THINGS EEG2
     - Human
     - Images
     - `Accuracy plots <https://brain-encoding-response-generator.s3.us-west-2.amazonaws.com/index.html#encoding_models/modality-eeg/train_dataset-things_eeg_2/model-alexnet/encoding_models_accuracy/>`_
   * - 
     - :doc:`model_cards/eeg-things_eeg_2-alexnet_untrained`
     - Linear mapping of an untrained AlexNet image features onto EEG responses.
     - THINGS EEG2
     - Human
     - Images
     - `Accuracy plots <https://brain-encoding-response-generator.s3.us-west-2.amazonaws.com/index.html#encoding_models/modality-eeg/train_dataset-things_eeg_2/model-alexnet_untrained/encoding_models_accuracy/>`_

modality-meg
~~~~~~~~~~~~
Encoding models trained on neural responses recorded with Magnetoencephalography (MEG).

.. list-table::
   :header-rows: 1
   :widths: 3 60 40 20 10 10 10
   :class: wrap-table

   * - Best model
     - Model ID
     - Description
     - Training dataset
     - Species
     - Stimuli
     - Encoding accuracy
   * - 🏆
     - :doc:`model_cards/meg-things_meg_1-vit_b_32`
     - Linear mapping of vision transformer image features onto time-resolved whole-brain MEG responses.
     - THINGS MEG1
     - Human
     - Images
     - `Accuracy plots <https://brain-encoding-response-generator.s3.us-west-2.amazonaws.com/index.html#encoding_models/modality-meg/train_dataset-things_meg_1/model-vit_b_32/encoding_models_accuracy/>`_

modality-utah_array
~~~~~~~~~~~~~~~~~~~
Encoding models trained on neural responses recorded with Utah arrays (intracortical electrophysiology).

.. list-table::
   :header-rows: 1
   :widths: 3 60 40 20 10 10 10
   :class: wrap-table

   * - Best model
     - Model ID
     - Description
     - Training dataset
     - Species
     - Stimuli
     - Encoding accuracy
   * - 🏆
     - :doc:`model_cards/utah_array-tvsd-vit_b_32`
     - Linear mapping of vision transformer image features onto time-resolved intracortical spiking activity.
     - THINGS Ventral Stream Spiking Dataset (TVSD)
     - Macaque
     - Images
     - `Accuracy plots <https://brain-encoding-response-generator.s3.us-west-2.amazonaws.com/index.html#encoding_models/modality-utah_array/train_dataset-tvsd/model-vit_b_32/encoding_models_accuracy/>`_

modality-calcium_2p
~~~~~~~~~~~~~~~~~~~
Encoding models trained on neural responses recorded with two-photon calcium imaging.

.. list-table::
   :header-rows: 1
   :widths: 3 60 40 20 10 10 10
   :class: wrap-table

   * - Best model
     - Model ID
     - Description
     - Training dataset
     - Species
     - Stimuli
     - Encoding accuracy
   * - 🏆
     - :doc:`model_cards/calcium_2p-wang_2025-3DCNN`
     - Foundation model of mouse visual cortex, based on a spatiotemporal convolutional neural network (3D CNN + ConvLSTM).
     - `Wang et al., 2025 <https://doi.org/10.1038/s41586-025-08829-y>`_
     - Mouse
     - Videos
     - `Accuracy plots <https://brain-encoding-response-generator.s3.us-west-2.amazonaws.com/index.html#encoding_models/modality-calcium_2p/train_dataset-wang_2025/model-3DCNN/encoding_models_accuracy/>`_

modality-ephys
~~~~~~~~~~~~~~
Encoding models trained on extracellular electrophysiology recordings from macaque visual cortex.

.. list-table::
   :header-rows: 1
   :widths: 3 60 40 20 10 10 10
   :class: wrap-table

   * - Best model
     - Model ID
     - Description
     - Training dataset
     - Species
     - Stimuli
     - Encoding accuracy
   * - 🏆
     - :doc:`model_cards/brainscore_vision`
     - Gateway to 440+ vision models from BrainScore, mapped to macaque electrophysiology recordings (V1, V2, V4, IT) via PLS regression. Model weights hosted by BrainScore — not BERG.
     - `Freeman et al., 2013 <https://doi.org/10.1038/nn.3402>`_ (V1, V2); `Majaj et al., 2015 <https://doi.org/10.1152/jn.00262.2014>`_ (V4, IT)
     - Macaque
     - Images
     - `BrainScore leaderboard <https://www.brain-score.org/vision/leaderboard/>`_

modality-ecog
~~~~~~~~~~~~~
Encoding models trained on neural responses recorded with electrocorticography (ECoG).

.. list-table::
   :header-rows: 1
   :widths: 3 60 40 20 10 10 10
   :class: wrap-table

   * - Best model
     - Model ID
     - Description
     - Training dataset
     - Species
     - Stimuli
     - Encoding accuracy
   * - 🏆
     - :doc:`model_cards/ecog-zada2025-gpt2_xl`
     - Linear mapping of GPT-2 XL contextual word embeddings onto time-resolved high-gamma ECoG activity during natural speech comprehension.
     - `Zada et al., 2025 <https://doi.org/10.1038/s41597-025-05462-2>`_
     - Human
     - Text
     - `Accuracy plots <https://brain-encoding-response-generator.s3.us-west-2.amazonaws.com/index.html#encoding_models/modality-ecog/train_dataset-zada2025/model-gpt2_xl/encoding_models_accuracy/>`_

.. raw:: html

   <style>
   .wrap-table td {
       white-space: normal !important;
       word-wrap: break-word !important;
   }
   </style>
