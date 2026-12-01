import os
from copy import deepcopy
from typing import Any, Dict, List, Optional, Union
import numpy as np
import torch
import torchvision
import yaml
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from torchvision.models.feature_extraction import create_feature_extractor
from tqdm import tqdm
from berg.core.exceptions import (
    InvalidParameterError,
    ModelLoadError,
    StimulusError,
)
from berg.core.parameter_validator import (
    validate_subject,
    validate_selection_keys,
    validate_channels,
    validate_binary_array,
    get_selected_indices
)
from berg.core.model_registry import register_model
from berg.interfaces.base_model import BaseModelInterface


# Load model info from YAML
def load_model_model_info():
    yaml_path = os.path.join(os.path.dirname(__file__), "..", "model_cards", "eeg-things_eeg_2-dinov2l.yaml")
    with open(os.path.abspath(yaml_path), "r") as f:
        return yaml.safe_load(f)

# Load model_info once at the top
model_info = load_model_model_info()

register_model(
    model_id=model_info["model_id"],
    module_path="berg.models.eeg.things_eeg2_dinov2l",
    class_name="EEGEncodingModel",
    modality=model_info.get("modality", "eeg"),
    training_dataset=model_info.get("training_dataset", "things_eeg_2"),
    yaml_path=os.path.join(os.path.dirname(__file__), "..", "model_cards", "eeg-things_eeg_2-dinov2l.yaml")
)


class EEGEncodingModel(BaseModelInterface):
    """
    EEG encoding model using a vision transformer backbone to generate
    in silico EEG responses for the THINGS-EEG-2 dataset.
    """
    
    MODEL_ID = model_info["model_id"]
    SELECTION_KEYS = list(model_info["parameters"]["selection"]["properties"].keys())
    VALID_SUBJECTS = model_info["parameters"]["subject"]["valid_values"]
    VALID_CHANNELS = model_info["parameters"]["selection"]["properties"]["channels"]["valid_values"]
    TIMEPOINTS_LENGTH = 140
    
    def __init__(self, subject: int, device: str = "auto", selection: Optional[Dict] = None, berg_dir: Optional[str] = None):
        """
        Initialize the EEG encoding model.
        
        Parameters
        ----------
        subject : int
            Subject number from the THINGS-EEG-2 dataset.
            Must be one of the valid subject IDs (1-10).
        device : str, default="auto"
            Target device for computation. Options are "cpu", "cuda", or "auto".
            If "auto", will use GPU if available, otherwise CPU.    
        selection : dict, optional
            Specifies which outputs to include in the model responses.
            Can include specific channels and/or timepoints.
            - channels: List of EEG channel names to include in the output
            - timepoints: Binary one-hot encoded vector indicating which timepoints to include
        berg_dir : str, optional
            Root path to the BERG directory containing model files and weights.
        """
        # Assign Parameters
        self.subject = subject
        self.berg_dir = berg_dir
        self.model = None

        # Parameters from selection
        self.selection = selection
        self.selected_channels = None
        self.selected_timepoints = None

        # Validate parameters
        self._validate_parameters()
        
        # Select device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device

    def _validate_parameters(self):
        """
        Validate user-provided parameters against supported model yaml.

        Ensures that subject IDs and other parameters match the expected
        values defined in the model's yaml.
        """

        # Validate subject
        validate_subject(self.subject, self.VALID_SUBJECTS)
        
        if self.selection is not None:
            # Validate selection keys
            validate_selection_keys(self.selection, self.SELECTION_KEYS)

            # Individual validations
            if "channels" in self.selection:
                self.selected_channels = validate_channels(
                    self.selection["channels"], self.VALID_CHANNELS
                )

            if "timepoints" in self.selection:
                timepoints_array = validate_binary_array(
                    self.selection["timepoints"],
                    self.TIMEPOINTS_LENGTH,
                    "timepoints"
                )
                self.selected_timepoints = get_selected_indices(timepoints_array)

    def load_model(self) -> None:
        """
        Load model weights, preprocessing pipeline, and regression layers.

        Loads the vision transformer backbone, preprocessing components 
        (scaler, PCA), and trained regression weights for the specified
        subject. Sets up all necessary components for generating EEG
        responses.
        """

        try:
            # Get the EEG channels and time points dimensions
            metadata_dir = os.path.join(
                self.berg_dir, 'encoding_models', 'modality-eeg',
                'train_dataset-things_eeg_2', 'model-dinov2l',
                'metadata', f'metadata_subject-{self.subject:02d}.npy'
            )
            metadata_dict = np.load(metadata_dir, allow_pickle=True).item()
            self.ch_names = metadata_dict['eeg']['ch_names']
            self.times = metadata_dict['eeg']['times']

            # If selected_channels is set, store the indices
            if self.selected_channels is not None:
                self.channel_indices = [self.ch_names.index(ch) for ch in self.selected_channels]
            else:
                # If no channels selected, use all channels
                self.channel_indices = range(len(self.ch_names))

            # If selected_timepoints is not set, use all timepoints
            if self.selected_timepoints is None:
                self.selected_timepoints = range(len(self.times))

            # Load the vision transformer
            self.feature_extractor = self._load_feature_extractor(self.device)

            # Load the scaler, PCA, and trained regression weights
            self.scaler_param, self.pca_weights, self.regression_weights = self._load_encoding_weights()

            print(f"Model loaded on {self.device} for subject {self.subject}")

        except Exception as e:
            raise ModelLoadError(f"Failed to load model: {str(e)}")


    def _load_feature_extractor(self, device):
        """
        Load the DINOv2 feature extractor.
        
        Parameters
        ----------
        device : str
            Computation device ("cpu" or "cuda").
        
        Returns
        -------
        torch.nn.Module
            Torch feature extractor model in eval mode.
        """

        feature_extractor = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitl14')
        feature_extractor.to(devices[0])
        feature_extractor.eval()

        return feature_extractor


    def _load_encoding_weights(self):
        """
        Load pretrained scaler and PCA transformation parameters.
        Loads and configures StandardScaler and PCA models with
        pre-computed parameters for feature normalization and
        dimensionality reduction.

        Load trained linear regression models for each EEG repetition.
        Loads the weights for the linear mapping from visual features
        to EEG responses, with separate models for each repetition.

        Returns
        -------
        tuple
            A tuple containing (scaler, pca, regression_weights) where:
            - scaler : StandardScaler - Fitted feature normalization object
            - pca : PCA - Fitted principal component analysis model
            - regression_weights: List of scikit-learn LinearRegression models,
                one per repetition.
        """

        # Load the PCA weights
        pca_weights_dir = os.path.join(
            self.berg_dir, 'encoding_models', 'modality-eeg',
            'train_dataset-things_eeg_2', 'model-dinov2l',
            'encoding_models_weights', 'pca_weights.npy'
        )
        pca_weights = np.load(pca_weights_dir, allow_pickle=True).item()
        scaler_param = pca_weights['scaler_param']
        pca_weights = pca_weights['pca_param']

        # Load the linear regression weights
        reg_weights_dir = os.path.join(
            self.berg_dir, 'encoding_models', 'modality-eeg',
            'train_dataset-things_eeg_2', 'model-dinov2l',
            'encoding_models_weights', 'weights_subject-'+
            format(self.subject, '02')+'.npy'
        )
        reg_weights = np.load(reg_weights_dir, allow_pickle=True).item()
        # Linear regression
        n_components = 250
        regression_weights = []
        for r in range(len(reg_weights['reg_param'])):
            reg = LinearRegression()
            coef_ = np.reshape(reg_weights['reg_param'][f'rep-{r+1}']['coef_'],
                (len(self.ch_names), len(self.times), n_components))
            coef_ = coef_[self.channel_indices]
            coef_ = coef_[:,self.selected_timepoints]
            reg.coef_ = np.reshape(coef_, (-1, n_components))
            intercept_ = np.reshape(reg_weights['reg_param'][f'rep-{r+1}']['intercept_'],
                (len(self.ch_names), len(self.times)))
            intercept_ = intercept_[self.channel_indices]
            intercept_ = intercept_[:,self.selected_timepoints]
            reg.intercept_ = np.reshape(intercept_, -1)
            reg.n_features_in_ = reg_weights['reg_param'][f'rep-{r+1}']['n_features_in_']
            regression_weights.append(deepcopy(reg))
            del reg

        return scaler_param, pca_weights, regression_weights


    def generate_response(
            self,
            stimulus: np.ndarray,
            show_progress: bool = True) -> np.ndarray:
        """
        Generate in silico EEG responses for a batch of images.

        Parameters
        ----------
        stimulus : np.ndarray
            Images for which the in silico neural responses are generated. Must be
            a 4-D numpy array of shape:
            (Batch size x 3 RGB Channels x 224 pixels Width x 224 pixels Height)
            consisting of integer values in the range [0, 255].
        show_progress : bool, default=True
            Whether to display a progress bar during encoding.

        Returns
        -------
        insilico_eeg_responses : np.ndarray
            In silico EEG response array of shape (batch_size, 4 repetitions,
            n_channels, n_times), where the number of channels and time points
            depends on The selection parameter.
        """

        # Validate stimulus
        if not isinstance(stimulus, np.ndarray) or len(stimulus.shape) != 4:
            raise StimulusError(
                "Stimulus must be a 4D numpy array (batch, channels, height, width)"
            )
        if stimulus.shape[2] != 224 or stimulus.shape[3] != 224:
            raise StimulusError(
                "Stimulus must have 224 pixels in height and width (shape: batch, channels, 224, 224)"
            )

        # DINOv2 uses the ImageNet-1k statistics for input normalization
        imagenet_mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(
            1, 3, 1, 1)
        imagenet_std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(
            1, 3, 1, 1)

        # Only the odd layers are used: layers 2, 4, ..., 24 (counting from 1),
        # i.e., the blocks with Python indices 1, 3, ..., 23
        n_blocks = 24
        blocks_to_take = list(range(1, n_blocks, 2))

        # Extract features and generate responses in batches
        batch_size = 100
        n_batches = int(np.ceil(len(stimulus) / batch_size))

        if show_progress:
            progress_bar = tqdm(range(n_batches), desc='Encoding EEG responses')
        else:
            progress_bar = range(n_batches)

        insilico_eeg_responses = None

        with torch.no_grad():
            for b in progress_bar:

                # Image batch indices
                idx_start = b * batch_size
                idx_end = idx_start + batch_size

                # Preprocess the images from the current batch
                img_batch = torch.from_numpy(np.ascontiguousarray(
                    stimulus[idx_start:idx_end])).to(self.device)
                # (batch, height, width, channels) uint8 -> (batch, channels, height,
                # width) float32, scaled to [0, 1] and standardized
                img_batch = img_batch.permute(0, 3, 1, 2).float().div_(255)
                img_batch = (img_batch - imagenet_mean) / imagenet_std

                # Extract features
                with torch.inference_mode():
                    block_outputs = self.feature_extractor.get_intermediate_layers(
                        img_batch, n=blocks_to_take, reshape=False,
                        return_class_token=True, norm=1)

                # Flatten the features acrossx layers
                tokens = [torch.cat((class_token.unsqueeze(1), patch_tokens),
                    dim=1).flatten(start_dim=1).to(torch.float32)
                    for patch_tokens, class_token in block_outputs]
                tokens = torch.stack(tokens, dim=-1)
                tokens = tokens.cpu().numpy()

                # Downsample the features with PCA
                features = ((tokens - self.scaler_param['mean_']) / self.scaler_param['scale_']) @ self.pca_weights
                del block_outputs, img_batch, tokens
                torch.cuda.empty_cache()

                # Generate responses for each repetition
                insilico_eeg_part = []
                for r in range(len(self.regression_weights)):

                    # Generate the in silico EEG responses for all channels and timepoints
                    insilico_eeg = self.regression_weights[r].predict(features).astype(np.float32)

                    # Reshape to (Images x Channels x Time)
                    insilico_eeg = np.reshape(insilico_eeg,
                        (len(insilico_eeg), len(self.channel_indices),
                        len(self.selected_timepoints))
                    )

                    insilico_eeg_part.append(insilico_eeg)

                # Reshape to (Images x Repeats x Channels x Time)
                batch_responses = np.swapaxes(np.asarray(insilico_eeg_part), 0, 1)
                batch_responses = batch_responses.astype(np.float32)

                # Combine with previous batches
                if insilico_eeg_responses is None:
                    insilico_eeg_responses = batch_responses
                else:
                    insilico_eeg_responses = np.append(
                        insilico_eeg_responses,
                        batch_responses,
                        axis=0
                    )

                if show_progress and isinstance(progress_bar, tqdm):
                    encoded_images = min((b + 1) * batch_size, len(stimulus))
                    progress_bar.set_postfix({
                        'Encoded images': encoded_images,
                        'Total images': len(stimulus)
                    })

        return insilico_eeg_responses


    @classmethod
    def get_metadata(cls, berg_dir=None, subject=None, model_instance=None, **kwargs) -> Dict[str, Any]:
        """
        Retrieve metadata for the model.
        
        Parameters
        ----------
        berg_dir : str
            Path to BERG directory.
        subject : int
            Subject number.
        model_instance : BaseModelInterface
            If provided, extract parameters from this model instance.
        **kwargs
            Additional parameters.
                
        Returns
        -------
        Dict[str, Any]
            Metadata dictionary.
        """
        # If model_instance is provided, extract parameters from it
        if model_instance is not None:
            berg_dir = model_instance.berg_dir
            subject = model_instance.subject

        # If this method is called on an instance (rather than the class)
        elif not isinstance(cls, type) and isinstance(cls, BaseModelInterface):
            berg_dir = cls.berg_dir
            subject = cls.subject

        # Validate required parameters
        missing_params = []
        if berg_dir is None: missing_params.append('berg_dir')
        if subject is None: missing_params.append('subject')

        if missing_params:
            raise InvalidParameterError(f"Required parameters missing: {', '.join(missing_params)}")

        # Validate parameters
        validate_subject(subject, cls.VALID_SUBJECTS)

        # Build metadata path
        file_name = os.path.join(berg_dir, 
                                'encoding_models', 
                                'modality-eeg',
                                'train_dataset-things_eeg_2', 
                                'model-dinov2l', 
                                'metadata',
                                f'metadata_subject-{subject:02d}.npy')

        # Load metadata if file exists
        if os.path.exists(file_name):
            metadata = np.load(file_name, allow_pickle=True).item()
            return metadata
        else:
            raise FileNotFoundError(f"Metadata file not found for subject {subject}")


    @classmethod
    def get_model_id(cls) -> str:
        """
        Return the model's unique string identifier.
        
        Returns
        -------
        str
            Model ID string that identifies this model in the registry.
        """
        return cls.MODEL_ID


    def cleanup(self) -> None:
        """
        Release GPU memory and unload the feature extractor.
        
        Frees GPU memory by moving models to CPU and clearing CUDA cache
        if available, preventing memory leaks when working with multiple
        models.
        """
        if hasattr(self, 'feature_extractor'):
            # Free GPU memory if using CUDA
            if hasattr(self.feature_extractor, 'to'):
                self.feature_extractor.to('cpu')
            
            self.feature_extractor = None
            
            # Force CUDA cache clear if available
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
