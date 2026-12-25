import os
from typing import Any, Dict, List, Optional
import numpy as np
import torch
import yaml
import torchextractor as tx
from tqdm import tqdm
from torchvision import transforms as trn
from torchvision.models import vit_b_32, ViT_B_32_Weights

import torchvision
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from berg.core.exceptions import (
    InvalidParameterError,
    ModelLoadError,
    StimulusError,
)
from berg.core.parameter_validator import (
    validate_subject,
    validate_selection_keys,
    validate_binary_array,
    get_selected_indices
)
from berg.core.model_registry import register_model
from berg.interfaces.base_model import BaseModelInterface


# Load model info from YAML
def load_model_model_info():
    yaml_path = os.path.join(os.path.dirname(__file__), "..", "model_cards", "utah_array-tvsd-vit_b_32.yaml")
    with open(os.path.abspath(yaml_path), "r") as f:
        return yaml.safe_load(f)

# Load model_info once at the top
model_info = load_model_model_info()

register_model(
    model_id=model_info["model_id"],
    module_path="berg.models.utah_array.tvsd_vit_b_32",
    class_name="UtahArrayEncodingModel",
    modality=model_info.get("modality", "utah_array"),
    training_dataset=model_info.get("training_dataset", "tvsd"),
    yaml_path=os.path.join(os.path.dirname(__file__), "..", "model_cards", "utah_array-tvsd-vit_b_32.yaml")
)


class UtahArrayEncodingModel(BaseModelInterface):
    """
    Utah Array encoding model using vision transformer to generate
    in silico spiking responses for the TVSD dataset.
    """
    
    MODEL_ID = model_info["model_id"]
    SELECTION_KEYS = list(model_info["parameters"]["selection"]["properties"].keys())
    VALID_SUBJECTS = model_info["parameters"]["subject"]["valid_values"]
    VALID_TRAIN_SPLITS = model_info["parameters"]["train_splits"]["valid_values"]
    VALID_ROIS = model_info["parameters"]["selection"]["properties"]["roi"]["valid_values"]
    ELECTRODES_LENGTH = {"N": 960, "F": 1024}
    TIMEPOINTS_LENGTH = 300
    
    def __init__(
        self, 
        subject: str, 
        device: str = "auto", 
        selection: Optional[Dict] = None,
        train_splits: str = "all",
        berg_dir: Optional[str] = None
    ):
        """
        Initialize the Utah Array encoding model.
        
        Parameters
        ----------
        subject : str
            Monkey ID from the TVSD dataset. Must be "N" or "F".
        device : str, default="auto"
            Target device for computation. Options are "cpu", "cuda", or "auto".
            If "auto", will use GPU if available, otherwise CPU.    
        selection : dict, optional
            Specifies which outputs to include in the model responses.
            Can include specific ROIs, electrodes, and/or timepoints.
            - roi: List of brain areas to include (V1, V4, IT)
            - electrodes: Binary one-hot encoded vector for electrode selection
            - timepoints: Binary one-hot encoded vector for timepoint selection
        train_splits : str, default="all"
            Training data split specification. Options are "all" (complete training set)
            or "single" (four independent splits generating 4 repeats per image).
        berg_dir : str, optional
            Root path to the BERG directory containing model files and weights.
        """
        # Assign Parameters
        self.subject = subject
        self.train_splits = train_splits
        self.berg_dir = berg_dir
        self.model = None
        
        # Parameters from selection
        self.selection = selection
        self.selected_rois = None
        self.selected_electrodes = None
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
        
        # Validate train_splits
        if self.train_splits not in self.VALID_TRAIN_SPLITS:
            raise InvalidParameterError(
                f"train_splits must be one of {self.VALID_TRAIN_SPLITS}, got '{self.train_splits}'"
            )
        
        if self.selection is not None:
            # Validate selection keys
            validate_selection_keys(self.selection, self.SELECTION_KEYS)
            
            # Validate ROIs
            if "roi" in self.selection:
                roi_list = self.selection["roi"]
                if not isinstance(roi_list, list):
                    raise InvalidParameterError("ROI must be provided as a list")
                
                invalid_rois = [r for r in roi_list if r not in self.VALID_ROIS]
                if invalid_rois:
                    raise InvalidParameterError(
                        f"Invalid ROI(s): {invalid_rois}. "
                        f"Valid ROIs are: {self.VALID_ROIS}"
                    )
                self.selected_rois = roi_list
            
            # Validate electrodes
            if "electrodes" in self.selection:
                electrodes_array = validate_binary_array(
                    self.selection["electrodes"],
                    self.ELECTRODES_LENGTH[self.subject],
                    "electrodes"
                )
                self.selected_electrodes = get_selected_indices(electrodes_array)
            
            # Validate timepoints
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
        subject and training split. Only loads weights for selected electrodes
        and timepoints to optimize memory usage.
        """

        try:
            # Get the Utah Array electrode and time points dimensions
            metadata_dir = os.path.join(
                self.berg_dir, 'encoding_models', 'modality-utah_array',
                'train_dataset-tvsd', 'model-vit_b_32',
                'metadata', f'metadata_monkey{self.subject}.npy'
            )
            self.metadata = np.load(metadata_dir, allow_pickle=True).item()
            
            # Get electrode mapping if ROI selection is specified
            if self.selected_rois is not None:
                if self.selected_electrodes is None:
                    self.selected_electrodes = np.array([])
                electrode_indices = self.metadata['roi']['roi_assignments']
                for roi in self.selected_rois:

                    roi_index = list(self.metadata['roi']['roi_labels']).index(roi)
                    roi_electrodes = np.where(electrode_indices==roi_index)[0]
                    self.selected_electrodes = np.append(self.selected_electrodes,roi_electrodes).astype(int)
                self.selected_electrodes = sorted(list(set(self.selected_electrodes)))
            
            # If no electrodes selected, use all
            if self.selected_electrodes is None:
                self.selected_electrodes = list(range(self.ELECTRODES_LENGTH[self.subject]))
            
            # If no timepoints selected, use all
            if self.selected_timepoints is None:
                self.selected_timepoints = list(range(self.TIMEPOINTS_LENGTH))
            
            # Load the vision transformer
            self.feature_extractor = self._load_feature_extractor(self.device)        
            
            # Load the scaler, PCA, and trained regression weights
            if self.train_splits == "single":
                # Load weights for all 4 splits
                self.scalers = []
                self.pcas = []
                self.regs = []
                for split_idx in range(1, 5):
                    scaler, pca, reg = self._load_encoding_weights(f'single_training_split_{split_idx}')
                    self.scalers.append(scaler)
                    self.pcas.append(pca)
                    self.regs.append(reg)
                print(f"Model loaded on {self.device} for monkey {self.subject} (4 training splits)")
            else:
                # Load weights for all training data
                self.scaler, self.pca, self.reg = self._load_encoding_weights('all_training_splits')
                print(f"Model loaded on {self.device} for monkey {self.subject} (all training data)")
            
        except Exception as e:
            raise ModelLoadError(f"Failed to load model: {str(e)}")


    def _load_feature_extractor(self, device):
        """
        Load the ViT feature extractor for all 12 transformer layers.
        
        Parameters
        ----------
        device : str
            Computation device ("cpu" or "cuda").
        
        Returns
        -------
        tx.Extractor
            Torchextractor wrapped model configured to extract 
            representations from all 12 transformer layers.
        """
        # Load ViT model
        weights = ViT_B_32_Weights.DEFAULT
        model = vit_b_32(weights=weights)
        model.to(device)
        
        if device == 'cuda':
            model = model.float()
        
        model.eval()

        
        # Define layer names for all 12 transformer blocks
        layer_names = ['encoder.layers.encoder_layer_0',
                            'encoder.layers.encoder_layer_1',
                            'encoder.layers.encoder_layer_2',
                            'encoder.layers.encoder_layer_3',
                            'encoder.layers.encoder_layer_4',
                            'encoder.layers.encoder_layer_5',
                            'encoder.layers.encoder_layer_6',
                            'encoder.layers.encoder_layer_7',
                            'encoder.layers.encoder_layer_8',
                            'encoder.layers.encoder_layer_9',
                            'encoder.layers.encoder_layer_10',
                            'encoder.layers.encoder_layer_11']
        
        # Wrap the visual encoder with torchextractor
        feature_extractor = tx.Extractor(model, layer_names)
        
        # Define the image preprocessing (same as during model training)
        self.transform = trn.Compose([
            trn.Lambda(lambda img: trn.CenterCrop(min(img.shape[-2:]))(img)),
            trn.Resize((224,224), antialias=True),
            trn.ConvertImageDtype(torch.float32),
            trn.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        
        return feature_extractor


    def _load_encoding_weights(self, split_name='all_training_splits'):
        """
        Load pretrained scaler, PCA, and regression weights for a specific training split.
        Applies electrode/timepoint selection to create model.
        
        Parameters
        ----------
        split_name : str
            Name of the training split to load weights from.
            E.g., 'all_training_splits' or 'single_training_split_1'
        
        Returns
        -------
        tuple
            A tuple containing (scaler, pca, reg) where:
            - scaler : StandardScaler - Fitted feature normalization object
            - pca : PCA - Fitted principal component analysis model
            - reg : LinearRegression - Model with only selected weights
        """
        # Load all weights
        weights_dir = os.path.join(
            self.berg_dir, 
            'encoding_models', 
            'modality-utah_array',
            'train_dataset-tvsd', 
            'model-vit_b_32',
            'encoding_models_weights',
            f'weights_monkey{self.subject}_{split_name}.npy'
        )
        weights = np.load(weights_dir, allow_pickle=True).item()
        
        # Reconstruct scaler
        scaler = StandardScaler()
        scaler.scale_ = weights['scaler_param']['scale_']
        scaler.mean_ = weights['scaler_param']['mean_']
        scaler.var_ = weights['scaler_param']['var_']
        scaler.n_features_in_ = weights['scaler_param']['n_features_in_']
        scaler.n_samples_seen_ = weights['scaler_param']['n_samples_seen_']
        
        # Reconstruct PCA
        pca = PCA(n_components=250, random_state=20200220)
        pca.components_ = weights['pca_param']['components_']
        pca.explained_variance_ = weights['pca_param']['explained_variance_']
        pca.explained_variance_ratio_ = weights['pca_param']['explained_variance_ratio_']
        pca.singular_values_ = weights['pca_param']['singular_values_']
        pca.mean_ = weights['pca_param']['mean_']
        pca.n_components_ = weights['pca_param']['n_components_']
        pca.n_samples_ = weights['pca_param']['n_samples_']
        pca.noise_variance_ = weights['pca_param']['noise_variance_']
        pca.n_features_in_ = weights['pca_param']['n_features_in_']
        
        # Create masks for selection
        electrode_mask = np.zeros(self.ELECTRODES_LENGTH[self.subject], dtype=bool)
        electrode_mask[self.selected_electrodes] = True
        
        time_mask = np.zeros(self.TIMEPOINTS_LENGTH, dtype=bool)
        time_mask[self.selected_timepoints] = True
        
        # Combined mask for flattened neural space (electrodes x times)
        combined_mask = (electrode_mask[:, None] & time_mask[None, :]).flatten()
        
        # Slice regression weights to selected subset only
        coef_subset = weights['reg_param']['coef_'][combined_mask, :]
        intercept_subset = weights['reg_param']['intercept_'][combined_mask]
        
        # Build regression model with only selected weights
        reg = LinearRegression()
        reg.coef_ = coef_subset
        reg.intercept_ = intercept_subset
        reg.n_features_in_ = weights['reg_param']['n_features_in_']
        
        return scaler, pca, reg


    def generate_response(
        self,
        stimulus: np.ndarray,
        show_progress: bool = True
    ) -> np.ndarray:
        """
        Generate in silico Utah Array spiking responses for a batch of images.
        
        Parameters
        ----------
        stimulus : np.ndarray
            Images for which the in silico neural responses are generated. Must be
            a 4-D numpy array of shape (Batch size x 3 RGB Channels x Width x
            Height) consisting of integer values in the range [0, 255].
            Furthermore, the images must be of square size (i.e., equal width and
            height).
        show_progress : bool, default=True
            Whether to display a progress bar during encoding.
        
        Returns
        -------
        insilico_spike_responses : np.ndarray
            In silico spiking response array. Shape depends on train_splits parameter:
            - If train_splits="all": (batch_size, n_selected_electrodes, n_selected_timepoints)
            - If train_splits="single": (batch_size, 4, n_selected_electrodes, n_selected_timepoints)
        """
        # Validate stimulus
        if not isinstance(stimulus, np.ndarray) or len(stimulus.shape) != 4:
            raise StimulusError(
                "Stimulus must be a 4D numpy array (batch, channels, height, width)"
            )
        
        # Extract features and generate responses in batches
        batch_size = 100
        n_batches = int(np.ceil(len(stimulus) / batch_size))
        
        if show_progress:
            progress_bar = tqdm(range(n_batches), desc='Encoding Utah Array responses')
        else:
            progress_bar = range(n_batches)
        
        insilico_spike_responses = None
        
        with torch.no_grad():
            for b in progress_bar:

                # Image batch indices
                idx_start = b * batch_size
                idx_end = min(idx_start + batch_size, len(stimulus))
                
                # Preprocess the images from the current batch
                img_batch = self.transform(torch.from_numpy(
                    stimulus[idx_start:idx_end])).to(self.device)

                # Extract features
                _, features = self.feature_extractor(img_batch)
                
                # Extract all tokens from each layer and concatenate
                batch_features = []
                for layer_name in features.keys():
                    layer_features = features[layer_name]
                    # ViT output: (batch_size, n_patches, hidden_dim)
                    # Flatten all tokens: (batch_size, n_patches * hidden_dim)
                    layer_flat = layer_features.flatten(1, 2)
                    batch_features.append(layer_flat)

                # Concatenate features from all layers
                # Shape: (batch_size, 12_layers * 50_patches * 768_dim)
                ft = torch.cat(batch_features, dim=-1)
                ft = ft.detach().cpu().numpy()
                
                if self.train_splits == "single":
                    # Generate predictions from all 4 splits
                    batch_responses_list = []
                    for split_idx in range(4):
                        # Process features through scaler and PCA for this split
                        ft_split = self.scalers[split_idx].transform(ft)
                        ft_split = self.pcas[split_idx].transform(ft_split)
                        ft_split = ft_split.astype(np.float32)
                        
                        # Generate predictions with this split's model
                        batch_pred = self.regs[split_idx].predict(ft_split)
                        
                        # Reshape to (batch_size, n_electrodes, n_timepoints)
                        batch_resp = batch_pred.reshape(
                            batch_pred.shape[0],
                            len(self.selected_electrodes),
                            len(self.selected_timepoints)
                        )
                        batch_responses_list.append(batch_resp)
                    
                    # Stack along repeat dimension: (batch_size, 4, n_electrodes, n_timepoints)
                    batch_responses = np.stack(batch_responses_list, axis=1).astype(np.float32)
                else:
                    # Process features through scaler and PCA
                    ft = self.scaler.transform(ft)
                    ft = self.pca.transform(ft)
                    ft = ft.astype(np.float32)
                    
                    # Generate predictions with model
                    batch_pred = self.reg.predict(ft)
                    
                    # Reshape to (batch_size, n_electrodes, n_timepoints)
                    batch_responses = batch_pred.reshape(
                        batch_pred.shape[0],
                        len(self.selected_electrodes),
                        len(self.selected_timepoints)
                    ).astype(np.float32)
                
                # Combine with previous batches
                if insilico_spike_responses is None:
                    insilico_spike_responses = batch_responses
                else:
                    insilico_spike_responses = np.append(
                        insilico_spike_responses,
                        batch_responses,
                        axis=0
                    )
                
                if show_progress and isinstance(progress_bar, tqdm):
                    encoded_images = min((b + 1) * batch_size, len(stimulus))
                    progress_bar.set_postfix({
                        'Encoded images': encoded_images,
                        'Total images': len(stimulus)
                    })
        
        return insilico_spike_responses


    @classmethod
    def get_metadata(
        cls, 
        berg_dir=None, 
        subject=None,
        train_splits="all",
        model_instance=None, 
        **kwargs
    ) -> Dict[str, Any]:
        """
        Retrieve metadata for the model.
        
        Parameters
        ----------
        berg_dir : str
            Path to BERG directory.
        subject : str
            Monkey ID ("N" or "F").
        train_splits : str
            Training splits specification ("all" or "single").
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
            train_splits = model_instance.train_splits
        
        # If this method is called on an instance (rather than the class)
        elif not isinstance(cls, type) and isinstance(cls, BaseModelInterface):
            berg_dir = cls.berg_dir
            subject = cls.subject
            train_splits = cls.train_splits
        
        # Validate required parameters
        missing_params = []
        if berg_dir is None:
            missing_params.append('berg_dir')
        if subject is None:
            missing_params.append('subject')
        if train_splits is None:
            missing_params.append('train_splits')
        
        if missing_params:
            raise InvalidParameterError(
                f"Required parameters missing: {', '.join(missing_params)}"
            )
        
        # Validate parameters
        validate_subject(subject, cls.VALID_SUBJECTS)
        
        # Build metadata path
        file_name = os.path.join(
            berg_dir,
            'encoding_models',
            'modality-utah_array',
            'train_dataset-tvsd',
            'model-vit_b_32',
            'metadata',
            f'metadata_monkey{subject}.npy'
        )

        
        # Load metadata if file exists
        if os.path.exists(file_name):
            metadata = np.load(file_name, allow_pickle=True).item()
            return metadata
        else:
            raise FileNotFoundError(f"Metadata file not found for monkey {subject}")
    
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
            # The feature extractor is a torchextractor wrapper
            # Clear the underlying model
            if hasattr(self.feature_extractor, 'model'):
                if hasattr(self.feature_extractor.model, 'to'):
                    self.feature_extractor.model.to('cpu')
            
            self.feature_extractor = None
            
            # Force CUDA cache clear if available
            if torch.cuda.is_available():
                torch.cuda.empty_cache()