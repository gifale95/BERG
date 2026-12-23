"""
Parameter validation utilities for BERG models.

This module provides reusable validation functions for model parameters
across different modalities.
"""

import numpy as np
from typing import Dict, List, Any, Optional, Union, Tuple

from berg.core.exceptions import InvalidParameterError, StimulusError


class ValidationError(Exception):
    """Internal exception for validation errors that will be converted to appropriate BERG exceptions."""
    pass


def validate_subject(subject: int, valid_subjects: List[int]) -> None:
    """
    Validate that a subject ID is in the list of valid subjects.
    
    Parameters
    ----------
    subject : int
        The subject ID to validate
    valid_subjects : list
        List of valid subject IDs
        
    Raises
    ------
    InvalidParameterError
        If the subject is not in the list of valid subjects
    """
    if subject not in valid_subjects:
        raise InvalidParameterError(
            f"Subject must be one of {valid_subjects}, got {subject}"
        )
        

def validate_subjects(
    subjects: Union[int, List[int], str, List[str]],
    valid_subjects: List[Union[int, str]]
) -> List[Union[int, str]]:
    """
    Validate subject parameter that can be a single subject, list of subjects, or "all".
    Works with both integer subjects (e.g., 1, 2, 3) and string subjects (e.g., "NSD-01").
    
    Parameters
    ----------
    subjects : int, list of int, str, or list of str
        The subject(s) to validate
    valid_subjects : list
        List of valid subject IDs (either integers or strings)
        
    Returns
    -------
    list
        Normalized list of subject IDs
        
    Raises
    ------
    InvalidParameterError
        If the subject parameter is invalid
    """
    
    if subjects == None:
        raise InvalidParameterError(
                f"Subject is not selected and must be one of {valid_subjects}, got {subjects}"
            )
    
    # Handle single integer
    if isinstance(subjects, int):
        if subjects not in valid_subjects:
            raise InvalidParameterError(
                f"Subject must be one of {valid_subjects}, got {subjects}"
            )
        return [subjects]
    
    # Handle string cases
    if isinstance(subjects, str):
        # Check for "all" first
        if subjects.lower() == "all":
            return valid_subjects
        # Check if it's a valid single subject string
        if subjects in valid_subjects:
            return [subjects]
        # Invalid subject string
        raise InvalidParameterError(
            f"Subject must be one of {valid_subjects} or 'all', got '{subjects}'"
        )
    
    # Handle list
    if isinstance(subjects, list):
        if len(subjects) == 0:
            raise InvalidParameterError("Subject list cannot be empty")
        
        invalid_subjects = [s for s in subjects if s not in valid_subjects]
        if invalid_subjects:
            raise InvalidParameterError(
                f"Invalid subject(s): {invalid_subjects}. Valid subjects are: {valid_subjects}"
            )
        
        return subjects
    
    # Invalid type
    raise InvalidParameterError(
        f"subjects must be an int, string, list, or 'all', got {type(subjects)}"
    )


def validate_selection_keys(selection: Dict[str, Any], valid_keys: List[str]) -> None:
    """
    Ensure that all keys in the selection dictionary are valid.

    Parameters
    ----------
    selection : dict
        The user-provided selection dictionary.
    valid_keys : list
        List of allowed keys (e.g. ["channels", "timepoints"]).

    Raises
    ------
    InvalidParameterError
        If any key in the selection is not valid.
    """
    for key in selection:
        if key not in valid_keys:
            raise InvalidParameterError(
                f"Invalid selection key: '{key}'. Valid keys are: {sorted(valid_keys)}"
            )



def validate_channels(
    channels: Any, 
    valid_channels: List[str]
) -> List[str]:
    """
    Validate channel selections.
    
    Parameters
    ----------
    channels : any
        The channels parameter to validate
    valid_channels : list
        List of valid channel names
        
    Returns
    -------
    list
        List of validated channel names
        
    Raises
    ------
    ValidationError
        If the channels parameter is invalid
    """
    if not isinstance(channels, list):
        raise ValidationError(
            f"channels parameter must be a list, got {type(channels)}"
        )
    
    # Verify all channels are valid
    invalid_channels = [ch for ch in channels if ch not in valid_channels]
    if invalid_channels:
        raise ValidationError(
            f"Invalid channel(s): {invalid_channels}. Valid channels are: {valid_channels}"
        )
    
    # Return the validated channels
    return channels


def validate_binary_array(
    array: Any, 
    expected_length: int,
    parameter_name: str = "binary array"
) -> np.ndarray:
    """
    Validate a binary (one-hot encoded) array.

    Parameters
    ----------
    array : any
        The array to validate
    expected_length : int
        The expected length of the array
    parameter_name : str, optional
        Name of the parameter for error messages

    Returns
    -------
    np.ndarray
        Validated binary array

    Raises
    ------
    ValidationError
        If the array is invalid
    """

    # Check if array is a list or numpy array
    if not isinstance(array, (list, np.ndarray)):
        raise ValidationError(
            f"{parameter_name} must be a list or numpy array, got {type(array)}"
        )
    
    # Convert to numpy array if it's a list
    if isinstance(array, list):
        array = np.array(array)
    
    # Check length
    if len(array) != expected_length:
        raise ValidationError(
            f"{parameter_name} must have exactly {expected_length} elements, got {len(array)}"
        )
    
    # Validate binary encoding (only 0s and 1s)
    if not np.all(np.isin(array, [0, 1])):
        raise ValidationError(
            f"{parameter_name} must be binary (contain only 0s and 1s)"
        )
    
    # Check if at least one element is selected
    if np.sum(array) == 0:
        raise ValidationError(
            f"At least one element in {parameter_name} must be selected (contain at least one 1)"
        )
    
    # Return the validated array and selected indices
    return array


def get_selected_indices(binary_array: np.ndarray) -> np.ndarray:
    """
    Get the indices of selected elements in a binary array.
    
    Parameters
    ----------
    binary_array : np.ndarray
        Binary array with 0s and 1s
        
    Returns
    -------
    np.ndarray
        Array of indices where the value is 1
    """

    return np.where(binary_array == 1)[0]


def validate_integer_list(
    values: Union[int, List[int]],
    valid_values: List[int],
    parameter_name: str = "parameter"
) -> List[int]:
    """
    Validate a parameter that can be a single integer or list of integers.
    
    Parameters
    ----------
    values : int or list of int
        The value(s) to validate
    valid_values : list of int
        List of valid integer values
    parameter_name : str, optional
        Name of the parameter for error messages
    
    Returns
    -------
    list of int
        Normalized list of validated integers
    
    Raises
    ------
    ValidationError
        If the values are invalid
    """
    # Handle single integer
    if isinstance(values, int):
        if values not in valid_values:
            raise ValidationError(
                f"{parameter_name} must be one of {valid_values}, got {values}"
            )
        return [values]
    
    # Handle list
    if isinstance(values, list):
        if len(values) == 0:
            raise ValidationError(f"{parameter_name} list cannot be empty")
        
        # Check all elements are integers
        if not all(isinstance(v, int) for v in values):
            raise ValidationError(
                f"All elements in {parameter_name} must be integers"
            )
        
        # Verify all values are valid
        invalid_values = [v for v in values if v not in valid_values]
        if invalid_values:
            raise ValidationError(
                f"Invalid {parameter_name} value(s): {invalid_values}. Valid values are: {valid_values}"
            )
        
        return values
    
    # Invalid type
    raise ValidationError(
        f"{parameter_name} must be an int or list of int, got {type(values)}"
    )


def validate_roi(roi: Any, valid_rois: List[str]) -> List[str]:
    """
    Validate one or multiple ROI selections.
    Accepts a string or a list of strings.
    Always returns a list of validated ROI strings.
    """

    # normalize to list
    roi_list = [roi] if isinstance(roi, str) else roi

    if not isinstance(roi_list, list):
        raise ValidationError(
            f"ROI must be a string or list of strings, got {type(roi)}"
        )

    validated = []
    for r in roi_list:
        if not isinstance(r, str):
            raise ValidationError(f"ROI must be a string, got {type(r)}")

        if r not in valid_rois:
            raise ValidationError(
                f"Invalid ROI: '{r}'. Valid ROIs are: {valid_rois}"
            )

        validated.append(r)

    return validated


def validate_pixel_values(stimulus: np.ndarray) -> np.ndarray:
    """
    Validate the pixel values of an image or video stimulus.

    Parameters
    ----------
    stimulus : np.ndarray
        The image or video stimulus to validate

    Returns
    -------
    np.ndarray
        The validated stimulus, with dtype uint8

    Raises
    ------
    StimulusError
        If the pixel values are not integers in range [0, 255]
    """
    if stimulus.dtype == np.uint8:
        return stimulus

    if not np.issubdtype(stimulus.dtype, np.integer):
        raise StimulusError(
            f"Pixel values must be integers in range [0, 255], got dtype "
            f"{stimulus.dtype}. Convert the stimulus to uint8 first (if its values "
            f"are in range [0, 1], multiply them by 255 before converting)."
        )

    if stimulus.min() < 0 or stimulus.max() > 255:
        raise StimulusError(
            f"Pixel values must be integers in range [0, 255], got values in "
            f"range [{stimulus.min()}, {stimulus.max()}]."
        )

    return stimulus.astype(np.uint8)