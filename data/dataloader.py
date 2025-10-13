"""
Data Loading Utilities for Diffusion Models.

This module provides dataset classes and data loading utilities for various data types
including matrix data and image datasets, with support for custom transformations.
"""

import os
from glob import glob
from typing import Callable, Optional

import numpy as np
import torch
from PIL import Image
from scipy.io import loadmat
from torch.utils.data import DataLoader
from torchvision.datasets import VisionDataset


# Registry for datasets
__DATASET__ = {}


def register_dataset(name: str):
    """
    Decorator to register a dataset class.
    
    Args:
        name (str): Name of the dataset
        
    Returns:
        function: Decorator function
        
    Raises:
        NameError: If dataset name is already registered
    """
    def wrapper(cls):
        if name in __DATASET__:
            raise NameError(f"Name {name} is already registered!")
        __DATASET__[name] = cls
        return cls
    return wrapper


def get_dataset(name: str, root: str, **kwargs):
    """
    Retrieve and instantiate a dataset by name.
    
    Args:
        name (str): Name of the dataset
        root (str): Root directory of the dataset
        **kwargs: Additional arguments for dataset initialization
        
    Returns:
        VisionDataset: Instantiated dataset
        
    Raises:
        NameError: If dataset name is not defined
    """
    if name not in __DATASET__:
        raise NameError(f"Dataset {name} is not defined.")
    return __DATASET__[name](root=root, **kwargs)


def get_dataloader(name: str,
                   root: str,
                   batch_size: int,
                   num_workers: int,
                   train: bool):
    """
    Create a DataLoader for the specified dataset.
    
    Args:
        name (str): Name of the dataset
        root (str): Root directory of the dataset
        batch_size (int): Batch size for the DataLoader
        num_workers (int): Number of worker processes for data loading
        train (bool): Whether this is for training (affects shuffling and drop_last)
        
    Returns:
        DataLoader: Configured DataLoader instance
    """
    dataset = get_dataset(name, root)
    dataloader = DataLoader(
        dataset, 
        batch_size=batch_size, 
        shuffle=train,  # Shuffle only for training
        num_workers=num_workers, 
        drop_last=train  # Drop incomplete batches only for training
    )
    return dataloader


@register_dataset(name='matrix')
class MatrixDataset(VisionDataset):
    """
    Dataset for matrix data stored in MATLAB .mat files.
    
    This dataset loads matrix data and corresponding labels from MATLAB .mat files.
    It is designed for problems involving matrix completion or linear algebra tasks.
    """
    
    def __init__(self, root: str, transforms: Optional[Callable] = None):
        """
        Initialize MatrixDataset.
        
        Args:
            root (str): Root directory containing the .mat file
            transforms (Optional[Callable]): Optional transform to apply to the data
        """
        super().__init__(root, transforms)
        
        # Load MATLAB data file
        self.mat_file_path = os.path.join(root, 'matrix.mat')
        self.mat_data = loadmat(self.mat_file_path)
        
        # Extract data and labels
        # Expected structure: 'T' contains the data, 'P' contains the labels
        self.data = self.mat_data['T']
        self.label = self.mat_data['P']
        
        # Validate data dimensions
        if len(self.data) != len(self.label):
            raise ValueError(f"Data and label dimensions mismatch: "
                           f"{len(self.data)} vs {len(self.label)}")

    def __len__(self):
        """
        Get the number of samples in the dataset.
        
        Returns:
            int: Number of samples
        """
        return len(self.data)

    def __getitem__(self, idx: int):
        """
        Get a sample from the dataset.
        
        Args:
            idx (int): Index of the sample to retrieve
            
        Returns:
            tuple: (matrix_data, label) where both are numpy arrays of type float32
        """
        # Extract matrix data and convert to float32
        matrix = self.data[idx][0].astype(np.float32)
        
        # Extract corresponding label and convert to float32
        label = self.label[idx][0].astype(np.float32)
        
        # Apply transformations if specified
        if self.transforms is not None:
            matrix = self.transforms(matrix)
            
        return matrix, label


@register_dataset(name='ffhq')
class FFHQDataset(VisionDataset):
    """
    FFHQ (Flickr-Faces-HQ) Dataset for image data.
    
    This dataset loads images from the FFHQ dataset, which contains high-quality
    human face images. It supports both RGB and grayscale conversion.
    """
    
    def __init__(self, root: str, transforms: Optional[Callable] = None):
        """
        Initialize FFHQDataset.
        
        Args:
            root (str): Root directory containing image files
            transforms (Optional[Callable]): Optional transform to apply to images
            
        Raises:
            AssertionError: If no image files are found in the specified directory
        """
        super().__init__(root, transforms)
        
        # Recursively find all PNG files in the directory
        self.fpaths = sorted(glob(os.path.join(root, '**', '*.png'), recursive=True))
        
        # Validate that files were found
        if len(self.fpaths) == 0:
            raise ValueError(f"No PNG files found in {root}. Check the root directory.")
            
        print(f"Found {len(self.fpaths)} images in {root}")

    def __len__(self):
        """
        Get the number of images in the dataset.
        
        Returns:
            int: Number of images
        """
        return len(self.fpaths)

    def __getitem__(self, index: int):
        """
        Get an image from the dataset.
        
        Args:
            index (int): Index of the image to retrieve
            
        Returns:
            PIL.Image or torch.Tensor: Image data, possibly transformed
        """
        fpath = self.fpaths[index]
        
        # Load image and convert to grayscale (L mode)
        # Note: Original code uses grayscale, but RGB could be used by changing to 'RGB'
        img = Image.open(fpath).convert('L')
        
        # Apply transformations if specified
        if self.transforms is not None:
            img = self.transforms(img)
        
        return img


# Example usage and additional dataset classes can be added below:

@register_dataset(name='custom')
class CustomDataset(VisionDataset):
    """
    Template for custom dataset implementations.
    
    This class serves as a template for creating new dataset classes.
    Inherit from this pattern to create datasets for different data types.
    """
    
    def __init__(self, root: str, transforms: Optional[Callable] = None, **kwargs):
        """
        Initialize custom dataset.
        
        Args:
            root (str): Root directory containing data files
            transforms (Optional[Callable]): Optional transform to apply to data
            **kwargs: Additional dataset-specific parameters
        """
        super().__init__(root, transforms)
        
        # Custom initialization logic here
        # self.data = ...  # Load your data
        # self.labels = ...  # Load your labels if applicable
        
    def __len__(self):
        """Return the number of samples in the dataset."""
        # return len(self.data)
        return 0  # Placeholder

    def __getitem__(self, index: int):
        """
        Get a sample from the dataset.
        
        Args:
            index (int): Index of the sample to retrieve
            
        Returns:
            Any: Sample data, with optional transformations applied
        """
        # data = self.data[index]
        
        # if self.transforms is not None:
        #     data = self.transforms(data)
            
        # return data
        return None  # Placeholder