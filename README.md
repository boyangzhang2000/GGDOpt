# GGDOpt

# GGDOpt: Gradient Guided Diffusion for Optimization

A research implementation of guided diffusion models for optimization tasks.

## Overview

GGDOpt implements guided diffusion models that combine the generative capabilities of diffusion processes with optimization constraints. The framework supports both unconditional generation and conditioned sampling for solving constrained optimization tasks.

## Project Structure
GGDOpt/  
├── configs/ # Configuration files  
│ ├── model_config.yaml # Model architecture configuration  
│ ├── train_config.yaml # Training parameters  
│ ├── sample_config.yaml # Sampling parameters  
│ └── matrix_config.yaml # Matrix problem configuration  
├── data/ # Data handling  
│ └── dataloader.py # Dataset classes and data loaders  
├── guided_diffusion/ # Core diffusion algorithms  
│ ├── unet.py # Standard UNet  
│ ├── unet_1d.py # 1D UNet for sequential data  
│ ├── gaussian_diffusion.py # Main diffusion implementation  
│ └── conditioning_method.py # Conditioning methods for guided diffusion  
├── models/ # Neural network checkpoints  
│ └── ckpt.pth  
├── results/ # Output directory for results  
├── util/ # Utility functions  
│ └── logger.py # Logging utilities  
└── main.py # Main entry point  

## Key Features

- **Flexible Diffusion Framework**: Supports both DDPM and DDIM sampling algorithms
- **Conditional Generation**: Multiple conditioning methods for guided diffusion
- **1D UNet Architecture**: Specialized architecture for sequential/matrix data
- **Modular Design**: Easy to extend with new conditioning methods and datasets
- **Academic Focus**: Clean, well-documented code suitable for research

## Installation

### Prerequisites

- Python 3.8+
- PyTorch 1.9+
- CUDA-compatible GPU (recommended)

### Dependencies

pip install torch torchvision numpy scipy Pillow einops pyyaml tqdm tensorboard

###　Quick Start

1. Data Preparation
Prepare your data in the appropriate format. For matrix problems, create a MATLAB .mat file with 'T' (data) and 'P' (labels) arrays.

2. Configuration
Edit the configuration files in configs/ directory．

3. Training

4. Sampling
