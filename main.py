"""
Main entry point for the GGDOpt project.

This module handles the training and sampling processes for guided diffusion models.
It includes configuration loading, model initialization, and execution of training/sampling pipelines.
"""

from functools import partial
import os
import argparse
import time

import yaml
import torch
import numpy as np
import scipy.io

from guided_diffusion.unet import create_model
from guided_diffusion.unet_1d import create_model_1d
from guided_diffusion.gaussian_diffusion import create_sampler
from util.logger import get_logger
from data.dataloader import get_dataloader


def load_yaml(file_path: str) -> dict:
    """
    Load YAML configuration file.
    
    Args:
        file_path (str): Path to the YAML configuration file
        
    Returns:
        dict: Configuration parameters
    """
    with open(file_path, 'r', encoding='utf-8') as file:
        config = yaml.load(file, Loader=yaml.FullLoader)
    return config


def launch():
    """
    Initialize the application by setting up argument parser and logger.
    
    Returns:
        tuple: Parsed arguments and logger instance
    """
    parser = argparse.ArgumentParser(description="GGDOpt - Guided Diffusion Optimization")

    # Configuration file arguments
    parser.add_argument('--model_config', type=str, 
                       default='./configs/model_config_linear.yaml',
                       help='Path to model configuration file')
    parser.add_argument('--train_config', type=str, 
                       default='./configs/train_config.yaml',
                       help='Path to training configuration file')
    parser.add_argument('--sample_config', type=str, 
                       default='./configs/sample_config.yaml',
                       help='Path to sampling configuration file')
    parser.add_argument('--guide_config', type=str, 
                       default='./configs/matrix_config.yaml',
                       help='Path to guidance configuration file')

    # Initialize logger
    train_config = load_yaml('./configs/train_config.yaml')
    tensorboard_path = os.path.join(train_config['save_dir'], "tensorboard")
    logger = get_logger(tensorboard_path)

    # Device configuration
    device_str = "cuda:0" if torch.cuda.is_available() else "cpu"
    parser.add_argument('--device', type=str, default=device_str,
                       help='Device to run the model on (cuda:0 or cpu)')
    logger.info("Device set to %s.", device_str)

    args = parser.parse_args()
    return args, logger


def get_guidance(guide_config):
    """
    Load guidance data from MATLAB file.
    
    Args:
        guide_config (dict): Guidance configuration parameters
        
    Returns:
        tuple: Guidance matrix A and vector b
    """
    guide_file_path = os.path.join(guide_config['data'], guide_config['type'])
    guide_data = scipy.io.loadmat(guide_file_path)
    
    A = guide_data['A']  # Guidance matrix
    b = guide_data['b']  # Guidance vector

    return A, b


def load(args, logger):
    """
    Load model, configurations, and prepare the sampling function.
    
    Args:
        args: Command line arguments
        logger: Logger instance
        
    Returns:
        tuple: Model, sampler, and sample function
    """
    # Load configurations
    model_config = load_yaml(args.model_config)
    train_config = load_yaml(args.train_config)
    sample_config = load_yaml(args.sample_config)
    guide_config = load_yaml(args.guide_config)

    # Initialize model
    device = torch.device(args.device)

    # Create 1D UNet model (commented 2D version available)
    model = create_model_1d(**model_config)
    model = model.to(device)
    model.eval()

    # Print model statistics
    total_params = sum(p.numel() for p in model.parameters())
    logger.info("Total model parameters: %d", total_params)

    # Prepare guidance operator and parameters
    function_type = guide_config['type']
    scale = guide_config['beta']
    guidance = get_guidance(guide_config)
    logger.info("Guidance type: %s, Scale: %s", function_type, scale)
    
    # Initialize diffusion sampler
    output_path = os.path.join(train_config['save_dir'], function_type)
    sampler = create_sampler(model=model, **sample_config)
    sample_function = partial(sampler.p_sample_loop, 
                             model=model, 
                             guidance=guidance, 
                             save_root=output_path)

    return model, sampler, sample_function


def train(model, sampler, args, logger):
    """
    Train the diffusion model.
    
    Args:
        model: Diffusion model to train
        sampler: Diffusion sampler instance
        args: Command line arguments
        logger: Logger instance
    """
    train_config = load_yaml(args.train_config)

    # Data loading configuration
    data_name = train_config['name']
    data_root = train_config['data_root']
    epochs = train_config['epochs']
    batch_size = train_config['batch_size']
    
    train_loader = get_dataloader(name=data_name, 
                                 root=data_root, 
                                 batch_size=batch_size, 
                                 num_workers=1, 
                                 train=True)

    # Optimizer configuration
    optimizer = torch.optim.Adam(model.parameters(), 
                                lr=0.0001, 
                                weight_decay=0,
                                betas=(0.9, 0.999), 
                                amsgrad=False,
                                eps=1e-8)

    # Start training
    sampler.train(model, logger, train_loader, optimizer, epochs, args)


def sample(sample_fn, args):
    """
    Generate samples using the trained diffusion model.
    
    Args:
        sample_fn: Sampling function
        args: Command line arguments
    """
    model_config = load_yaml(args.model_config)
    sample_config = load_yaml(args.sample_config)
    device = torch.device(args.device)

    # Sampling configuration
    num_samples = sample_config['num_samples']
    output_path = sample_config['out_path']

    # Initialize random noise for sampling
    x_start = torch.randn([num_samples, 1, 1, 8], 
                         device=device, 
                         dtype=torch.float32).requires_grad_()

    # Generate samples and measure time
    start_time = time.time()
    generated_sample = sample_fn(x_start=x_start, measurement=None, record=True)
    end_time = time.time()
    
    elapsed_time = end_time - start_time
    print(f"Sampling completed in: {elapsed_time:.2f} seconds")

    # Process and save results
    result = generated_sample.detach().cpu().numpy()
    result = np.squeeze(result)
    
    output_data = {"sample_out": result}
    output_file = os.path.join(".", "data", "matrix", f"img{0}.mat")
    scipy.io.savemat(output_file, output_data)


if __name__ == '__main__':
    print('Starting GGDOpt application...')
    
    # Initialize application
    args, logger = launch()

    # Load model and configurations
    model, sampler, sample_fn = load(args, logger)
    
    # Training phase
    # train(model, sampler, args, logger)

    # Sampling phase
    sample(sample_fn, args)
    
    print('Application completed successfully.')