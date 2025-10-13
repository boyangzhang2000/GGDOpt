"""
Gaussian Diffusion Model Implementation.

This module implements the core algorithms for training and sampling from
Gaussian diffusion models, including DDPM and DDIM samplers.
"""

import math
import os
import time
from functools import partial

import numpy as np
import scipy.io
import torch
import torchvision.utils as tvu
from PIL import Image
from tqdm.auto import tqdm

from .posterior_mean_variance import get_mean_processor, get_var_processor


# Global counter for image saving
IMAGE_COUNTER = 0


def save_images(images, path, **kwargs):
    """
    Save a grid of images to the specified path.
    
    Args:
        images (torch.Tensor): Batch of images to save
        path (str): Output file path
        **kwargs: Additional arguments for make_grid
    """
    grid = tvu.make_grid(images, **kwargs)
    ndarr = grid.permute(1, 2, 0).to('cpu').numpy()
    image = Image.fromarray(ndarr)
    image.save(path)


def noise_estimation_loss(model, x0, t, e, a, keepdim=False):
    """
    Compute the noise estimation loss for diffusion training.
    
    Args:
        model: Diffusion model
        x0 (torch.Tensor): Original clean data
        t (torch.LongTensor): Diffusion timesteps
        e (torch.Tensor): Ground truth noise
        a (torch.Tensor): Alpha coefficients
        keepdim (bool): Whether to keep dimensions for loss
        
    Returns:
        torch.Tensor: Computed loss value
    """
    x = x0 * a.sqrt() + e * (1.0 - a).sqrt()
    output = model(x, t.float())
    
    if keepdim:
        return (e - output).square().sum(dim=(1, 2, 3))
    else:
        return (e - output).square().sum(dim=(1, 2)).mean(dim=0)


def myloss(model, x0, t, e, b):
    """
    Custom loss function combining reconstruction and noise estimation.
    
    Args:
        model: Diffusion model
        x0 (torch.Tensor): Original clean data
        t (torch.LongTensor): Diffusion timesteps
        e (torch.Tensor): Ground truth noise
        b (torch.Tensor): Beta coefficients
        
    Returns:
        torch.Tensor: Combined loss value
    """
    a = (1 - b).cumprod(dim=0).index_select(0, t).view(-1, 1, 1, 1)
    x = x0 * a.sqrt() + e * (1.0 - a).sqrt()
    y = model(x, t.float())

    # Create identity-like target for reconstruction loss
    z = [i / 4096 * 255 for i in range(64 * 64)]
    eye_target = torch.tensor(z).reshape((64, 64)).transpose(0, 1)
    eye_target = eye_target.view(-1, 1, y.shape[-1], y.shape[-1])
    
    # Reconstruction loss
    reconstruction = (x - y * (1.0 - a).sqrt()) / a.sqrt()
    loss1 = torch.mean(torch.pow(reconstruction - eye_target, 2))
    
    # Noise estimation loss
    loss2 = (e - y).square().sum(dim=(1, 2, 3)).mean(dim=0)
    
    # Combine losses
    gamma = 0.5
    return (1 - gamma) * loss1 + gamma * loss2


def testloss(model, x0):
    """
    Test loss function for model evaluation.
    
    Args:
        model: Diffusion model
        x0 (torch.Tensor): Input data
        
    Returns:
        torch.Tensor: Computed test loss
    """
    x0 = (x0 * torch.tensor([[[[1.0]]]])).requires_grad_()
    loss = torch.zeros(1)
    delta = 0.1
    
    for k in range(100):
        e = torch.randn_like(x0)
        k_tensor = torch.tensor([k]).float().requires_grad_()
        y = model(x0, k_tensor)
        x1 = x0 + torch.sqrt(torch.tensor([2.0])) * e + y

        # Compute gradient approximation
        dy = model(x0 + delta * torch.ones_like(x0), k_tensor)
        grad = (dy - y) / delta

        # Accumulate loss
        loss = loss + (k_tensor * k_tensor * torch.sum(grad) - 
                      k_tensor * torch.sum(x0 * y) - 1).square()
        x0 = x1

    return loss / 100


def condition_loss(model, x0, t, y, e, b, keepdim=False):
    """
    Conditional loss function for guided diffusion.
    
    Args:
        model: Conditional diffusion model
        x0 (torch.Tensor): Original clean data
        t (torch.LongTensor): Diffusion timesteps
        y (torch.Tensor): Conditioning information
        e (torch.Tensor): Ground truth noise
        b (torch.Tensor): Beta coefficients
        keepdim (bool): Whether to keep dimensions for loss
        
    Returns:
        torch.Tensor: Conditional loss value
    """
    a = (1 - b).cumprod(dim=0).index_select(0, t).view(-1, 1, 1, 1)
    x = x0 * a.sqrt() + e * (1.0 - a).sqrt()
    output = model(x, t.float(), y.float())
    
    if keepdim:
        return (e - output).square().sum(dim=(1, 2, 3))
    else:
        return (e - output).square().sum(dim=(1, 2, 3)).mean(dim=0)


# Registry for different loss functions
LOSS_REGISTRY = {
    'simple': noise_estimation_loss,
    'test': testloss,
    'cond': condition_loss
}


# Sampler registry for different diffusion samplers
__SAMPLER__ = {}


def register_sampler(name: str):
    """
    Decorator to register a sampler class.
    
    Args:
        name (str): Name of the sampler
        
    Returns:
        function: Decorator function
    """
    def wrapper(cls):
        if name in __SAMPLER__:
            raise NameError(f"Name {name} is already registered!")
        __SAMPLER__[name] = cls
        return cls
    return wrapper


def get_sampler(name: str):
    """
    Retrieve a sampler by name.
    
    Args:
        name (str): Name of the sampler
        
    Returns:
        class: Sampler class
    """
    if name not in __SAMPLER__:
        raise NameError(f"Name {name} is not defined!")
    return __SAMPLER__[name]


def create_sampler(model, sampler, steps, beta_start, beta_end, noise_schedule,
                   model_mean_type, model_var_type, dynamic_threshold, clip_denoised,
                   rescale_timesteps, num_samples, out_path, timestep_respacing=""):
    """
    Create a diffusion sampler with specified configuration.
    
    Args:
        model: Diffusion model
        sampler (str): Sampler type ('ddpm' or 'ddim')
        steps (int): Number of diffusion steps
        beta_start (float): Starting beta value
        beta_end (float): Ending beta value
        noise_schedule (str): Noise schedule type
        model_mean_type (str): Type of mean parameterization
        model_var_type (str): Type of variance parameterization
        dynamic_threshold: Dynamic thresholding parameter
        clip_denoised (bool): Whether to clip denoised samples
        rescale_timesteps (bool): Whether to rescale timesteps
        num_samples (int): Number of samples to generate
        out_path (str): Output directory path
        timestep_respacing (str): Timestep respacing configuration
        
    Returns:
        GaussianDiffusion: Configured diffusion sampler
    """
    sampler_class = get_sampler(name=sampler)
    
    # Get beta schedule
    betas = get_beta_schedule(
        beta_schedule=noise_schedule,
        beta_start=beta_start,
        beta_end=beta_end,
        num_diffusion_timesteps=steps
    )
    
    if not timestep_respacing:
        timestep_respacing = [steps]
    
    # Create spaced timesteps
    use_timesteps = space_timesteps(steps, timestep_respacing)
    
    return sampler_class(
        model=model,
        use_timesteps=use_timesteps,
        betas=betas,
        model_mean_type=model_mean_type,
        model_var_type=model_var_type,
        dynamic_threshold=dynamic_threshold,
        clip_denoised=clip_denoised,
        rescale_timesteps=rescale_timesteps
    )


class GaussianDiffusion:
    """
    Main Gaussian Diffusion process implementation.
    
    This class implements the core diffusion process including training
    and sampling procedures for Gaussian diffusion models.
    """
    
    def __init__(self, betas, model_mean_type, model_var_type, dynamic_threshold,
                 clip_denoised, rescale_timesteps, model):
        """
        Initialize Gaussian Diffusion process.
        
        Args:
            betas: Beta schedule for diffusion process
            model_mean_type: Type of mean parameterization
            model_var_type: Type of variance parameterization
            dynamic_threshold: Dynamic thresholding parameter
            clip_denoised: Whether to clip denoised samples
            rescale_timesteps: Whether to rescale timesteps
            model: Diffusion model
        """
        # Use float64 for numerical accuracy
        betas = np.array(betas, dtype=np.float64)
        self.betas = betas
        assert self.betas.ndim == 1, "betas must be 1-D"
        assert (0 < self.betas).all() and (self.betas <= 1).all(), "betas must be in (0..1]"

        self.num_timesteps = int(self.betas.shape[0])
        self.rescale_timesteps = rescale_timesteps

        # Precompute diffusion parameters
        alphas = 1.0 - self.betas
        self.alphas_cumprod = np.cumprod(alphas, axis=0)
        self.alphas_cumprod_prev = np.append(1.0, self.alphas_cumprod[:-1])
        self.alphas_cumprod_next = np.append(self.alphas_cumprod[1:], 0.0)
        assert self.alphas_cumprod_prev.shape == (self.num_timesteps,)

        # Calculations for diffusion q(x_t | x_{t-1})
        self.sqrt_alphas_cumprod = np.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = np.sqrt(1.0 - self.alphas_cumprod)
        self.log_one_minus_alphas_cumprod = np.log(1.0 - self.alphas_cumprod)
        self.sqrt_recip_alphas_cumprod = np.sqrt(1.0 / self.alphas_cumprod)
        self.sqrt_recipm1_alphas_cumprod = np.sqrt(1.0 / self.alphas_cumprod - 1)

        # Calculations for posterior q(x_{t-1} | x_t, x_0)
        self.posterior_variance = (
            betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        )
        # Clip log variance since posterior variance is 0 at beginning
        self.posterior_log_variance_clipped = np.log(
            np.append(self.posterior_variance[1], self.posterior_variance[1:])
        )
        self.posterior_mean_coef1 = (
            betas * np.sqrt(self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        )
        self.posterior_mean_coef2 = (
            (1.0 - self.alphas_cumprod_prev) * np.sqrt(alphas) / (1.0 - self.alphas_cumprod)
        )

        # Initialize mean and variance processors
        self.mean_processor = get_mean_processor(
            model_mean_type,
            betas=betas,
            dynamic_threshold=dynamic_threshold,
            clip_denoised=clip_denoised
        )
        
        self.var_processor = get_var_processor(model_var_type, betas=betas)

    def noise_estimation_loss(self, model, x0, t, e, a_sqrt, a1_sqrt, keepdim=False):
        """
        Compute noise estimation loss with precomputed alpha values.
        
        Args:
            model: Diffusion model
            x0: Original clean data
            t: Diffusion timesteps
            e: Ground truth noise
            a_sqrt: Square root of alpha cumulative product
            a1_sqrt: Square root of (1 - alpha cumulative product)
            keepdim: Whether to keep dimensions
            
        Returns:
            torch.Tensor: Noise estimation loss
        """
        x = x0 * a_sqrt + e * a1_sqrt
        output = model(x, t.float())

        if keepdim:
            return (e - output).square().sum(dim=(1, 2, 3))
        else:
            return (e - output).square().sum(dim=(1, 2)).mean(dim=0)

    def class_estimation_loss(self, model, x0, t, y, e, a_sqrt, a1_sqrt, keepdim=False):
        """
        Compute class-conditional noise estimation loss.
        
        Args:
            model: Conditional diffusion model
            x0: Original clean data
            t: Diffusion timesteps
            y: Class labels or conditioning information
            e: Ground truth noise
            a_sqrt: Square root of alpha cumulative product
            a1_sqrt: Square root of (1 - alpha cumulative product)
            keepdim: Whether to keep dimensions
            
        Returns:
            torch.Tensor: Class-conditional loss
        """
        x = x0 * a_sqrt.view(-1, 1, 1, 1) + e * a1_sqrt.view(-1, 1, 1, 1)
        output = model(x, t.float(), y.float())

        if keepdim:
            return (e - output).square().sum(dim=(1, 2, 3))
        else:
            return (e - output).square().sum(dim=(1, 2, 3)).mean(dim=0)

    def train(self, model, logger, train_loader, optimizer, epochs, args):
        """
        Train the diffusion model.
        
        Args:
            model: Diffusion model to train
            logger: Logger instance for tracking progress
            train_loader: DataLoader for training data
            optimizer: Optimizer for model parameters
            epochs: Number of training epochs
            args: Additional training arguments
        """
        device = torch.device(args.device)
        start_epoch, step = 0, 0
        
        for epoch in range(start_epoch, epochs):
            data_start = time.time()
            data_time = 0

            progress_bar = tqdm(train_loader)
            for i, (x, y) in enumerate(progress_bar):
                batch_size = x.size(0)
                data_time += time.time() - data_start
                model.train()
                step += 1

                # Prepare data
                x = x.to(torch.float32).to(device).unsqueeze(1)
                y = y.to(torch.float32).to(device)
                
                # Sample noise and timesteps
                e = torch.randn_like(x)
                # Use antithetic sampling for timesteps
                t_half = torch.randint(low=0, high=self.num_timesteps, 
                                     size=(batch_size // 2 + 1,)).to(device)
                t = torch.cat([t_half, self.num_timesteps - t_half - 1], dim=0)[:batch_size]

                # Get alpha values for current timesteps
                a_sqrt = torch.from_numpy(self.sqrt_alphas_cumprod).to(device)
                a_sqrt = a_sqrt.index_select(0, t).float().view(-1, 1, 1)
                
                a1_sqrt = torch.from_numpy(self.sqrt_one_minus_alphas_cumprod).to(device)
                a1_sqrt = a1_sqrt.index_select(0, t).float().view(-1, 1, 1)
                
                # Compute loss
                loss = self.class_estimation_loss(model, x, t, y, e, a_sqrt, a1_sqrt)

                progress_bar.set_description(
                    f'Train Epoch: [{epoch}/{epochs}], Loss: {loss.item():.4f}'
                )

                # Optimization step
                optimizer.zero_grad()
                loss.backward()

                # Gradient clipping
                try:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                except Exception:
                    pass
                optimizer.step()

                data_start = time.time()
        
        # Save final model checkpoint
        states = [
            model.state_dict(),
            optimizer.state_dict(),
            epoch,
            step,
        ]
        torch.save(states, os.path.join("results", "ckpt.pth"))

    def q_mean_variance(self, x_start, t):
        """
        Get the distribution q(x_t | x_0).
        
        Args:
            x_start: Noiseless input tensor
            t: Number of diffusion steps (minus 1)
            
        Returns:
            tuple: (mean, variance, log_variance) of x_start's shape
        """
        mean = extract_and_expand(self.sqrt_alphas_cumprod, t, x_start) * x_start
        variance = extract_and_expand(1.0 - self.alphas_cumprod, t, x_start)
        log_variance = extract_and_expand(self.log_one_minus_alphas_cumprod, t, x_start)

        return mean, variance, log_variance

    def q_sample(self, x_start, t, noise=None):
        """
        Diffuse data for given number of diffusion steps.
        
        Args:
            x_start: Initial data batch
            t: Number of diffusion steps (minus 1)
            noise: Optional specified noise tensor
            
        Returns:
            torch.Tensor: Noisy version of x_start
        """
        if noise is None:
            noise = torch.randn_like(x_start)
        assert noise.shape == x_start.shape
        
        coef1 = extract_and_expand(self.sqrt_alphas_cumprod, t, x_start)
        coef2 = extract_and_expand(self.sqrt_one_minus_alphas_cumprod, t, x_start)

        return coef1 * x_start + coef2 * noise

    def q_posterior_mean_variance(self, x_start, x_t, t):
        """
        Compute mean and variance of diffusion posterior q(x_{t-1} | x_t, x_0).
        
        Args:
            x_start: Original data
            x_t: Data at timestep t
            t: Current timestep
            
        Returns:
            tuple: (posterior_mean, posterior_variance, posterior_log_variance_clipped)
        """
        assert x_start.shape == x_t.shape
        coef1 = extract_and_expand(self.posterior_mean_coef1, t, x_start)
        coef2 = extract_and_expand(self.posterior_mean_coef2, t, x_t)
        posterior_mean = coef1 * x_start + coef2 * x_t
        posterior_variance = extract_and_expand(self.posterior_variance, t, x_t)
        posterior_log_variance_clipped = extract_and_expand(self.posterior_log_variance_clipped, t, x_t)

        assert (
            posterior_mean.shape[0] == posterior_variance.shape[0] ==
            posterior_log_variance_clipped.shape[0] == x_start.shape[0]
        )
        return posterior_mean, posterior_variance, posterior_log_variance_clipped

    def p_sample_loop(self, model, x_start, measurement, guidance, record, save_root):
        """
        Sampling loop for generating samples from noise.
        
        Args:
            model: Diffusion model
            x_start: Starting noise
            measurement: Measurement for conditioning (if applicable)
            guidance: Guidance information
            record: Whether to record sampling process
            save_root: Root directory for saving samples
            
        Returns:
            torch.Tensor: Generated samples
        """
        img = x_start
        device = x_start.device

        progress_bar = tqdm(list(range(self.num_timesteps))[::-1])
        for idx in progress_bar:
            time_tensor = torch.tensor([idx] * img.shape[0], device=device)
            
            img = img.requires_grad_()
            out = self.p_sample(x=img, t=time_tensor, model=model)

            # Apply conditioning if needed
            # (Conditioning code would go here)
            
            img = out['sample']
            distance = torch.tensor(0)  # Placeholder for distance metric

            img = img.detach_()

        return img
        
    def p_sample(self, model, x, t):
        """Sample from the model at given timestep - to be implemented by subclasses."""
        raise NotImplementedError

    def p_mean_variance(self, model, x, t):
        """
        Compute mean and variance for reverse process p(x_{t-1} | x_t).
        
        Args:
            model: Diffusion model
            x: Current data
            t: Current timestep
            
        Returns:
            dict: Dictionary containing mean, variance, log_variance, and predicted x_start
        """
        # Prepare conditioning information
        y = torch.tensor([0.95]).repeat(x.shape[0], 1, 1)
        
        # Get model output
        model_output = model(x, self._scale_timesteps(t), classes=y)

        # Handle models that output both mean and variance
        if model_output.shape[1] == 2 * x.shape[1]:
            model_output, model_var_values = torch.split(model_output, x.shape[1], dim=1)
        else:
            model_var_values = model_output

        # Process mean and variance
        model_mean, pred_xstart = self.mean_processor.get_mean_and_xstart(x, t, model_output)
        model_variance, model_log_variance = self.var_processor.get_variance(model_var_values, t)

        assert model_mean.shape == model_log_variance.shape == pred_xstart.shape == x.shape

        return {
            'mean': model_mean,
            'variance': model_variance,
            'log_variance': model_log_variance,
            'pred_xstart': pred_xstart
        }
    
    def _scale_timesteps(self, t):
        """Scale timesteps for model input if required."""
        if self.rescale_timesteps:
            return t.float() * (1000.0 / self.num_timesteps)
        return t


def space_timesteps(num_timesteps, section_counts):
    """
    Create a list of timesteps from equally-sized portions of the original process.
    
    Args:
        num_timesteps: Number of diffusion steps in original process
        section_counts: List of step counts per section or "ddimN" format
        
    Returns:
        set: Set of diffusion steps to use
    """
    if isinstance(section_counts, str):
        if section_counts.startswith("ddim"):
            desired_count = int(section_counts[len("ddim"):])
            for i in range(1, num_timesteps):
                if len(range(0, num_timesteps, i)) == desired_count:
                    return set(range(0, num_timesteps, i))
            raise ValueError(
                f"cannot create exactly {num_timesteps} steps with an integer stride"
            )
        section_counts = [int(x) for x in section_counts.split(",")]
    elif isinstance(section_counts, int):
        section_counts = [section_counts]
    
    size_per = num_timesteps // len(section_counts)
    extra = num_timesteps % len(section_counts)
    start_idx = 0
    all_steps = []
    
    for i, section_count in enumerate(section_counts):
        size = size_per + (1 if i < extra else 0)
        if size < section_count:
            raise ValueError(
                f"cannot divide section of {size} steps into {section_count}"
            )
        if section_count <= 1:
            frac_stride = 1
        else:
            frac_stride = (size - 1) / (section_count - 1)
        
        cur_idx = 0.0
        taken_steps = []
        for _ in range(section_count):
            taken_steps.append(start_idx + round(cur_idx))
            cur_idx += frac_stride
        all_steps += taken_steps
        start_idx += size
        
    return set(all_steps)


class SpacedDiffusion(GaussianDiffusion):
    """
    Diffusion process that can skip steps in a base diffusion process.
    
    This allows for faster sampling by using fewer timesteps while
    maintaining the distributional properties.
    """
    
    def __init__(self, use_timesteps, **kwargs):
        """
        Initialize spaced diffusion process.
        
        Args:
            use_timesteps: Collection of timesteps from original process to retain
            **kwargs: Arguments for base diffusion process
        """
        self.use_timesteps = set(use_timesteps)
        self.timestep_map = []
        self.original_num_steps = len(kwargs["betas"])

        # Create base diffusion to extract parameters
        base_diffusion = GaussianDiffusion(**kwargs)
        last_alpha_cumprod = 1.0
        new_betas = []
        
        # Compute new beta schedule for spaced diffusion
        for i, alpha_cumprod in enumerate(base_diffusion.alphas_cumprod):
            if i in self.use_timesteps:
                new_betas.append(1 - alpha_cumprod / last_alpha_cumprod)
                last_alpha_cumprod = alpha_cumprod
                self.timestep_map.append(i)
                
        kwargs["betas"] = np.array(new_betas)
        super().__init__(**kwargs)

    def p_mean_variance(self, model, *args, **kwargs):
        """Wrap model for spaced timesteps."""
        return super().p_mean_variance(self._wrap_model(model), *args, **kwargs)

    def training_losses(self, model, *args, **kwargs):
        """Wrap model for spaced timesteps during training."""
        return super().training_losses(self._wrap_model(model), *args, **kwargs)

    def condition_mean(self, cond_fn, *args, **kwargs):
        """Wrap conditioning function for spaced timesteps."""
        return super().condition_mean(self._wrap_model(cond_fn), *args, **kwargs)

    def condition_score(self, cond_fn, *args, **kwargs):
        """Wrap conditioning function for spaced timesteps."""
        return super().condition_score(self._wrap_model(cond_fn), *args, **kwargs)

    def _wrap_model(self, model):
        """Wrap model to handle spaced timesteps."""
        if isinstance(model, _WrappedModel):
            return model
        return _WrappedModel(
            model, self.timestep_map, self.rescale_timesteps, self.original_num_steps
        )

    def _scale_timesteps(self, t):
        """Scaling is done by the wrapped model."""
        return t


class _WrappedModel:
    """Wrapper class to handle timestep mapping for spaced diffusion."""
    
    def __init__(self, model, timestep_map, rescale_timesteps, original_num_steps):
        self.model = model
        self.timestep_map = timestep_map
        self.rescale_timesteps = rescale_timesteps
        self.original_num_steps = original_num_steps

    def __call__(self, x, ts, **kwargs):
        """Map input timesteps to original diffusion process timesteps."""
        map_tensor = torch.tensor(self.timestep_map, device=ts.device, dtype=ts.dtype)
        new_ts = map_tensor[ts]
        if self.rescale_timesteps:
            new_ts = new_ts.float() * (1000.0 / self.original_num_steps)
        return self.model(x, new_ts, **kwargs)


@register_sampler(name='ddpm')
class DDPM(SpacedDiffusion):
    """Denoising Diffusion Probabilistic Models (DDPM) sampler."""
    
    def p_sample(self, model, x, t):
        """
        Sample from reverse process using DDPM algorithm.
        
        Args:
            model: Diffusion model
            x: Current data
            t: Current timestep
            
        Returns:
            dict: Sample and predicted x_start
        """
        out = self.p_mean_variance(model, x, t)
        sample = out['mean']

        # Add noise if not at final timestep
        if t[0] != 0:  # no noise when t == 0
            noise = torch.randn_like(x)
            sample += torch.exp(0.5 * out['log_variance']) * noise

        return {'sample': sample, 'pred_xstart': out['pred_xstart']}


@register_sampler(name='ddim')
class DDIM(SpacedDiffusion):
    """Denoising Diffusion Implicit Models (DDIM) sampler."""
    
    def p_sample(self, model, x, t, eta=1):
        """
        Sample from reverse process using DDIM algorithm.
        
        Args:
            model: Diffusion model
            x: Current data
            t: Current timestep
            eta: Controls stochasticity (0=DDIM, 1=DDPM)
            
        Returns:
            dict: Sample and predicted x_start
        """
        out = self.p_mean_variance(model, x, t)
        eps = self.predict_eps_from_x_start(x, t, out['pred_xstart'])
        
        # Compute DDIM parameters
        alpha_bar = extract_and_expand(self.alphas_cumprod, t, x)
        alpha_bar_prev = extract_and_expand(self.alphas_cumprod_prev, t, x)
        sigma = (
            eta * torch.sqrt((1 - alpha_bar_prev) / (1 - alpha_bar)) *
            torch.sqrt(1 - alpha_bar / alpha_bar_prev)
        )
        
        # DDIM sampling equation
        noise = torch.randn_like(x)
        mean_pred = (
            out["pred_xstart"] * torch.sqrt(alpha_bar_prev) +
            torch.sqrt(1 - alpha_bar_prev - sigma ** 2) * eps
        )
        sample = mean_pred
        
        # Add noise if not at final timestep
        if t[0] != 0:
            sample += sigma * noise

        # Apply guidance (placeholder - actual guidance would depend on specific application)
        # This section contains application-specific guidance logic
        # For a general implementation, this would be configurable
        
        return {"sample": sample, "pred_xstart": out["pred_xstart"]}

    def predict_eps_from_x_start(self, x_t, t, pred_xstart):
        """
        Predict epsilon from x_start prediction.
        
        Args:
            x_t: Noisy data at timestep t
            t: Current timestep
            pred_xstart: Predicted x_start
            
        Returns:
            torch.Tensor: Predicted noise
        """
        coef1 = extract_and_expand(self.sqrt_recip_alphas_cumprod, t, x_t)
        coef2 = extract_and_expand(self.sqrt_recipm1_alphas_cumprod, t, x_t)
        return (coef1 * x_t - pred_xstart) / coef2


# =================
# Helper functions
# =================

def get_beta_schedule(beta_schedule="linear", *, beta_start=0.0001, beta_end=0.02, 
                     num_diffusion_timesteps=1000):
    """
    Get beta schedule for diffusion process.
    
    Args:
        beta_schedule: Type of schedule ('linear', 'cosine', 'quad', etc.)
        beta_start: Starting beta value
        beta_end: Ending beta value
        num_diffusion_timesteps: Number of diffusion timesteps
        
    Returns:
        np.ndarray: Beta schedule array
    """
    def sigmoid(x):
        return 1 / (np.exp(-x) + 1)

    if beta_schedule == "quad":
        betas = (
            np.linspace(
                beta_start ** 0.5,
                beta_end ** 0.5,
                num_diffusion_timesteps,
                dtype=np.float64,
            ) ** 2
        )
    elif beta_schedule == "linear":
        betas = np.linspace(
            beta_start, beta_end, num_diffusion_timesteps, dtype=np.float64
        )
    elif beta_schedule == "cosine":
        return betas_for_alpha_bar(
            num_diffusion_timesteps,
            lambda t: math.cos((t + 0.008) / 1.008 * math.pi / 2) ** 2,
        )
    elif beta_schedule == "const":
        betas = beta_end * np.ones(num_diffusion_timesteps, dtype=np.float64)
    elif beta_schedule == "jsd":  # 1/T, 1/(T-1), 1/(T-2), ..., 1
        betas = 1.0 / np.linspace(
            num_diffusion_timesteps, 1, num_diffusion_timesteps, dtype=np.float64
        )
    elif beta_schedule == "sigmoid":
        betas = np.linspace(-6, 6, num_diffusion_timesteps)
        betas = sigmoid(betas) * (beta_end - beta_start) + beta_start
    else:
        raise NotImplementedError(f"Beta schedule {beta_schedule} not implemented")
        
    assert betas.shape == (num_diffusion_timesteps,)
    return betas


def get_named_beta_schedule(schedule_name, num_diffusion_timesteps):
    """
    Get a pre-defined beta schedule by name.
    
    Args:
        schedule_name: Name of the schedule ('linear' or 'cosine')
        num_diffusion_timesteps: Number of diffusion timesteps
        
    Returns:
        np.ndarray: Beta schedule array
    """
    if schedule_name == "linear":
        # Linear schedule from Ho et al, extended to work for any number of diffusion steps
        scale = 1000 / num_diffusion_timesteps
        beta_start = scale * 0.0001
        beta_end = scale * 0.02
        return np.linspace(
            beta_start, beta_end, num_diffusion_timesteps, dtype=np.float64
        )
    elif schedule_name == "cosine":
        return betas_for_alpha_bar(
            num_diffusion_timesteps,
            lambda t: math.cos((t + 0.008) / 1.008 * math.pi / 2) ** 2,
        )
    else:
        raise NotImplementedError(f"unknown beta schedule: {schedule_name}")


def betas_for_alpha_bar(num_diffusion_timesteps, alpha_bar, max_beta=0.999):
    """
    Create beta schedule that discretizes the given alpha_bar function.
    
    Args:
        num_diffusion_timesteps: Number of betas to produce
        alpha_bar: Function that defines cumulative product of (1-beta) over time
        max_beta: Maximum beta value to prevent singularities
        
    Returns:
        np.ndarray: Beta schedule array
    """
    betas = []
    for i in range(num_diffusion_timesteps):
        t1 = i / num_diffusion_timesteps
        t2 = (i + 1) / num_diffusion_timesteps
        betas.append(min(1 - alpha_bar(t2) / alpha_bar(t1), max_beta))
    return np.array(betas)


def extract_and_expand(array, time, target):
    """
    Extract values from array for given timesteps and expand to target shape.
    
    Args:
        array: Source array (numpy or tensor)
        time: Timestep indices
        target: Target tensor for shape reference
        
    Returns:
        torch.Tensor: Expanded tensor
    """
    if isinstance(array, np.ndarray):
        array = torch.from_numpy(array)
    array = array.to(target.device)[time].float()
    while array.ndim < target.ndim:
        array = array.unsqueeze(-1)
    return array.expand_as(target)


def expand_as(array, target):
    """
    Expand array to match target shape.
    
    Args:
        array: Source array
        target: Target tensor for shape reference
        
    Returns:
        torch.Tensor: Expanded tensor
    """
    if isinstance(array, np.ndarray):
        array = torch.from_numpy(array)
    elif isinstance(array, np.float):
        array = torch.tensor([array])
   
    while array.ndim < target.ndim:
        array = array.unsqueeze(-1)

    return array.expand_as(target).to(target.device)


def _extract_into_tensor(arr, timesteps, broadcast_shape):
    """
    Extract values from 1-D array for batch of indices and broadcast to shape.
    
    Args:
        arr: 1-D numpy array
        timesteps: Tensor of indices to extract
        broadcast_shape: Target broadcast shape
        
    Returns:
        torch.Tensor: Extracted and broadcasted tensor
    """
    res = torch.from_numpy(arr).to(device=timesteps.device)[timesteps].float()
    while len(res.shape) < len(broadcast_shape):
        res = res[..., None]
    return res.expand(broadcast_shape)