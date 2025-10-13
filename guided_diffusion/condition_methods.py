"""
Conditioning Methods for Guided Diffusion Models.

This module provides various conditioning methods for guided diffusion processes,
including projection-based methods and gradient-based conditioning techniques.
"""

from abc import ABC, abstractmethod
import torch


# Registry for conditioning methods
__CONDITIONING_METHOD__ = {}


def register_conditioning_method(name: str):
    """
    Decorator to register a conditioning method class.
    
    Args:
        name (str): Name of the conditioning method
        
    Returns:
        function: Decorator function
    """
    def wrapper(cls):
        if name in __CONDITIONING_METHOD__:
            raise NameError(f"Name {name} is already registered!")
        __CONDITIONING_METHOD__[name] = cls
        return cls
    return wrapper


def get_conditioning_method(name: str, operator, noiser, **kwargs):
    """
    Retrieve and instantiate a conditioning method by name.
    
    Args:
        name (str): Name of the conditioning method
        operator: Forward operator for the conditioning
        noiser: Noise model for the measurement
        **kwargs: Additional arguments for the conditioning method
        
    Returns:
        ConditioningMethod: Instantiated conditioning method
        
    Raises:
        NameError: If the conditioning method name is not defined
    """
    if name not in __CONDITIONING_METHOD__:
        raise NameError(f"Name {name} is not defined!")
    return __CONDITIONING_METHOD__[name](operator=operator, noiser=noiser, **kwargs)


class ConditioningMethod(ABC):
    """
    Abstract base class for conditioning methods in diffusion models.
    
    This class defines the interface for various conditioning techniques
    that can be applied during the diffusion sampling process.
    """
    
    def __init__(self, operator, noiser, **kwargs):
        """
        Initialize the conditioning method.
        
        Args:
            operator: Forward operator that defines the measurement process
            noiser: Noise model for the measurements
            **kwargs: Additional configuration parameters
        """
        self.operator = operator
        self.noiser = noiser
    
    def project(self, data, noisy_measurement, **kwargs):
        """
        Project data onto the measurement constraint.
        
        Args:
            data: Input data to be projected
            noisy_measurement: Noisy measurement data
            **kwargs: Additional projection parameters
            
        Returns:
            torch.Tensor: Projected data
        """
        return self.operator.project(data=data, measurement=noisy_measurement, **kwargs)
    
    def grad_and_value(self, x_prev, x_0_hat, measurement, **kwargs):
        """
        Compute gradient and value of the data fidelity term.
        
        Args:
            x_prev: Previous state in the diffusion process
            x_0_hat: Estimated clean data at current step
            measurement: Ground truth measurement
            **kwargs: Additional parameters
            
        Returns:
            tuple: (gradient, norm_value) of the data fidelity term
            
        Raises:
            NotImplementedError: For unsupported noise models
        """
        if self.noiser.__name__ == 'gaussian':
            # Compute data fidelity for Gaussian noise
            # Note: The original computation is commented out, using placeholder
            difference = measurement - self.operator.forward(x_0_hat, **kwargs)
            norm = torch.linalg.norm(difference)
            
            # Alternative formulation (commented out in original)
            # x = x_0_hat.view(-1).double()
            # (A, b) = measurement
            # A = A.double()
            # b = b.view(-1).double()
            # norm = x @ A @ x / 2 + b @ x

            # Compute gradient through autograd
            norm_grad = torch.autograd.grad(outputs=norm, inputs=x_prev)[0]
        
        elif self.noiser.__name__ == 'poisson':
            # Compute data fidelity for Poisson noise
            Ax = self.operator.forward(x_0_hat, **kwargs)
            difference = measurement - Ax
            norm = torch.linalg.norm(difference) / measurement.abs()
            norm = norm.mean()
            norm_grad = torch.autograd.grad(outputs=norm, inputs=x_prev)[0]

        else:
            raise NotImplementedError(f"Noise model {self.noiser.__name__} not implemented")
             
        return norm_grad, norm
   
    @abstractmethod
    def conditioning(self, x_t, measurement, noisy_measurement=None, **kwargs):
        """
        Apply conditioning to the current state.
        
        Args:
            x_t: Current state in diffusion process
            measurement: Ground truth measurement
            noisy_measurement: Noisy measurement (if different from ground truth)
            **kwargs: Additional conditioning parameters
            
        Returns:
            torch.Tensor: Conditioned state
        """
        pass


@register_conditioning_method(name='vanilla')
class Identity(ConditioningMethod):
    """
    Identity conditioning - passes input without modification.
    
    This method serves as a baseline that applies no conditioning,
    useful for ablation studies and comparisons.
    """
    
    def conditioning(self, x_t, measurement=None, noisy_measurement=None, **kwargs):
        """
        Apply identity conditioning (no operation).
        
        Args:
            x_t: Current state in diffusion process
            measurement: Ground truth measurement (unused)
            noisy_measurement: Noisy measurement (unused)
            **kwargs: Additional parameters (unused)
            
        Returns:
            torch.Tensor: Unmodified input state
        """
        return x_t


@register_conditioning_method(name='projection')
class Projection(ConditioningMethod):
    """
    Projection-based conditioning method.
    
    This method projects the current state onto the measurement
    constraint at each step of the diffusion process.
    """
    
    def conditioning(self, x_t, measurement=None, noisy_measurement=None, **kwargs):
        """
        Apply projection conditioning.
        
        Args:
            x_t: Current state in diffusion process
            measurement: Ground truth measurement (unused)
            noisy_measurement: Noisy measurement for projection
            **kwargs: Additional projection parameters
            
        Returns:
            torch.Tensor: Projected state
        """
        x_t = self.project(data=x_t, noisy_measurement=noisy_measurement, **kwargs)
        return x_t


@register_conditioning_method(name='mcg')
class ManifoldConstraintGradient(ConditioningMethod):
    """
    Manifold Constraint Gradient conditioning method.
    
    This method combines gradient-based conditioning with projection
    to enforce both data fidelity and manifold constraints.
    """
    
    def __init__(self, operator, noiser, **kwargs):
        """
        Initialize MCG conditioning.
        
        Args:
            operator: Forward operator
            noiser: Noise model
            **kwargs: Additional parameters including 'scale' for gradient step size
        """
        super().__init__(operator, noiser)
        self.scale = kwargs.get('scale', 1.0)
        
    def conditioning(self, x_prev, x_t, x_0_hat, measurement, noisy_measurement, **kwargs):
        """
        Apply manifold constraint gradient conditioning.
        
        Args:
            x_prev: Previous state in diffusion process
            x_t: Current state to be conditioned
            x_0_hat: Estimated clean data
            measurement: Ground truth measurement
            noisy_measurement: Noisy measurement for projection
            **kwargs: Additional conditioning parameters
            
        Returns:
            tuple: (conditioned_state, norm_value)
        """
        # Compute gradient of data fidelity term
        norm_grad, norm = self.grad_and_value(
            x_prev=x_prev, 
            x_0_hat=x_0_hat, 
            measurement=measurement, 
            **kwargs
        )
        
        # Apply gradient step
        x_t -= norm_grad * self.scale
        
        # Apply projection to measurement constraint
        x_t = self.project(data=x_t, noisy_measurement=noisy_measurement, **kwargs)
        
        return x_t, norm


@register_conditioning_method(name='ps')
class PosteriorSampling(ConditioningMethod):
    """
    Posterior Sampling conditioning method.
    
    This method implements a form of posterior sampling for
    conditioning diffusion models on measurements.
    """
    
    def __init__(self, operator, noiser, **kwargs):
        """
        Initialize Posterior Sampling conditioning.
        
        Args:
            operator: Forward operator
            noiser: Noise model
            **kwargs: Additional parameters including 'scale' for step size
        """
        super().__init__(operator, noiser)
        self.scale = kwargs.get('scale', 1.0)
        
    def conditioning(self, x_prev, x_t, x_0_hat, measurement, noisy_measurement=None, **kwargs):
        """
        Apply posterior sampling conditioning.
        
        Note: This implementation currently applies minimal conditioning
        and serves as a placeholder for more sophisticated posterior sampling.
        
        Args:
            x_prev: Previous state in diffusion process
            x_t: Current state to be conditioned
            x_0_hat: Estimated clean data
            measurement: Ground truth measurement
            noisy_measurement: Noisy measurement (unused)
            **kwargs: Additional conditioning parameters
            
        Returns:
            tuple: (conditioned_state, norm_value)
        """
        # Placeholder implementation - minimal conditioning applied
        # Original implementation had commented gradient steps
        
        # Example of gradient-based conditioning (commented in original):
        # norm_grad, norm = self.grad_and_value(
        #     x_prev=x_prev, x_0_hat=x_0_hat, measurement=measurement, **kwargs
        # )
        # x_t -= norm_grad * self.scale
        # x_t -= norm_grad * self.scale / torch.linalg.norm(norm_grad)
        
        # Current implementation: minimal modification
        x_t -= x_prev * 0  # No effective change
        
        norm = torch.tensor(0.0)  # Placeholder norm value
        return x_t, norm


@register_conditioning_method(name='ps+')
class PosteriorSamplingPlus(ConditioningMethod):
    """
    Enhanced Posterior Sampling with multiple noise samples.
    
    This method improves upon basic posterior sampling by using
    multiple noisy estimates of x_0_hat to compute a more robust gradient.
    """
    
    def __init__(self, operator, noiser, **kwargs):
        """
        Initialize Enhanced Posterior Sampling.
        
        Args:
            operator: Forward operator
            noiser: Noise model
            **kwargs: Additional parameters including:
                     - num_sampling: Number of noise samples to use
                     - scale: Step size for gradient update
        """
        super().__init__(operator, noiser)
        self.num_sampling = kwargs.get('num_sampling', 5)
        self.scale = kwargs.get('scale', 1.0)

    def conditioning(self, x_prev, x_t, x_0_hat, measurement, noisy_measurement=None, **kwargs):
        """
        Apply enhanced posterior sampling with multiple noise samples.
        
        Args:
            x_prev: Previous state in diffusion process
            x_t: Current state to be conditioned
            x_0_hat: Estimated clean data
            measurement: Ground truth measurement
            noisy_measurement: Noisy measurement (unused)
            **kwargs: Additional conditioning parameters
            
        Returns:
            tuple: (conditioned_state, norm_value)
        """
        norm = 0.0
        
        # Average over multiple noisy estimates of x_0_hat
        for _ in range(self.num_sampling):
            # Add noise to the clean estimate
            x_0_hat_noise = x_0_hat + 0.05 * torch.randn_like(x_0_hat)
            
            # Compute data fidelity
            difference = measurement - self.operator.forward(x_0_hat_noise)
            norm += torch.linalg.norm(difference) / self.num_sampling
        
        # Compute gradient of averaged norm
        norm_grad = torch.autograd.grad(outputs=norm, inputs=x_prev)[0]
        
        # Apply gradient step
        x_t -= norm_grad * self.scale
        
        return x_t, norm