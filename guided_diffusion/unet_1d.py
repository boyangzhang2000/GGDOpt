"""
1D UNet Architecture for Diffusion Models.

This module implements a 1D UNet architecture with residual blocks, attention mechanisms,
and conditioning support for time and class embeddings in diffusion models.
"""

import math
from functools import partial

import torch
from torch import nn, einsum
import torch.nn.functional as F

from einops import rearrange, reduce


# Helper functions
def exists(x):
    """Check if tensor exists (is not None)."""
    return x is not None


class Residual(nn.Module):
    """
    Residual connection wrapper.
    
    Applies a function and adds the input (residual connection).
    """
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x, *args, **kwargs):
        """Forward pass with residual connection."""
        return self.fn(x, *args, **kwargs) + x


def Upsample(dim, dim_out):
    """
    Upsampling block with nearest neighbor interpolation and convolution.
    
    Args:
        dim: Input dimension
        dim_out: Output dimension
        
    Returns:
        nn.Sequential: Upsampling module
    """
    return nn.Sequential(
        nn.Upsample(scale_factor=2, mode='nearest'),
        nn.Conv1d(dim, dim_out, 3, padding=1)
    )


def Downsample(dim, dim_out):
    """
    Downsampling block using strided convolution.
    
    Args:
        dim: Input dimension
        dim_out: Output dimension
        
    Returns:
        nn.Conv1d: Downsampling convolution
    """
    return nn.Conv1d(dim, dim_out, 4, 2, 1)


class WeightStandardizedConv1d(nn.Conv1d):
    """
    Weight Standardized Convolution for 1D data.
    
    Reference: https://arxiv.org/abs/1903.10520
    Weight standardization works synergistically with group normalization.
    """
    def forward(self, x):
        """
        Forward pass with weight standardization.
        
        Args:
            x: Input tensor
            
        Returns:
            torch.Tensor: Output of standardized convolution
        """
        eps = 1e-5 if x.dtype == torch.float32 else 1e-3

        weight = self.weight
        # Compute mean and variance per output channel
        mean = reduce(weight, 'o ... -> o 1 1', 'mean')
        var = reduce(weight, 'o ... -> o 1 1', partial(torch.var, unbiased=False))
        # Standardize weights
        normalized_weight = (weight - mean) * (var + eps).rsqrt()

        return F.conv1d(
            x, normalized_weight, self.bias, self.stride, 
            self.padding, self.dilation, self.groups
        )


class LayerNorm(nn.Module):
    """
    Layer Normalization for 1D convolutional features.
    
    Normalizes across the channel dimension with learnable scaling.
    """
    def __init__(self, dim):
        super().__init__()
        self.g = nn.Parameter(torch.ones(1, dim, 1))  # Learnable scale parameter

    def forward(self, x):
        """
        Apply layer normalization.
        
        Args:
            x: Input tensor of shape (batch, channels, length)
            
        Returns:
            torch.Tensor: Normalized tensor
        """
        eps = 1e-5 if x.dtype == torch.float32 else 1e-3
        var = torch.var(x, dim=1, unbiased=False, keepdim=True)
        mean = torch.mean(x, dim=1, keepdim=True)
        return (x - mean) * (var + eps).rsqrt() * self.g


class PreNorm(nn.Module):
    """
    Pre-normalization wrapper.
    
    Applies normalization before the given function.
    """
    def __init__(self, dim, fn):
        super().__init__()
        self.fn = fn
        self.norm = LayerNorm(dim)

    def forward(self, x):
        """Apply normalization then the function."""
        x = self.norm(x)
        return self.fn(x)


class SinusoidalPosEmb(nn.Module):
    """
    Sinusoidal Positional Embedding.
    
    Generates sinusoidal embeddings for continuous values (e.g., timesteps).
    """
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        """
        Generate sinusoidal embeddings.
        
        Args:
            x: Input tensor of shape (batch,) containing positions
            
        Returns:
            torch.Tensor: Sinusoidal embeddings of shape (batch, dim)
        """
        device = x.device
        half_dim = self.dim // 2
        # Compute frequency factors
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        # Compute embeddings
        emb = x.view(-1)[:, None] * emb[None, :]
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)

        return emb


class Block(nn.Module):
    """
    Basic building block with convolution, normalization, and activation.
    
    Supports conditional scaling and shifting via FiLM.
    """
    def __init__(self, dim, dim_out, groups=8):
        super().__init__()
        self.proj = WeightStandardizedConv1d(dim, dim_out, 3, padding=1)
        self.norm = nn.GroupNorm(groups, dim_out)
        self.act = nn.SiLU()  # Swish activation

    def forward(self, x, scale_shift=None):
        """
        Forward pass with optional conditional scaling and shifting.
        
        Args:
            x: Input tensor
            scale_shift: Tuple of (scale, shift) tensors for conditional modulation
            
        Returns:
            torch.Tensor: Output tensor
        """
        x = self.proj(x)
        x = self.norm(x)
        
        # Apply conditional scaling and shifting if provided
        if exists(scale_shift):
            scale, shift = scale_shift
            x = x * (scale + 1) + shift
            
        x = self.act(x)
        return x


class ResnetBlock(nn.Module):
    """
    Residual block with time and class conditioning.
    
    Incorporates conditioning information via FiLM modulation.
    """
    def __init__(self, dim, dim_out, *, time_emb_dim=None, classes_emb_dim=None, groups=8):
        super().__init__()
        
        # MLP for processing conditioning embeddings
        if not exists(time_emb_dim) and not exists(classes_emb_dim):
            self.mlp = None
        else:
            time_emb_dim = time_emb_dim if exists(time_emb_dim) else 0
            classes_emb_dim = classes_emb_dim if exists(classes_emb_dim) else 0
            self.mlp = nn.Sequential(
                nn.SiLU(),
                nn.Linear(
                    int(time_emb_dim) + int(classes_emb_dim), 
                    dim_out * 2  # Output scale and shift
                )
            )

        self.block1 = Block(dim, dim_out, groups=groups)
        self.block2 = Block(dim_out, dim_out, groups=groups)
        # Residual connection with 1x1 conv if dimensions change
        self.res_conv = nn.Conv1d(dim, dim_out, 1) if dim != dim_out else nn.Identity()

    def forward(self, x, time_emb=None, class_emb=None):
        """
        Forward pass with optional time and class conditioning.
        
        Args:
            x: Input tensor
            time_emb: Time embedding
            class_emb: Class embedding
            
        Returns:
            torch.Tensor: Output tensor
        """
        scale_shift = None
        
        # Process conditioning embeddings if available
        if exists(self.mlp) and (exists(time_emb) or exists(class_emb)):
            cond_emb = tuple(filter(exists, (time_emb, class_emb)))
            cond_emb = torch.cat(cond_emb, dim=-1)
            cond_emb = self.mlp(cond_emb)
            # Reshape for broadcasting across spatial dimensions
            cond_emb = rearrange(cond_emb, 'b c -> b c 1')
            # Split into scale and shift components
            scale_shift = cond_emb.chunk(2, dim=1)

        # First block with conditioning
        h = self.block1(x, scale_shift=scale_shift)
        # Second block without additional conditioning
        h = self.block2(h)

        return h + self.res_conv(x)


class LinearAttention(nn.Module):
    """
    Linear Attention mechanism for computational efficiency.
    
    Uses softmax normalization and linear complexity operations.
    """
    def __init__(self, dim, heads=4, dim_head=32):
        super().__init__()
        self.scale = dim_head ** -0.5
        self.heads = heads
        hidden_dim = dim_head * heads
        
        self.to_qkv = nn.Conv1d(dim, hidden_dim * 3, 1, bias=False)
        self.to_out = nn.Sequential(
            nn.Conv1d(hidden_dim, dim, 1),
            LayerNorm(dim)
        )

    def forward(self, x):
        """
        Apply linear attention.
        
        Args:
            x: Input tensor of shape (batch, channels, length)
            
        Returns:
            torch.Tensor: Output tensor
        """
        b, c, n = x.shape
        
        # Compute queries, keys, values
        qkv = self.to_qkv(x).chunk(3, dim=1)
        q, k, v = map(lambda t: rearrange(t, 'b (h c) n -> b h c n', h=self.heads), qkv)

        # Apply softmax normalization
        q = q.softmax(dim=-2)
        k = k.softmax(dim=-1)
        q = q * self.scale

        # Compute context
        context = torch.einsum('b h d n, b h e n -> b h d e', k, v)
        out = torch.einsum('b h d e, b h d n -> b h e n', context, q)
        out = rearrange(out, 'b h c n -> b (h c) n', h=self.heads)
        
        return self.to_out(out)


class Attention(nn.Module):
    """
    Standard multi-head self-attention mechanism.
    """
    def __init__(self, dim, heads=4, dim_head=32):
        super().__init__()
        self.scale = dim_head ** -0.5
        self.heads = heads
        hidden_dim = dim_head * heads

        self.to_qkv = nn.Conv1d(dim, hidden_dim * 3, 1, bias=False)
        self.to_out = nn.Conv1d(hidden_dim, dim, 1)

    def forward(self, x):
        """
        Apply standard self-attention.
        
        Args:
            x: Input tensor of shape (batch, channels, length)
            
        Returns:
            torch.Tensor: Output tensor
        """
        b, c, n = x.shape
        
        # Compute queries, keys, values
        qkv = self.to_qkv(x).chunk(3, dim=1)
        q, k, v = map(lambda t: rearrange(t, 'b (h c) n -> b h c n', h=self.heads), qkv)

        q = q * self.scale

        # Compute attention scores
        sim = einsum('b h d i, b h d j -> b h i j', q, k)
        attn = sim.softmax(dim=-1)
        
        # Apply attention to values
        out = einsum('b h i j, b h d j -> b h i d', attn, v)
        out = rearrange(out, 'b h n d -> b (h d) n')
        
        return self.to_out(out)


def create_model_1d(
    dim,
    channel_mult=(1, 2, 4, 8), 
    resnet_block_groups=8, 
    conditional=True, 
    conditional_dim=1,
    input_dim=2, 
    add_mlp=False,
    model_path='',
):
    """
    Factory function to create and load a 1D UNet model.
    
    Args:
        dim: Base dimension/channels
        channel_mult: Channel multipliers for each resolution
        resnet_block_groups: Number of groups for group normalization
        conditional: Whether to include class conditioning
        conditional_dim: Dimension of class conditioning
        input_dim: Dimension of input data
        add_mlp: Whether to add MLP layers at input and output
        model_path: Path to pretrained model weights
        
    Returns:
        Unet1D: Initialized 1D UNet model
    """
    model = Unet1D(
        dim=dim,
        channel_mult=channel_mult, 
        resnet_block_groups=resnet_block_groups, 
        conditional=conditional, 
        conditional_dim=conditional_dim, 
        input_dim=input_dim, 
        add_mlp=add_mlp
    )

    # Load pretrained weights if available
    try:
        if model_path:
            model.load_state_dict(torch.load(model_path, map_location='cpu')[0])
            print("Successfully loaded pretrained weights.")
    except Exception as e:
        print(f"Failed to load pretrained weights: {e}. Using random initialization.")

    return model


class Unet1D(nn.Module):
    """
    1D UNet architecture for diffusion models.
    
    This architecture features:
    - Residual blocks with time and class conditioning
    - Attention mechanisms at multiple resolutions
    - Skip connections between encoder and decoder
    - Configurable conditioning and MLP layers
    """
    
    def __init__(
        self, 
        dim,
        channel_mult=(1, 1, 1, 1),
        resnet_block_groups=8, 
        conditional=True, 
        conditional_dim=1,
        input_dim=2, 
        add_mlp=False
    ):
        """
        Initialize 1D UNet.
        
        Args:
            dim: Base dimension/channels
            channel_mult: Channel multipliers for each resolution
            resnet_block_groups: Number of groups for group normalization
            conditional: Whether to include class conditioning
            conditional_dim: Dimension of class conditioning
            input_dim: Dimension of input data
            add_mlp: Whether to add MLP layers at input and output
        """
        super().__init__()
        
        # Input projection (MLP or convolution)
        self.init_mlp = nn.Sequential(
            nn.Linear(input_dim, dim),
            nn.GELU(),
            nn.Linear(dim, dim)
        ) if add_mlp else None

        self.init_conv = nn.Conv1d(1, dim, 7, padding=3)
        self.conditional = conditional
        self.conditional_dim = conditional_dim

        # Compute dimensions for each resolution level
        dims = [dim, *map(lambda m: dim * m, channel_mult)]
        in_out = list(zip(dims[:-1], dims[1:]))

        # Residual block class with fixed groups parameter
        block_klass = partial(ResnetBlock, groups=resnet_block_groups)

        # Time embedding network
        time_dim = dim * 4
        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(dim),
            nn.Linear(dim, time_dim),
            nn.GELU(),
            nn.Linear(time_dim, time_dim)
        )

        # Class embedding network (if conditional)
        if self.conditional:
            classes_dim = dim * 4
            self.classes_mlp = nn.Sequential(
                nn.Linear(conditional_dim, 1),  # Project to scalar for positional encoding
                SinusoidalPosEmb(dim),
                nn.Linear(dim, classes_dim),
                nn.GELU(),
                nn.Linear(classes_dim, classes_dim)
            )   
        else:
            classes_dim = None

        # Encoder (downsampling path)
        self.downs = nn.ModuleList([])
        num_resolutions = len(in_out)

        for ind, (dim_in, dim_out) in enumerate(in_out):
            is_last = ind >= (num_resolutions - 1)

            self.downs.append(nn.ModuleList([
                block_klass(dim_in, dim_in, time_emb_dim=time_dim, classes_emb_dim=classes_dim),
                block_klass(dim_in, dim_in, time_emb_dim=time_dim, classes_emb_dim=classes_dim),
                Residual(PreNorm(dim_in, LinearAttention(dim_in))),
                Downsample(dim_in, dim_out) if not is_last else nn.Conv1d(dim_in, dim_out, 3, padding=1)
            ]))

        # Bottleneck layers
        mid_dim = dims[-1]
        self.mid_block1 = block_klass(mid_dim, mid_dim, time_emb_dim=time_dim, classes_emb_dim=classes_dim)
        self.mid_attn = Residual(PreNorm(mid_dim, Attention(mid_dim)))
        self.mid_block2 = block_klass(mid_dim, mid_dim, time_emb_dim=time_dim, classes_emb_dim=classes_dim)

        # Decoder (upsampling path)
        self.ups = nn.ModuleList([])

        for ind, (dim_in, dim_out) in enumerate(reversed(in_out)):
            is_last = ind == (len(in_out) - 1)

            self.ups.append(nn.ModuleList([
                block_klass(dim_out + dim_in, dim_out, time_emb_dim=time_dim, classes_emb_dim=classes_dim),
                block_klass(dim_out + dim_in, dim_out, time_emb_dim=time_dim, classes_emb_dim=classes_dim),
                Residual(PreNorm(dim_out, LinearAttention(dim_out))),
                Upsample(dim_out, dim_in) if not is_last else nn.Conv1d(dim_out, dim_in, 3, padding=1)
            ]))

        # Final layers
        self.final_res_block = block_klass(dim * 2, dim, time_emb_dim=time_dim, classes_emb_dim=classes_dim)
        self.final_conv = nn.Conv1d(dim, 1, 1)
        
        # Output MLP (optional)
        self.final_mlp = nn.Sequential(
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, input_dim)
        ) if add_mlp else None

    def forward(self, x0, time, classes=None):
        """
        Forward pass of the 1D UNet.
        
        Args:
            x0: Input tensor of shape (batch, ...)
            time: Diffusion timestep tensor of shape (batch,)
            classes: Optional class conditioning tensor
            
        Returns:
            torch.Tensor: Output tensor with same shape as x0
        """
        # Input projection
        if self.init_mlp:
            x1 = self.init_mlp(x0)
            x = self.init_conv(x1.view(x1.size(0), 1, -1))
        else:
            x = self.init_conv(x0.view(x0.size(0), 1, -1))
            
        # Store initial features for skip connection
        r = x.clone()
        
        # Process conditioning embeddings
        t = self.time_mlp(time)
        if classes is not None and self.conditional:
            c = self.classes_mlp(classes.view(x0.size(0), -1)) 
        else:
            c = None

        # Encoder with skip connections
        h = []  # Skip connections storage

        for block1, block2, attn, downsample in self.downs:
            # First residual block
            x = block1(x, t, c)
            h.append(x)  # Store for skip connection

            # Second residual block
            x = block2(x, t, c)
            x = attn(x)  # Apply attention
            h.append(x)  # Store for skip connection

            # Downsample
            x = downsample(x)

        # Bottleneck
        x = self.mid_block1(x, t, c)
        x = self.mid_attn(x)  # Bottleneck attention
        x = self.mid_block2(x, t, c)

        # Decoder with skip connections
        for block1, block2, attn, upsample in self.ups:
            # Concatenate skip connection from encoder
            x = torch.cat((x, h.pop()), dim=1)
            x = block1(x, t, c)

            # Concatenate another skip connection
            x = torch.cat((x, h.pop()), dim=1)
            x = block2(x, t, c)
            x = attn(x)  # Apply attention

            # Upsample
            x = upsample(x)

        # Final residual block with initial features
        x = torch.cat((x, r), dim=1)
        x = self.final_res_block(x, t, c)

        # Final projection
        final = self.final_conv(x).view(x.size(0), -1)
        
        # Apply output MLP if specified
        if self.final_mlp:
            final = self.final_mlp(final)
            
        # Ensure output has same shape as input
        final = final.view(x0.shape)
        return final