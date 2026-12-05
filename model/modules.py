"""
PhyRestore-Net: Building Blocks
FiLM conditioning, decoder blocks with map injection, and utility layers.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class FiLMLayer(nn.Module):
    """
    Feature-wise Linear Modulation (FiLM).
    
    Takes scalar physics parameters [β, Kd, B∞, d] and generates
    per-channel scale (γ) and shift (β_film) to modulate feature maps.
    
    This lets the decoder "know" the global water conditions without
    needing to encode them spatially.
    """
    def __init__(self, num_params, num_features, hidden_dim=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(num_params, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
        )
        self.gamma_proj = nn.Linear(hidden_dim, num_features)
        self.beta_proj = nn.Linear(hidden_dim, num_features)
        
        # Initialize to identity transform (γ=1, β=0)
        nn.init.ones_(self.gamma_proj.weight.data[:, :1])
        nn.init.zeros_(self.gamma_proj.bias.data)
        nn.init.zeros_(self.beta_proj.weight.data)
        nn.init.zeros_(self.beta_proj.bias.data)
    
    def forward(self, features, params):
        """
        Args:
            features: [B, C, H, W] feature maps
            params: [B, num_params] scalar physics parameters
        Returns:
            Modulated features [B, C, H, W]
        """
        h = self.mlp(params)
        gamma = self.gamma_proj(h).unsqueeze(-1).unsqueeze(-1)  # [B, C, 1, 1]
        beta = self.beta_proj(h).unsqueeze(-1).unsqueeze(-1)    # [B, C, 1, 1]
        return gamma * features + beta


class ConvBlock(nn.Module):
    """Standard convolution block: Conv → BN → ReLU → Conv → BN → ReLU"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
    
    def forward(self, x):
        return self.block(x)


class MapInjectionDecoderBlock(nn.Module):
    """
    Single decoder block with physics map injection.
    
    At each decoder level:
    1. Upsample features from the level below
    2. Concatenate with encoder skip connection (same resolution)
    3. Concatenate with physics maps [t, BS, z] downsampled to this resolution
    4. Process through conv block
    
    This is the KEY mechanism — the decoder sees physics clues at every scale.
    """
    def __init__(self, in_channels_up, skip_channels, map_channels, out_channels):
        """
        Args:
            in_channels_up: channels from upsampled features below
            skip_channels: channels from encoder skip connection
            map_channels: channels from physics maps (t:3 + BS:3 + z:1 = 7)
            out_channels: output channels for this level
        """
        super().__init__()
        total_in = in_channels_up + skip_channels + map_channels
        self.conv = ConvBlock(total_in, out_channels)
    
    def forward(self, x_up, skip, maps):
        """
        Args:
            x_up: [B, C_up, H, W] upsampled features from level below
            skip: [B, C_skip, H, W] encoder skip connection
            maps: [B, 7, H_orig, W_orig] physics maps at ORIGINAL resolution
        Returns:
            [B, out_channels, H, W]
        """
        # Downsample maps to match this decoder level's spatial resolution
        _, _, H, W = x_up.shape
        maps_resized = F.interpolate(maps, size=(H, W), mode='bilinear', align_corners=False)
        
        # Ensure skip connection matches spatial size
        if skip.shape[2:] != x_up.shape[2:]:
            skip = F.interpolate(skip, size=(H, W), mode='bilinear', align_corners=False)
        
        # Concatenate: upsampled features + encoder skip + physics maps
        x = torch.cat([x_up, skip, maps_resized], dim=1)
        return self.conv(x)


class AnalyticalMapComputation(nn.Module):
    """
    Computes physics maps analytically from scalar parameters and depth.
    
    Given β, Kd, B∞ (per-channel), d (scalar), and z(x) (spatial depth):
      - Transmission:  t(x) = e^(-β · z(x))
      - Backscatter:   BS(x) = B∞ · (1 - e^(-(β·z(x) + Kd·d)))
    
    No learnable parameters. Pure physics.
    """
    def __init__(self):
        super().__init__()
    
    def forward(self, beta, kd, b_inf, d, z):
        """
        Args:
            beta:  [B, 3] attenuation coefficients (R, G, B)
            kd:    [B, 3] diffuse attenuation coefficients
            b_inf: [B, 3] veiling light at infinity
            d:     [B, 1] downwelling depth
            z:     [B, 1, H, W] depth map (from MiDaS)
        Returns:
            t_map:  [B, 3, H, W] transmission map
            bs_map: [B, 3, H, W] backscatter map
        """
        # The CSV parameters are artificially inflated integers/floats.
        # We MUST scale them down to act as proper physical attenuation coefficients (m^-1).
        beta = beta.view(-1, 3, 1, 1) / 5.0
        kd = kd.view(-1, 3, 1, 1) / 50.0
        
        # B_inf from the CSV is in the [0, 255] RGB range. 
        # We MUST normalize it to [0, 1] so it can be added to the image pixels!
        b_inf = b_inf.view(-1, 3, 1, 1) / 255.0
        
        # Use the true absolute scene distance in meters
        d = d.view(-1, 1, 1, 1)
        
        # Scaled absolute depth
        # abs_depth = d * z
        
        # Transmission: t(x) = e^(-β * absolute_depth)
        t_map = torch.exp(-beta * z)
        t_map = torch.clamp(t_map, 1e-6, 1.0)
        
        # Backscatter: BS(x) = B∞ * (1 - e^(-(β * absolute_depth + Kd * d)))
        exponent = -(beta * z + kd * d)
        bs_map = b_inf * (1.0 - torch.exp(exponent))
        bs_map = torch.clamp(bs_map, 0.0, 1.0)
        
        return t_map, bs_map
