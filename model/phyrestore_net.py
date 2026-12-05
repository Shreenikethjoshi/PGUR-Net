"""
PhyRestore-Net: Physics-Guided Underwater Image Restoration

Architecture:
  Stage 1: Frozen parameter estimators (β, Kd, B∞, d) + MiDaS depth
  Stage 2: Analytical map computation (t, BS from physics equations)  
  Stage 3: Pretrained encoder (EfficientNet-B3, 3ch RGB only) 
           + Decoder with map injection at every scale + FiLM at bottleneck
  Output:  Restored image J(x) directly (no explicit inversion)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model.modules import (
    FiLMLayer,
    ConvBlock,
    MapInjectionDecoderBlock,
    AnalyticalMapComputation,
)
import config


# ─── Frozen Parameter Estimator Wrappers ─────────────────────────────────────

class EfficientNetB3Model_betad(nn.Module):
    """Frozen model that predicts [β_R, β_G, β_B, d] from an image."""
    def __init__(self, num_outputs=4):
        super().__init__()
        self.base_model = timm.create_model("efficientnet_b3", pretrained=False, num_classes=0)
        self.reduction = nn.Conv2d(1536, 512, kernel_size=1)
        self.features = nn.Sequential(
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(512 * 10 * 10, 1024),
            nn.ReLU(),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Linear(64, num_outputs),
        )

    def forward(self, x):
        x = self.base_model.forward_features(x)
        x = self.reduction(x)
        x = self.features(x)
        return x


class EfficientNetB3Model_binfkd(nn.Module):
    """Frozen model that predicts [Kd_R, Kd_G, Kd_B, B∞_R, B∞_G, B∞_B] from an image."""
    def __init__(self, num_outputs=6):
        super().__init__()
        self.base_model = timm.create_model("efficientnet_b3", pretrained=False, num_classes=0)
        self.reduction = nn.Conv2d(1536, 512, kernel_size=1)
        self.features = nn.Sequential(
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(512 * 10 * 10, 2048),
            nn.ReLU(),
            nn.Linear(2048, 1024),
            nn.ReLU(),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_outputs),
        )

    def forward(self, x):
        x = self.base_model.forward_features(x)
        x = self.reduction(x)
        x = self.features(x)
        return x


# ─── Pretrained Encoder with Multi-Scale Feature Extraction ──────────────────

class EfficientNetEncoder(nn.Module):
    """
    Pretrained EfficientNet-B3 encoder that extracts multi-scale features.
    
    Processes ONLY the 3-channel degraded image (preserving pretrained weights).
    Returns features at 5 scales for skip connections to the decoder.
    
    EfficientNet-B3 stages and their output channels / spatial sizes (for 256x256 input):
      Stage 0: [B,  24, 128, 128]  (1/2)
      Stage 1: [B,  32, 64, 64]    (1/4)
      Stage 2: [B,  48, 32, 32]    (1/8)
      Stage 3: [B, 136, 16, 16]    (1/16)
      Stage 4: [B, 384, 8, 8]      (1/32)
    """
    def __init__(self, pretrained=True):
        super().__init__()
        # Create EfficientNet-B3 with features_only mode
        self.encoder = timm.create_model(
            "efficientnet_b3",
            pretrained=pretrained,
            features_only=True,  # Extract multi-scale features
            out_indices=(0, 1, 2, 3, 4),  # All 5 stages
        )
        # Get the channel counts for each stage
        self.feature_channels = self.encoder.feature_info.channels()
        # e.g., [24, 32, 48, 136, 384] for EfficientNet-B3
    
    def forward(self, x):
        """
        Args:
            x: [B, 3, H, W] degraded image (RGB only)
        Returns:
            List of 5 feature maps at decreasing spatial resolutions
        """
        return self.encoder(x)


# ─── Physics-Guided Decoder with Map Injection ──────────────────────────────

class PhysicsGuidedDecoder(nn.Module):
    """
    U-Net decoder that receives:
    1. Multi-scale features from the pretrained encoder (skip connections)
    2. Physics maps [t, BS, z] injected at EVERY decoder level
    3. FiLM conditioning from scalar parameters at the bottleneck
    
    Outputs the restored image directly.
    """
    def __init__(self, encoder_channels, map_channels=7, num_scalar_params=10,
                 film_hidden_dim=256):
        """
        Args:
            encoder_channels: list of channel counts from encoder stages
                              e.g., [24, 32, 48, 136, 384]
            map_channels: t(3) + BS(3) + z(1) = 7
            num_scalar_params: β(3) + d(1) + Kd(3) + B∞(3) = 10
            film_hidden_dim: hidden dim for FiLM MLP
        """
        super().__init__()
        
        # Reverse encoder channels for bottom-up decoding
        # encoder_channels = [24, 32, 48, 136, 384]
        # decoder processes from deepest (384) to shallowest (24)
        
        # Bottleneck processing with FiLM conditioning
        self.bottleneck_conv = ConvBlock(encoder_channels[4], 512)
        self.film = FiLMLayer(num_scalar_params, 512, film_hidden_dim)
        
        # Decoder blocks (from deepest to shallowest)
        # D4: bottleneck(512) upsampled + skip from stage3(136) + maps(7)
        self.decoder4 = MapInjectionDecoderBlock(
            in_channels_up=512,
            skip_channels=encoder_channels[3],  # 136
            map_channels=map_channels,
            out_channels=256
        )
        
        # D3: D4(256) upsampled + skip from stage2(48) + maps(7)
        self.decoder3 = MapInjectionDecoderBlock(
            in_channels_up=256,
            skip_channels=encoder_channels[2],  # 48
            map_channels=map_channels,
            out_channels=128
        )
        
        # D2: D3(128) upsampled + skip from stage1(32) + maps(7)
        self.decoder2 = MapInjectionDecoderBlock(
            in_channels_up=128,
            skip_channels=encoder_channels[1],  # 32
            map_channels=map_channels,
            out_channels=64
        )
        
        # D1: D2(64) upsampled + skip from stage0(24) + maps(7)
        self.decoder1 = MapInjectionDecoderBlock(
            in_channels_up=64,
            skip_channels=encoder_channels[0],  # 24
            map_channels=map_channels,
            out_channels=32
        )
        
        # Final output head: restored image [0, 1]
        self.output_conv = nn.Sequential(
            nn.Conv2d(32, 16, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 3, 1),
            nn.Sigmoid(),
        )
    
    def forward(self, encoder_features, physics_maps, scalar_params):
        """
        Args:
            encoder_features: list of 5 feature maps [stage0...stage4]
            physics_maps: [B, 7, H, W] concatenated [t_map, bs_map, depth_map]
            scalar_params: [B, 10] concatenated [β, d, Kd, B∞]
        Returns:
            J_restored: [B, 3, H, W] restored image
        """
        e0, e1, e2, e3, e4 = encoder_features
        
        # Bottleneck with FiLM
        x = self.bottleneck_conv(e4)            # [B, 512, H/32, W/32]
        x = self.film(x, scalar_params)         # FiLM modulation
        
        # Decoder path with map injection at each level
        x = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)
        x = self.decoder4(x, e3, physics_maps)  # [B, 256, H/16, W/16]
        
        x = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)
        x = self.decoder3(x, e2, physics_maps)  # [B, 128, H/8, W/8]
        
        x = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)
        x = self.decoder2(x, e1, physics_maps)  # [B, 64, H/4, W/4]
        
        x = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)
        x = self.decoder1(x, e0, physics_maps)  # [B, 32, H/2, W/2]
        
        # Upsample to original resolution
        x = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)
        
        # Output restored image
        J_restored = self.output_conv(x)         # [B, 3, H, W]
        
        return J_restored


# ─── Main PhyRestore-Net ────────────────────────────────────────────────────

class PhyRestoreNet(nn.Module):
    """
    Complete PhyRestore-Net architecture.
    
    Forward pass:
    1. Frozen parameter estimators predict [β, Kd, B∞, d] from degraded image
    2. Frozen MiDaS predicts depth map z(x)
    3. Analytical map computation: t(x), BS(x) from physics equations
    4. Pretrained encoder extracts multi-scale features from degraded image
    5. Decoder with map injection + FiLM outputs restored image
    """
    def __init__(self, 
                 beta_d_weights_path=None,
                 kd_binf_weights_path=None,
                 encoder_pretrained=True,
                 use_depth_anything=True):
        super().__init__()
        
        # ── Stage 1: Frozen Parameter Estimators ──
        self.param_estimator_beta_d = EfficientNetB3Model_betad(num_outputs=4)
        self.param_estimator_kd_binf = EfficientNetB3Model_binfkd(num_outputs=6)
        
        # Load pretrained weights if provided
        if beta_d_weights_path and os.path.exists(beta_d_weights_path):
            self.param_estimator_beta_d.load_state_dict(
                torch.load(beta_d_weights_path, map_location='cpu', weights_only=True)
            )
            print(f"[PhyRestoreNet] Loaded beta_d weights from {beta_d_weights_path}")
        
        if kd_binf_weights_path and os.path.exists(kd_binf_weights_path):
            self.param_estimator_kd_binf.load_state_dict(
                torch.load(kd_binf_weights_path, map_location='cpu', weights_only=True)
            )
            print(f"[PhyRestoreNet] Loaded kd_binf weights from {kd_binf_weights_path}")
        
        # Freeze parameter estimators — they should NOT be trained
        for param in self.param_estimator_beta_d.parameters():
            param.requires_grad = False
        for param in self.param_estimator_kd_binf.parameters():
            param.requires_grad = False
        self.param_estimator_beta_d.eval()
        self.param_estimator_kd_binf.eval()
        
        # ── Stage 1b: Frozen Depth-Anything-V2 Depth Estimator ──
        self.use_depth_anything = use_depth_anything
        if self.use_depth_anything:
            from transformers import AutoModelForDepthEstimation
            depth_model_path = config.DEPTH_MODEL_PATH
            self.depth_model = AutoModelForDepthEstimation.from_pretrained(depth_model_path, local_files_only=True)
            for param in self.depth_model.parameters():
                param.requires_grad = False
            self.depth_model.eval()
        
        # Learnable scale to convert MiDaS relative depth [0, 1] to physical meters
        self.z_scale = nn.Parameter(torch.tensor(10.0))
        
        # ── Stage 2: Analytical Map Computation ──
        self.map_computation = AnalyticalMapComputation()
        
        # ── Stage 3: Pretrained Encoder ──
        self.encoder = EfficientNetEncoder(pretrained=encoder_pretrained)
        encoder_channels = self.encoder.feature_channels
        print(f"[PhyRestoreNet] Encoder feature channels: {encoder_channels}")
        
        # ── Stage 3: Physics-Guided Decoder ──
        self.decoder = PhysicsGuidedDecoder(
            encoder_channels=encoder_channels,
            map_channels=config.MAP_CHANNELS,
            num_scalar_params=config.NUM_SCALAR_PARAMS,
            film_hidden_dim=config.FILM_HIDDEN_DIM,
        )
        
        # Parameter estimators expect 300x300 input
        self.param_input_size = config.MODEL_INPUT_SIZE
    
    def _extract_parameters(self, image):
        """
        Extract physics parameters from frozen estimators.
        
        Args:
            image: [B, 3, H, W] degraded image (any resolution)
        Returns:
            beta:  [B, 3] 
            d:     [B, 1]
            kd:    [B, 3]
            b_inf: [B, 3]
        """
        # Resize to 300x300 for parameter estimation models
        img_resized = F.interpolate(
            image, size=(self.param_input_size, self.param_input_size),
            mode='bilinear', align_corners=False
        )
        
        with torch.no_grad():
            beta_d_out = self.param_estimator_beta_d(img_resized)   # [B, 4]
            kd_binf_out = self.param_estimator_kd_binf(img_resized) # [B, 6]
        
        beta = beta_d_out[:, 0:3]    # [B, 3]
        d = beta_d_out[:, 3:4]       # [B, 1]
        kd = kd_binf_out[:, 0:3]     # [B, 3]
        b_inf = kd_binf_out[:, 3:6]  # [B, 3] Raw [0, 255] range. Scaling is handled in AnalyticalMapComputation now.
        
        return beta, d, kd, b_inf
    
    def _get_depth_map(self, image):
        """
        Get MiDaS depth map.
        
        Args:
            image: [B, 3, H, W] degraded image
        Returns:
            depth: [B, 1, H, W] normalized depth map
        """
        B, _, H, W = image.shape
        
        if self.use_depth_anything:
            with torch.no_grad():
                img_resize = F.interpolate(image, size=(256, 256), mode='bicubic', align_corners=False)
                
                # ImageNet Normalization required by HuggingFace models
                mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(image.device)
                std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(image.device)
                img_normalized = (img_resize - mean) / std
                
                # Predict depth using Depth-Anything-V2
                outputs = self.depth_model(pixel_values=img_normalized)
                depth = outputs.predicted_depth # Shape: [B, H_out, W_out]
                
                # Resize back and add channel dimension
                depth = F.interpolate(depth.unsqueeze(1), size=(H, W), mode='bicubic', align_corners=False)
                
                # Normalize to [0, 1] per image in batch
                b, c, h, w = depth.shape
                depth_flat = depth.view(b, -1)
                d_min = depth_flat.min(dim=1, keepdim=True)[0].view(b, 1, 1, 1)
                d_max = depth_flat.max(dim=1, keepdim=True)[0].view(b, 1, 1, 1)
                depth = (depth - d_min) / (d_max - d_min + 1e-8)
                
                # Physics: 1.0 is Far, 0.0 is Near
                # Depth-Anything outputs higher values for CLOSER objects, so we invert it
                depth = 1.0 - depth
        else:
            # Dummy depth (for testing without Depth-Anything)
            depth = torch.ones(B, 1, H, W, device=image.device) * (0.5 * self.z_scale)
        
        return depth
    
    def forward(self, image, depth_map=None):
        """
        Full forward pass.
        
        Args:
            image: [B, 3, H, W] degraded underwater image (normalized to [0, 1])
            depth_map: [B, 1, H, W] optional pre-computed depth map
                       (if None, will compute using MiDaS)
        Returns:
            dict with:
                'restored': [B, 3, H, W] restored image
                't_map':    [B, 3, H, W] transmission map (for visualization)
                'bs_map':   [B, 3, H, W] backscatter map (for visualization)
                'depth':    [B, 1, H, W] depth map
                'params':   [B, 10] scalar parameters
        """
        B, _, H, W = image.shape
        
        # ── Stage 1: Extract Parameters ──
        beta, d, kd, b_inf = self._extract_parameters(image)
        
        # ── Stage 1b: Get Depth Map ──
        if depth_map is None:
            depth = self._get_depth_map(image)
        else:
            depth = depth_map
        
        # ── Stage 2: Compute Analytical Maps ──
        t_map, bs_map = self.map_computation(beta, kd, b_inf, d, depth)
        
        # Concatenate maps for injection: [t(3), BS(3), z(1)] = 7 channels
        physics_maps = torch.cat([t_map, bs_map, depth], dim=1)  # [B, 7, H, W]
        
        # Scalar params for FiLM: [β(3), d(1), Kd(3), B∞(3)] = 10
        scalar_params = torch.cat([beta, d, kd, b_inf], dim=1)   # [B, 10]
        
        # ── Stage 3: Encoder (pretrained, processes only RGB) ──
        encoder_features = self.encoder(image)  # List of 5 feature maps
        
        # ── Stage 3: Decoder with Map Injection + FiLM ──
        J_restored = self.decoder(encoder_features, physics_maps, scalar_params)
        
        # Ensure output matches input spatial size
        if J_restored.shape[2:] != (H, W):
            J_restored = F.interpolate(
                J_restored, size=(H, W),
                mode='bilinear', align_corners=False
            )
        
        return {
            'restored': J_restored,
            't_map': t_map.detach(),
            'bs_map': bs_map.detach(),
            'depth': depth.detach(),
            'params': scalar_params.detach(),
        }
    
    def freeze_encoder(self):
        """Freeze the pretrained encoder (for initial training phase)."""
        for param in self.encoder.parameters():
            param.requires_grad = False
        print("[PhyRestoreNet] Encoder frozen.")
    
    def unfreeze_encoder(self, lr_scale=0.01):
        """Unfreeze encoder with a note about using lower learning rate."""
        for param in self.encoder.parameters():
            param.requires_grad = True
        print(f"[PhyRestoreNet] Encoder unfrozen. Use lr_scale={lr_scale} for encoder params.")
    
    def get_trainable_params(self, encoder_lr=None):
        """
        Get parameter groups for optimizer.
        
        If encoder_lr is provided, returns separate groups with different lr
        for encoder vs decoder.
        """
        if encoder_lr is not None:
            encoder_params = list(self.encoder.parameters())
            decoder_params = list(self.decoder.parameters())
            return [
                {'params': decoder_params, 'lr': config.LEARNING_RATE},
                {'params': encoder_params, 'lr': encoder_lr},
            ]
        else:
            # Only trainable params (excludes frozen estimators + MiDaS)
            trainable = []
            trainable.extend(self.encoder.parameters())
            trainable.extend(self.decoder.parameters())
            return [{'params': trainable}]
    
    def train(self, mode=True):
        """Override to keep frozen modules in eval mode."""
        super().train(mode)
        # Always keep frozen modules in eval mode
        self.param_estimator_beta_d.eval()
        self.param_estimator_kd_binf.eval()
        if self.use_depth_anything:
            self.depth_model.eval()
        return self
