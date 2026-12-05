"""
PhyRestore-Net Loss Functions

L_total = λ₁·L1 + λ₂·SSIM + λ₃·Perceptual + λ₄·Physics + λ₅·Edge
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


# ─── L1 Reconstruction Loss ─────────────────────────────────────────────────

class L1Loss(nn.Module):
    """Simple L1 (MAE) loss. Preferred over L2 for sharper outputs."""
    def forward(self, pred, target):
        return F.l1_loss(pred, target)


# ─── SSIM Loss ──────────────────────────────────────────────────────────────

class SSIMLoss(nn.Module):
    """
    Structural Similarity Index loss.
    
    SSIM measures luminance, contrast, and structure similarity
    in local windows. Returns 1 - SSIM so we can minimize it.
    """
    def __init__(self, window_size=11, channels=3):
        super().__init__()
        self.window_size = window_size
        self.channels = channels
        # Create Gaussian window
        self.register_buffer('window', self._create_window(window_size, channels))
    
    def _gaussian(self, window_size, sigma=1.5):
        """1D Gaussian kernel."""
        x = torch.arange(window_size, dtype=torch.float32) - window_size // 2
        gauss = torch.exp(-x.pow(2) / (2 * sigma ** 2))
        return gauss / gauss.sum()
    
    def _create_window(self, window_size, channels):
        """2D Gaussian window for SSIM computation."""
        _1D = self._gaussian(window_size).unsqueeze(1)
        _2D = _1D.mm(_1D.t()).unsqueeze(0).unsqueeze(0)
        return _2D.expand(channels, 1, window_size, window_size).contiguous()
    
    def _ssim(self, img1, img2):
        """Compute SSIM between two images."""
        C1 = 0.01 ** 2
        C2 = 0.03 ** 2
        
        window = self.window.to(img1.device)
        channels = img1.size(1)
        
        if channels != self.channels:
            window = self._create_window(self.window_size, channels).to(img1.device)
        
        mu1 = F.conv2d(img1, window, padding=self.window_size // 2, groups=channels)
        mu2 = F.conv2d(img2, window, padding=self.window_size // 2, groups=channels)
        
        mu1_sq = mu1.pow(2)
        mu2_sq = mu2.pow(2)
        mu1_mu2 = mu1 * mu2
        
        sigma1_sq = F.conv2d(img1 * img1, window, padding=self.window_size // 2, groups=channels) - mu1_sq
        sigma2_sq = F.conv2d(img2 * img2, window, padding=self.window_size // 2, groups=channels) - mu2_sq
        sigma12 = F.conv2d(img1 * img2, window, padding=self.window_size // 2, groups=channels) - mu1_mu2
        
        ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / \
                   ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
        
        return ssim_map.mean()
    
    def forward(self, pred, target):
        """Returns 1 - SSIM (so we can minimize)."""
        return 1.0 - self._ssim(pred, target)


# ─── VGG Perceptual Loss ────────────────────────────────────────────────────

class PerceptualLoss(nn.Module):
    """
    Perceptual loss using pretrained VGG-16 features.
    
    Compares feature maps at multiple layers to capture:
    - Low-level features (edges, textures) from early layers
    - High-level semantics from deeper layers
    """
    def __init__(self):
        super().__init__()
        vgg = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)
        
        # Extract features at relu1_2, relu2_2, relu3_3, relu4_3
        self.slice1 = nn.Sequential(*list(vgg.features[:4])  )  # relu1_2
        self.slice2 = nn.Sequential(*list(vgg.features[4:9]) )  # relu2_2
        self.slice3 = nn.Sequential(*list(vgg.features[9:16]))  # relu3_3
        self.slice4 = nn.Sequential(*list(vgg.features[16:23])) # relu4_3
        
        # Freeze VGG — no training
        for param in self.parameters():
            param.requires_grad = False
        
        # ImageNet normalization (VGG expects this)
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        
        # Layer weights (deeper = less weight since we care more about textures)
        self.weights = [1.0, 0.75, 0.5, 0.25]
    
    def _normalize(self, x):
        """Normalize from [0,1] to ImageNet normalization."""
        return (x - self.mean.to(x.device)) / self.std.to(x.device)
    
    def forward(self, pred, target):
        """
        Args:
            pred, target: [B, 3, H, W] images in [0, 1]
        Returns:
            Weighted sum of L2 losses at multiple VGG layers
        """
        pred = self._normalize(pred)
        target = self._normalize(target)
        
        loss = 0.0
        x_pred = pred
        x_target = target
        
        for i, (slc, w) in enumerate(zip(
            [self.slice1, self.slice2, self.slice3, self.slice4], 
            self.weights
        )):
            x_pred = slc(x_pred)
            x_target = slc(x_target)
            loss += w * F.mse_loss(x_pred, x_target)
        
        return loss


# ─── Physics Consistency Loss ────────────────────────────────────────────────

class PhysicsConsistencyLoss(nn.Module):
    """
    Physics consistency: if our restoration J is correct, then
    re-degrading it using the computed maps should match the input.
    
    I_reconstructed = J_pred * t_map + BS_map
    L_physics = L1(I_reconstructed, I_input)
    
    This is a SELF-SUPERVISION signal — works even WITHOUT ground truth!
    Acts as an "anchor" that prevents the network from hallucinating.
    """
    def forward(self, J_pred, t_map, bs_map, I_input):
        """
        Args:
            J_pred:  [B, 3, H, W] predicted restored image
            t_map:   [B, 3, H, W] transmission map
            bs_map:  [B, 3, H, W] backscatter map
            I_input: [B, 3, H, W] original degraded input
        Returns:
            L1 between re-degraded prediction and actual input
        """
        # Forward model: I = J * t + BS
        I_reconstructed = J_pred * t_map + bs_map
        return F.l1_loss(I_reconstructed, I_input)


# ─── Edge Loss ──────────────────────────────────────────────────────────────

class EdgeLoss(nn.Module):
    """
    Edge preservation loss using Sobel gradient operator.
    
    Compares edge maps of prediction vs ground truth.
    Critical for underwater: scattering destroys edges,
    and we want the network to restore them.
    """
    def __init__(self):
        super().__init__()
        # Sobel kernels
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], 
                               dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], 
                               dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        
        # Expand to 3 channels (apply same kernel to each channel)
        self.register_buffer('sobel_x', sobel_x.expand(3, 1, 3, 3))
        self.register_buffer('sobel_y', sobel_y.expand(3, 1, 3, 3))
    
    def _gradient(self, img):
        """Compute Sobel gradients."""
        gx = F.conv2d(img, self.sobel_x.to(img.device), padding=1, groups=3)
        gy = F.conv2d(img, self.sobel_y.to(img.device), padding=1, groups=3)
        return torch.sqrt(gx ** 2 + gy ** 2 + 1e-8)
    
    def forward(self, pred, target):
        """Compare edge maps of prediction vs target."""
        edge_pred = self._gradient(pred)
        edge_target = self._gradient(target)
        return F.l1_loss(edge_pred, edge_target)


# ─── Combined Loss ──────────────────────────────────────────────────────────

class CombinedLoss(nn.Module):
    """
    Combined loss with configurable weights.
    
    L_total = λ₁·L1 + λ₂·SSIM + λ₃·Perceptual + λ₄·Physics + λ₅·Edge
    """
    def __init__(self, weights=None):
        super().__init__()
        
        self.l1_loss = L1Loss()
        self.ssim_loss = SSIMLoss()
        self.perceptual_loss = PerceptualLoss()
        self.physics_loss = PhysicsConsistencyLoss()
        self.edge_loss = EdgeLoss()
        
        # Default weights
        self.weights = weights or {
            'l1': 1.0,
            'ssim': 1.0,
            'perceptual': 0.2,
            'physics': 0.5,
            'edge': 0.1,
        }
    
    def forward(self, pred, target, t_map=None, bs_map=None, input_img=None):
        """
        Args:
            pred:      [B, 3, H, W] predicted restored image
            target:    [B, 3, H, W] ground truth clean image
            t_map:     [B, 3, H, W] transmission map (for physics loss)
            bs_map:    [B, 3, H, W] backscatter map (for physics loss)
            input_img: [B, 3, H, W] original degraded input (for physics loss)
        Returns:
            total_loss, loss_dict (individual losses for logging)
        """
        losses = {}
        total = 0.0
        
        # L1 Reconstruction
        losses['l1'] = self.l1_loss(pred, target)
        total += self.weights['l1'] * losses['l1']
        
        # SSIM
        losses['ssim'] = self.ssim_loss(pred, target)
        total += self.weights['ssim'] * losses['ssim']
        
        # Perceptual (VGG)
        if self.weights.get('perceptual', 0) > 0:
            losses['perceptual'] = self.perceptual_loss(pred, target)
            total += self.weights['perceptual'] * losses['perceptual']
        
        # Physics Consistency (requires maps and input)
        if self.weights.get('physics', 0) > 0 and t_map is not None:
            losses['physics'] = self.physics_loss(pred, t_map, bs_map, input_img)
            total += self.weights['physics'] * losses['physics']
        
        # Edge preservation
        if self.weights.get('edge', 0) > 0:
            losses['edge'] = self.edge_loss(pred, target)
            total += self.weights['edge'] * losses['edge']
        
        losses['total'] = total
        return total, losses
