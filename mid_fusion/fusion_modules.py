"""
Fusion Modules for Mid-Level RGB-IR Feature Fusion
===================================================
Provides learnable fusion blocks for combining features from dual-branch
backbones at multiple semantic levels (P3, P4, P5).

Modules:
    - ChannelAttentionFusion: SE-style attention for adaptive channel weighting
    - SpatialAttentionFusion: Spatial attention for region-specific fusion
    - CrossModalAttention: Cross-attention between RGB and IR features
    - MLPFusion: Simple MLP-based fusion with learnable weights
    - ConcatFusion: Baseline concatenation with 1x1 conv reduction
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ChannelAttentionFusion(nn.Module):
    """
    Channel Attention Fusion using Squeeze-and-Excitation mechanism.

    Learns to weight channels from both modalities based on their importance.
    Output channels = input channels (per branch).
    """

    def __init__(self, channels, reduction=16):
        """
        Args:
            channels: Number of channels per branch (RGB and IR should match)
            reduction: Channel reduction ratio for SE block
        """
        super().__init__()
        self.channels = channels

        # Squeeze: Global average pooling
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        # Excitation: FC layers for both modalities combined
        hidden_channels = max(channels * 2 // reduction, 8)
        self.fc = nn.Sequential(
            nn.Linear(channels * 4, hidden_channels),  # *4 for avg+max of both
            nn.ReLU(inplace=True),
            nn.Linear(hidden_channels, channels * 2),  # Output weights for both
            nn.Sigmoid()
        )

        # Final fusion conv
        self.fusion_conv = nn.Conv2d(channels * 2, channels, 1, bias=False)
        self.bn = nn.BatchNorm2d(channels)

    def forward(self, rgb_feat, ir_feat):
        """
        Args:
            rgb_feat: RGB features (B, C, H, W)
            ir_feat: IR features (B, C, H, W)
        Returns:
            Fused features (B, C, H, W)
        """
        B, C, H, W = rgb_feat.shape

        # Squeeze: Pool both modalities
        rgb_avg = self.avg_pool(rgb_feat).view(B, -1)
        rgb_max = self.max_pool(rgb_feat).view(B, -1)
        ir_avg = self.avg_pool(ir_feat).view(B, -1)
        ir_max = self.max_pool(ir_feat).view(B, -1)

        # Concatenate all pooled features
        pooled = torch.cat([rgb_avg, rgb_max, ir_avg, ir_max], dim=1)

        # Excitation: Learn attention weights
        weights = self.fc(pooled)  # (B, C*2)
        rgb_weight = weights[:, :C].view(B, C, 1, 1)
        ir_weight = weights[:, C:].view(B, C, 1, 1)

        # Apply weights
        rgb_weighted = rgb_feat * rgb_weight
        ir_weighted = ir_feat * ir_weight

        # Concatenate and reduce
        fused = torch.cat([rgb_weighted, ir_weighted], dim=1)
        fused = self.fusion_conv(fused)
        fused = self.bn(fused)

        return fused


class SpatialAttentionFusion(nn.Module):
    """
    Spatial Attention Fusion for region-specific modal weighting.

    Learns spatial attention maps to determine which regions should
    prioritize RGB vs IR features.
    """

    def __init__(self, channels, kernel_size=7):
        """
        Args:
            channels: Number of channels per branch
            kernel_size: Convolution kernel for spatial attention
        """
        super().__init__()
        self.channels = channels

        # Spatial attention computation
        padding = kernel_size // 2
        self.spatial_conv = nn.Sequential(
            nn.Conv2d(4, 1, kernel_size, padding=padding, bias=False),  # 4 = avg+max for both
            nn.Sigmoid()
        )

        # Learnable fusion weight
        self.alpha = nn.Parameter(torch.tensor(0.5))

        # Final projection
        self.fusion_conv = nn.Conv2d(channels * 2, channels, 1, bias=False)
        self.bn = nn.BatchNorm2d(channels)

    def forward(self, rgb_feat, ir_feat):
        """
        Args:
            rgb_feat: RGB features (B, C, H, W)
            ir_feat: IR features (B, C, H, W)
        Returns:
            Fused features (B, C, H, W)
        """
        # Compute spatial statistics
        rgb_avg = torch.mean(rgb_feat, dim=1, keepdim=True)
        rgb_max, _ = torch.max(rgb_feat, dim=1, keepdim=True)
        ir_avg = torch.mean(ir_feat, dim=1, keepdim=True)
        ir_max, _ = torch.max(ir_feat, dim=1, keepdim=True)

        # Concatenate spatial features
        spatial_feats = torch.cat([rgb_avg, rgb_max, ir_avg, ir_max], dim=1)

        # Compute attention map (decides RGB vs IR importance per location)
        attention = self.spatial_conv(spatial_feats)  # (B, 1, H, W)

        # Weighted combination
        rgb_weighted = rgb_feat * attention
        ir_weighted = ir_feat * (1 - attention)

        # Concatenate and project
        fused = torch.cat([rgb_weighted, ir_weighted], dim=1)
        fused = self.fusion_conv(fused)
        fused = self.bn(fused)

        return fused


class CrossModalAttention(nn.Module):
    """
    Cross-Modal Attention Fusion using simplified transformer-style attention.

    Each modality attends to the other to capture complementary information.
    More computationally expensive but captures richer interactions.
    """

    def __init__(self, channels, num_heads=4, dropout=0.1):
        """
        Args:
            channels: Number of channels per branch
            num_heads: Number of attention heads
            dropout: Dropout probability
        """
        super().__init__()
        self.channels = channels
        self.num_heads = num_heads
        self.head_dim = channels // num_heads

        assert channels % num_heads == 0, "channels must be divisible by num_heads"

        # Query, Key, Value projections for RGB->IR attention
        self.rgb_q = nn.Conv2d(channels, channels, 1)
        self.ir_kv = nn.Conv2d(channels, channels * 2, 1)

        # Query, Key, Value projections for IR->RGB attention
        self.ir_q = nn.Conv2d(channels, channels, 1)
        self.rgb_kv = nn.Conv2d(channels, channels * 2, 1)

        # Output projections
        self.rgb_out = nn.Conv2d(channels, channels, 1)
        self.ir_out = nn.Conv2d(channels, channels, 1)

        # Fusion layer
        self.fusion_conv = nn.Conv2d(channels * 2, channels, 1, bias=False)
        self.bn = nn.BatchNorm2d(channels)

        self.dropout = nn.Dropout(dropout)
        self.scale = self.head_dim ** -0.5

    def forward(self, rgb_feat, ir_feat):
        """
        Args:
            rgb_feat: RGB features (B, C, H, W)
            ir_feat: IR features (B, C, H, W)
        Returns:
            Fused features (B, C, H, W)
        """
        B, C, H, W = rgb_feat.shape

        # RGB attends to IR
        q_rgb = self.rgb_q(rgb_feat)  # B, C, H, W
        kv_ir = self.ir_kv(ir_feat)
        k_ir, v_ir = kv_ir.chunk(2, dim=1)

        # Reshape for multi-head attention
        q_rgb = q_rgb.view(B, self.num_heads, self.head_dim, H * W).transpose(2, 3)
        k_ir = k_ir.view(B, self.num_heads, self.head_dim, H * W).transpose(2, 3)
        v_ir = v_ir.view(B, self.num_heads, self.head_dim, H * W).transpose(2, 3)

        # Attention: RGB query with IR key/value
        attn_rgb = torch.matmul(q_rgb, k_ir.transpose(-2, -1)) * self.scale
        attn_rgb = F.softmax(attn_rgb, dim=-1)
        attn_rgb = self.dropout(attn_rgb)
        rgb_enhanced = torch.matmul(attn_rgb, v_ir)
        rgb_enhanced = rgb_enhanced.transpose(2, 3).contiguous().view(B, C, H, W)
        rgb_enhanced = self.rgb_out(rgb_enhanced) + rgb_feat  # Residual

        # IR attends to RGB
        q_ir = self.ir_q(ir_feat)
        kv_rgb = self.rgb_kv(rgb_feat)
        k_rgb, v_rgb = kv_rgb.chunk(2, dim=1)

        q_ir = q_ir.view(B, self.num_heads, self.head_dim, H * W).transpose(2, 3)
        k_rgb = k_rgb.view(B, self.num_heads, self.head_dim, H * W).transpose(2, 3)
        v_rgb = v_rgb.view(B, self.num_heads, self.head_dim, H * W).transpose(2, 3)

        attn_ir = torch.matmul(q_ir, k_rgb.transpose(-2, -1)) * self.scale
        attn_ir = F.softmax(attn_ir, dim=-1)
        attn_ir = self.dropout(attn_ir)
        ir_enhanced = torch.matmul(attn_ir, v_rgb)
        ir_enhanced = ir_enhanced.transpose(2, 3).contiguous().view(B, C, H, W)
        ir_enhanced = self.ir_out(ir_enhanced) + ir_feat  # Residual

        # Fuse enhanced features
        fused = torch.cat([rgb_enhanced, ir_enhanced], dim=1)
        fused = self.fusion_conv(fused)
        fused = self.bn(fused)

        return fused


class MLPFusion(nn.Module):
    """
    MLP-based Fusion with learnable weights.

    Simple but effective: reduces concatenated features through MLP layers.
    """

    def __init__(self, channels, hidden_ratio=2):
        """
        Args:
            channels: Number of channels per branch
            hidden_ratio: Expansion ratio for hidden layer
        """
        super().__init__()
        self.channels = channels
        hidden_channels = int(channels * hidden_ratio)

        self.mlp = nn.Sequential(
            nn.Conv2d(channels * 2, hidden_channels, 1),
            nn.BatchNorm2d(hidden_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1, groups=hidden_channels),
            nn.BatchNorm2d(hidden_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden_channels, channels, 1),
            nn.BatchNorm2d(channels),
        )

        # Learnable gating
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels * 2, channels),
            nn.Sigmoid()
        )

    def forward(self, rgb_feat, ir_feat):
        """
        Args:
            rgb_feat: RGB features (B, C, H, W)
            ir_feat: IR features (B, C, H, W)
        Returns:
            Fused features (B, C, H, W)
        """
        B, C, H, W = rgb_feat.shape

        # Concatenate
        concat = torch.cat([rgb_feat, ir_feat], dim=1)

        # MLP processing
        fused = self.mlp(concat)

        # Gating (residual connection weighted by learned gate)
        gate_weight = self.gate(concat).view(B, C, 1, 1)

        # Weighted residual from original features
        residual = (rgb_feat + ir_feat) * 0.5
        fused = fused + gate_weight * residual

        return fused


class ConcatFusion(nn.Module):
    """
    Baseline Concatenation Fusion with 1x1 convolution.

    Simple channel concatenation followed by reduction. Used as baseline.
    """

    def __init__(self, channels):
        """
        Args:
            channels: Number of channels per branch
        """
        super().__init__()
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, rgb_feat, ir_feat):
        """
        Args:
            rgb_feat: RGB features (B, C, H, W)
            ir_feat: IR features (B, C, H, W)
        Returns:
            Fused features (B, C, H, W)
        """
        concat = torch.cat([rgb_feat, ir_feat], dim=1)
        return self.fusion_conv(concat)


class AdaptiveFusion(nn.Module):
    """
    Adaptive Fusion combining channel and spatial attention.

    Best of both worlds: learns both which channels and which spatial
    regions should prioritize each modality.
    """

    def __init__(self, channels, reduction=16, kernel_size=7):
        """
        Args:
            channels: Number of channels per branch
            reduction: Channel attention reduction ratio
            kernel_size: Spatial attention kernel size
        """
        super().__init__()
        self.channel_attn = ChannelAttentionFusion(channels, reduction)
        self.spatial_attn = SpatialAttentionFusion(channels, kernel_size)

        # Learnable combination weight
        self.weight = nn.Parameter(torch.tensor(0.5))

    def forward(self, rgb_feat, ir_feat):
        """
        Args:
            rgb_feat: RGB features (B, C, H, W)
            ir_feat: IR features (B, C, H, W)
        Returns:
            Fused features (B, C, H, W)
        """
        channel_fused = self.channel_attn(rgb_feat, ir_feat)
        spatial_fused = self.spatial_attn(rgb_feat, ir_feat)

        # Weighted combination
        weight = torch.sigmoid(self.weight)
        fused = weight * channel_fused + (1 - weight) * spatial_fused

        return fused


# Factory function for creating fusion modules
def get_fusion_module(fusion_type, channels, **kwargs):
    """
    Factory function to create fusion modules.

    Args:
        fusion_type: One of ['channel_attention', 'spatial_attention',
                            'cross_modal', 'mlp', 'concat', 'adaptive']
        channels: Number of channels for the fusion layer
        **kwargs: Additional arguments passed to the module

    Returns:
        Fusion module instance
    """
    fusion_modules = {
        'channel_attention': ChannelAttentionFusion,
        'spatial_attention': SpatialAttentionFusion,
        'cross_modal': CrossModalAttention,
        'mlp': MLPFusion,
        'concat': ConcatFusion,
        'adaptive': AdaptiveFusion,
    }

    if fusion_type not in fusion_modules:
        raise ValueError(f"Unknown fusion type: {fusion_type}. "
                        f"Available: {list(fusion_modules.keys())}")

    return fusion_modules[fusion_type](channels, **kwargs)


# Test function
if __name__ == "__main__":
    print("Testing Fusion Modules...")
    print("=" * 60)

    # Test dimensions (matching YOLOv8n at different scales)
    test_configs = [
        ("P3", 64, 80, 80),   # P3 level
        ("P4", 128, 40, 40),  # P4 level
        ("P5", 256, 20, 20),  # P5 level
    ]

    fusion_types = ['channel_attention', 'spatial_attention', 'mlp', 'concat', 'adaptive']

    for level, channels, h, w in test_configs:
        print(f"\n{level} Level (C={channels}, H={h}, W={w}):")
        rgb = torch.randn(2, channels, h, w)
        ir = torch.randn(2, channels, h, w)

        for ftype in fusion_types:
            module = get_fusion_module(ftype, channels)
            out = module(rgb, ir)
            params = sum(p.numel() for p in module.parameters())
            print(f"  {ftype:20s}: output={tuple(out.shape)}, params={params:,}")

    # Test cross-modal attention separately (requires divisible channels)
    print("\nCross-Modal Attention (channels must be divisible by num_heads):")
    for level, channels, h, w in [("P3", 64, 80, 80), ("P4", 128, 40, 40)]:
        rgb = torch.randn(2, channels, h, w)
        ir = torch.randn(2, channels, h, w)
        module = CrossModalAttention(channels, num_heads=4)
        out = module(rgb, ir)
        params = sum(p.numel() for p in module.parameters())
        print(f"  {level}: output={tuple(out.shape)}, params={params:,}")

    print("\n" + "=" * 60)
    print("All fusion modules tested successfully!")
