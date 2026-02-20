"""
Mid-Level Fusion YOLOv8n Model
==============================
Dual-branch architecture with independent RGB and IR backbones,
mid-level feature fusion at P3/P4/P5, and shared PAFPN neck.

Architecture:
    RGB Image -> RGB Backbone -> P3_rgb, P4_rgb, P5_rgb
    IR Image  -> IR Backbone  -> P3_ir,  P4_ir,  P5_ir
                                      |
                            Fusion Modules (per level)
                                      |
                            P3_fused, P4_fused, P5_fused
                                      |
                                PAFPN Neck
                                      |
                              Detection Head
"""

import torch
import torch.nn as nn
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
from copy import deepcopy

from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils import LOGGER

# Import fusion modules
import sys
FILE = Path(__file__).resolve()
if str(FILE.parent) not in sys.path:
    sys.path.insert(0, str(FILE.parent))

from fusion_modules import get_fusion_module


class YOLOv8Backbone(nn.Module):
    """
    Extracts the backbone portion of YOLOv8 and returns multi-scale features.

    Returns features at P3 (stride 8), P4 (stride 16), P5 (stride 32).
    """

    def __init__(self, model: DetectionModel, feature_indices: Tuple[int, int, int] = (4, 6, 9)):
        """
        Args:
            model: Full YOLOv8 DetectionModel
            feature_indices: Layer indices for P3, P4, P5 features
                            Default (4, 6, 9) for standard YOLOv8n backbone
        """
        super().__init__()
        self.feature_indices = feature_indices

        # Extract backbone layers (layers 0-9 for YOLOv8)
        # Note: model.model is the Sequential of all layers
        self.backbone_layers = nn.ModuleList()
        for i in range(max(feature_indices) + 1):
            self.backbone_layers.append(deepcopy(model.model[i]))

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Forward pass through backbone, collecting multi-scale features.

        Args:
            x: Input tensor (B, C, H, W)

        Returns:
            Dictionary with 'p3', 'p4', 'p5' features
        """
        features = {}
        idx_to_name = {
            self.feature_indices[0]: 'p3',
            self.feature_indices[1]: 'p4',
            self.feature_indices[2]: 'p5',
        }

        for i, layer in enumerate(self.backbone_layers):
            x = layer(x)
            if i in idx_to_name:
                features[idx_to_name[i]] = x

        return features


class PAFPNNeck(nn.Module):
    """
    Path Aggregation Feature Pyramid Network neck.

    Extracted from YOLOv8 head layers (upsample, concat, C2f blocks).
    Takes fused P3, P4, P5 features and outputs detection-ready features.
    """

    def __init__(self, model: DetectionModel, neck_start: int = 10):
        """
        Args:
            model: Full YOLOv8 DetectionModel
            neck_start: Starting layer index for neck (10 for standard YOLOv8)
        """
        super().__init__()

        # Extract head layers (everything after backbone, excluding Detect)
        self.neck_layers = nn.ModuleList()
        self.save_indices = []

        # For YOLOv8n, neck layers are 10-21, Detect is 22
        # We need to handle the 'from' connections properly
        for i in range(neck_start, len(model.model) - 1):
            self.neck_layers.append(deepcopy(model.model[i]))

        # Store the original model's save list for reference
        self.model_stride = model.stride

    def forward(self, p3: torch.Tensor, p4: torch.Tensor, p5: torch.Tensor) -> List[torch.Tensor]:
        """
        Forward through PAFPN neck.

        This is a simplified forward that handles the standard YOLOv8 neck structure.
        For custom neck structures, this may need modification.

        Args:
            p3: P3 features (stride 8)
            p4: P4 features (stride 16)
            p5: P5 features (stride 32)

        Returns:
            List of detection features [det_p3, det_p4, det_p5]
        """
        # YOLOv8 neck structure (layers 10-21):
        # 10: Upsample
        # 11: Concat with P4
        # 12: C2f
        # 13: Upsample
        # 14: Concat with P3
        # 15: C2f (P3 output)
        # 16: Conv downsample
        # 17: Concat with 12
        # 18: C2f (P4 output)
        # 19: Conv downsample
        # 20: Concat with P5
        # 21: C2f (P5 output)

        # This requires manual handling of the save/concat operations
        # We'll trace through with explicit connections

        outputs = {}
        x = p5  # Start from P5

        # Layer 10: Upsample P5
        x = self.neck_layers[0](x)  # Upsample

        # Layer 11: Concat with P4
        x = torch.cat([x, p4], dim=1)

        # Layer 12: C2f
        x = self.neck_layers[2](x)
        feat_12 = x  # Save for later concat

        # Layer 13: Upsample
        x = self.neck_layers[3](x)

        # Layer 14: Concat with P3
        x = torch.cat([x, p3], dim=1)

        # Layer 15: C2f -> P3 detection output
        x = self.neck_layers[5](x)
        det_p3 = x

        # Layer 16: Conv downsample
        x = self.neck_layers[6](x)

        # Layer 17: Concat with feat_12
        x = torch.cat([x, feat_12], dim=1)

        # Layer 18: C2f -> P4 detection output
        x = self.neck_layers[8](x)
        det_p4 = x

        # Layer 19: Conv downsample
        x = self.neck_layers[9](x)

        # Layer 20: Concat with P5
        x = torch.cat([x, p5], dim=1)

        # Layer 21: C2f -> P5 detection output
        x = self.neck_layers[11](x)
        det_p5 = x

        return [det_p3, det_p4, det_p5]


class MidFusionYOLOv8(nn.Module):
    """
    Mid-Level Fusion YOLOv8 Model.

    Dual-branch architecture with:
    - Independent RGB backbone (initialized from pre-trained RGB weights)
    - Independent IR backbone (initialized from pre-trained IR weights)
    - Learnable fusion modules at P3, P4, P5 levels
    - Shared PAFPN neck
    - Detection head
    """

    def __init__(
        self,
        nc: int = 7,
        fusion_type: str = 'channel_attention',
        rgb_weights: Optional[str] = None,
        ir_weights: Optional[str] = None,
        base_yaml: str = 'yolov8n.yaml',
    ):
        """
        Args:
            nc: Number of classes
            fusion_type: Type of fusion module ('channel_attention', 'spatial_attention',
                        'cross_modal', 'mlp', 'concat', 'adaptive')
            rgb_weights: Path to pre-trained RGB model weights
            ir_weights: Path to pre-trained IR model weights
            base_yaml: Base YOLOv8 YAML for architecture (default yolov8n.yaml)
        """
        super().__init__()
        self.nc = nc
        self.fusion_type = fusion_type

        # Create args for v8DetectionLoss compatibility
        from types import SimpleNamespace
        self.args = SimpleNamespace(
            box=7.5,   # box loss gain
            cls=0.5,   # cls loss gain
            dfl=1.5,   # dfl loss gain
        )

        LOGGER.info(f"Building MidFusionYOLOv8 with fusion_type={fusion_type}")

        # Build base model for architecture reference
        base_model = DetectionModel(base_yaml, nc=nc, verbose=False)

        # Get channel dimensions from base model
        # YOLOv8n: P3=64, P4=128, P5=256 (after width scaling)
        self.p3_channels = self._get_layer_channels(base_model, 4)
        self.p4_channels = self._get_layer_channels(base_model, 6)
        self.p5_channels = self._get_layer_channels(base_model, 9)

        LOGGER.info(f"Channel dims - P3: {self.p3_channels}, P4: {self.p4_channels}, P5: {self.p5_channels}")

        # Create RGB backbone (3-channel input)
        self.rgb_backbone = YOLOv8Backbone(base_model)
        if rgb_weights:
            self._load_backbone_weights(self.rgb_backbone, rgb_weights, "RGB")

        # Create IR backbone (3-channel input - grayscale repeated 3x)
        # Both backbones use standard 3-channel input since IR model was trained with 3-channel grayscale
        ir_base_model = DetectionModel(base_yaml, nc=nc, verbose=False)
        self.ir_backbone = YOLOv8Backbone(ir_base_model)

        if ir_weights:
            self._load_backbone_weights(self.ir_backbone, ir_weights, "IR")

        # Create fusion modules for each level
        self.fusion_p3 = get_fusion_module(fusion_type, self.p3_channels)
        self.fusion_p4 = get_fusion_module(fusion_type, self.p4_channels)
        self.fusion_p5 = get_fusion_module(fusion_type, self.p5_channels)

        # Create shared neck
        self.neck = PAFPNNeck(base_model)

        # Create detection head
        self.detect = deepcopy(base_model.model[-1])

        # Store stride info
        self.stride = base_model.stride
        self.names = {i: f'class_{i}' for i in range(nc)}

    def _get_layer_channels(self, model: DetectionModel, layer_idx: int) -> int:
        """Get output channels of a specific layer."""
        layer = model.model[layer_idx]
        if hasattr(layer, 'cv2'):  # C2f module
            return layer.cv2.conv.out_channels
        elif hasattr(layer, 'conv'):  # Conv module
            return layer.conv.out_channels
        elif hasattr(layer, 'cv1'):  # SPPF
            return layer.cv2.conv.out_channels
        else:
            raise ValueError(f"Cannot determine channels for layer {layer_idx}")

    def _load_backbone_weights(
        self,
        backbone: YOLOv8Backbone,
        weights_path: str,
        name: str,
    ):
        """Load pre-trained weights into backbone."""
        LOGGER.info(f"Loading {name} backbone weights from {weights_path}")

        ckpt = torch.load(weights_path, map_location='cpu')
        if 'model' in ckpt:
            state_dict = ckpt['model'].state_dict() if hasattr(ckpt['model'], 'state_dict') else ckpt['model']
        else:
            state_dict = ckpt

        # Map weights to backbone layers
        backbone_dict = backbone.state_dict()
        loaded_keys = []

        for key in backbone_dict.keys():
            # Convert backbone key to source model key
            # backbone_layers.X.Y -> model.X.Y
            src_key = key.replace('backbone_layers.', 'model.')

            if src_key in state_dict:
                src_tensor = state_dict[src_key]
                tgt_tensor = backbone_dict[key]

                if src_tensor.shape == tgt_tensor.shape:
                    backbone_dict[key] = src_tensor
                    loaded_keys.append(key)
                else:
                    LOGGER.warning(f"Shape mismatch for {key}: src={src_tensor.shape}, tgt={tgt_tensor.shape}")

        backbone.load_state_dict(backbone_dict, strict=False)
        LOGGER.info(f"Loaded {len(loaded_keys)}/{len(backbone_dict)} keys for {name} backbone")

    def forward(self, rgb: torch.Tensor, ir: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for training/inference.

        Args:
            rgb: RGB input tensor (B, 3, H, W)
            ir: IR input tensor (B, 3, H, W) - grayscale repeated 3x

        Returns:
            Detection outputs
        """
        # Ensure IR is 3-channel (repeat grayscale if needed)
        if ir.shape[1] == 1:
            ir = ir.repeat(1, 3, 1, 1)

        # Extract features from both backbones
        rgb_feats = self.rgb_backbone(rgb)
        ir_feats = self.ir_backbone(ir)

        # Fuse features at each level
        p3_fused = self.fusion_p3(rgb_feats['p3'], ir_feats['p3'])
        p4_fused = self.fusion_p4(rgb_feats['p4'], ir_feats['p4'])
        p5_fused = self.fusion_p5(rgb_feats['p5'], ir_feats['p5'])

        # Pass through neck
        neck_outputs = self.neck(p3_fused, p4_fused, p5_fused)

        # Detection head
        return self.detect(neck_outputs)

    def freeze_backbones(self):
        """Freeze both backbones for Phase 1 training."""
        for param in self.rgb_backbone.parameters():
            param.requires_grad = False
        for param in self.ir_backbone.parameters():
            param.requires_grad = False
        LOGGER.info("Backbones frozen (requires_grad=False)")

    def unfreeze_backbones(self):
        """Unfreeze backbones for Phase 2 training."""
        for param in self.rgb_backbone.parameters():
            param.requires_grad = True
        for param in self.ir_backbone.parameters():
            param.requires_grad = True
        LOGGER.info("Backbones unfrozen (requires_grad=True)")

    def get_trainable_params(self) -> Dict[str, int]:
        """Get count of trainable parameters by component."""
        counts = {
            'rgb_backbone': sum(p.numel() for p in self.rgb_backbone.parameters() if p.requires_grad),
            'ir_backbone': sum(p.numel() for p in self.ir_backbone.parameters() if p.requires_grad),
            'fusion_p3': sum(p.numel() for p in self.fusion_p3.parameters() if p.requires_grad),
            'fusion_p4': sum(p.numel() for p in self.fusion_p4.parameters() if p.requires_grad),
            'fusion_p5': sum(p.numel() for p in self.fusion_p5.parameters() if p.requires_grad),
            'neck': sum(p.numel() for p in self.neck.parameters() if p.requires_grad),
            'detect': sum(p.numel() for p in self.detect.parameters() if p.requires_grad),
        }
        counts['total'] = sum(counts.values())
        return counts

    def fuse(self):
        """Placeholder for model fusion (not implemented for mid-fusion)."""
        return self

    @property
    def model(self):
        """
        Property for compatibility with v8DetectionLoss.
        Returns a list-like object where model[-1] is the Detect head.
        """
        # Return a simple list with detect as last element
        # v8DetectionLoss accesses model.model[-1] to get the Detect head
        return [self.rgb_backbone, self.ir_backbone, self.neck, self.detect]


class MidFusionWrapper(nn.Module):
    """
    Wrapper to make MidFusionYOLOv8 compatible with Ultralytics trainer.

    Handles 6-channel input (RGB + IR_3ch) by splitting into two 3-channel tensors.
    """

    def __init__(self, model: MidFusionYOLOv8):
        super().__init__()
        self.model = model
        self.stride = model.stride
        self.names = model.names
        self.nc = model.nc

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward that accepts 6-channel input (for compatibility).

        Args:
            x: Input tensor (B, 6, H, W) where channels are [R, G, B, IR, IR, IR]

        Returns:
            Detection outputs
        """
        if x.shape[1] == 6:
            rgb = x[:, :3, :, :]
            ir = x[:, 3:6, :, :]
        elif x.shape[1] == 4:
            # Legacy 4-channel: [R, G, B, IR_gray]
            rgb = x[:, :3, :, :]
            ir = x[:, 3:4, :, :].repeat(1, 3, 1, 1)  # Repeat grayscale to 3ch
        else:
            raise ValueError(f"Expected 6 channels (RGB+IR_3ch), got {x.shape[1]}")

        return self.model(rgb, ir)


# Convenience function for creating model
def create_mid_fusion_model(
    nc: int = 7,
    fusion_type: str = 'channel_attention',
    rgb_weights: Optional[str] = None,
    ir_weights: Optional[str] = None,
    wrap_for_trainer: bool = True,
) -> Union[MidFusionYOLOv8, MidFusionWrapper]:
    """
    Factory function to create mid-fusion model.

    Args:
        nc: Number of classes
        fusion_type: Type of fusion ('channel_attention', 'mlp', etc.)
        rgb_weights: Path to pre-trained RGB weights
        ir_weights: Path to pre-trained IR weights
        wrap_for_trainer: If True, wrap model for Ultralytics trainer compatibility

    Returns:
        MidFusionYOLOv8 or MidFusionWrapper model
    """
    model = MidFusionYOLOv8(
        nc=nc,
        fusion_type=fusion_type,
        rgb_weights=rgb_weights,
        ir_weights=ir_weights,
    )

    if wrap_for_trainer:
        return MidFusionWrapper(model)
    return model


# Test
if __name__ == "__main__":
    print("Testing MidFusionYOLOv8 Model...")
    print("=" * 60)

    # Test without pre-trained weights
    model = MidFusionYOLOv8(nc=7, fusion_type='channel_attention')

    # Test forward pass (both RGB and IR are 3-channel)
    rgb = torch.randn(2, 3, 640, 640)
    ir = torch.randn(2, 3, 640, 640)  # IR as 3-channel (grayscale repeated)

    print("\nForward pass test:")
    with torch.no_grad():
        output = model(rgb, ir)

    if isinstance(output, (list, tuple)):
        for i, out in enumerate(output):
            print(f"  Output {i}: {out.shape}")
    else:
        print(f"  Output: {output.shape}")

    # Test parameter counts
    print("\nParameter counts:")
    counts = model.get_trainable_params()
    for name, count in counts.items():
        print(f"  {name}: {count:,}")

    # Test freezing
    print("\nTesting backbone freezing:")
    model.freeze_backbones()
    frozen_counts = model.get_trainable_params()
    print(f"  Trainable params after freeze: {frozen_counts['total']:,}")

    model.unfreeze_backbones()
    unfrozen_counts = model.get_trainable_params()
    print(f"  Trainable params after unfreeze: {unfrozen_counts['total']:,}")

    # Test wrapper
    print("\nTesting MidFusionWrapper (6-channel input: RGB + IR_3ch):")
    wrapped_model = MidFusionWrapper(model)
    fused_input = torch.randn(2, 6, 640, 640)
    with torch.no_grad():
        wrapped_output = wrapped_model(fused_input)
    print(f"  Wrapper output shape: {wrapped_output[0].shape if isinstance(wrapped_output, (list, tuple)) else wrapped_output.shape}")

    print("\n" + "=" * 60)
    print("Model tests passed!")
