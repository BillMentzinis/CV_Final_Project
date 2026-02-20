"""
Mid-Level Fusion YOLOv8 Training with Ultralytics Pipeline
===========================================================
Uses Ultralytics' optimized training and validation for proper fast mAP computation.

This approach wraps our dual-backbone mid-fusion model to work with Ultralytics'
DetectionTrainer/DetectionValidator, providing:
- Proper mAP50/mAP50-95 validation (fast, optimized C++ operations)
- Full augmentation pipeline
- Two-phase training (frozen backbones -> full fine-tuning)

Usage:
    python train_mid_fusion_ultralytics.py --fusion-type mlp --phase1-epochs 30 --phase2-epochs 100
"""

import argparse
import sys
import warnings
from pathlib import Path
from datetime import datetime
from typing import Dict, Optional

warnings.filterwarnings('ignore')

import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
import numpy as np
import cv2

from ultralytics.models.yolo.detect import DetectionTrainer, DetectionValidator
from ultralytics.data.dataset import YOLODataset
from ultralytics.utils import LOGGER
from ultralytics.cfg import DEFAULT_CFG
from ultralytics.utils.loss import v8DetectionLoss

# Add project paths
FILE = Path(__file__).resolve()
ROOT = FILE.parent
PROJECT_ROOT = FILE.parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Local imports
from mid_fusion_model import MidFusionYOLOv8

# =============================================================================
# CONFIGURATION
# =============================================================================

DATASET_ROOT = PROJECT_ROOT / "Datasets" / "RGBT-Tiny_YOLO_rgb_ir"
RGB_ROOT = DATASET_ROOT / "rgb"
IR_ROOT = DATASET_ROOT / "ir"
OUTPUT_DIR = PROJECT_ROOT / "runs" / "mid_fusion"

# Default pre-trained weights
DEFAULT_RGB_WEIGHTS = PROJECT_ROOT / "runs" / "yolov8n_rgb_scratch_v2" / "weights" / "best.pt"
DEFAULT_IR_WEIGHTS = PROJECT_ROOT / "runs" / "yolov8n_ir_scratch" / "weights" / "best.pt"

# Use the fusion dataset yaml (points to RGB, we'll handle IR separately)
DATA_YAML = ROOT.parent / "fusion" / "fusion_dataset.yaml"

# Class info
NC = 7
CLASS_NAMES = ['ship', 'car', 'cyclist', 'pedestrian', 'bus', 'drone', 'plane']

# Global IR root
_IR_ROOT = None


# =============================================================================
# CHANNEL-AWARE HSV AUGMENTATION
# =============================================================================

class ChannelAwareHSV:
    """HSV augmentation that only touches RGB channels (0:3).
    IR channels (3+) receive brightness-only variation (vgain).
    Replaces Ultralytics RandomHSV for multi-channel fusion inputs."""

    def __init__(self, hgain=0.015, sgain=0.7, vgain=0.4):
        self.hgain = hgain
        self.sgain = sgain
        self.vgain = vgain

    def __call__(self, labels):
        img = labels["img"]  # HWC uint8 numpy
        if img.shape[2] >= 3:
            r = np.random.uniform(-1, 1, 3) * [self.hgain, self.sgain, self.vgain] + 1
            hue, sat, val = cv2.split(cv2.cvtColor(img[:, :, :3], cv2.COLOR_BGR2HSV))
            dtype = img.dtype
            x = np.arange(0, 256, dtype=r.dtype)
            lut_hue = ((x * r[0]) % 180).astype(dtype)
            lut_sat = np.clip(x * r[1], 0, 255).astype(dtype)
            lut_val = np.clip(x * r[2], 0, 255).astype(dtype)
            hsv_out = cv2.merge((cv2.LUT(hue, lut_hue), cv2.LUT(sat, lut_sat), cv2.LUT(val, lut_val)))
            img[:, :, :3] = cv2.cvtColor(hsv_out, cv2.COLOR_HSV2BGR)
        if img.shape[2] > 3:
            v = np.random.uniform(1 - self.vgain, 1 + self.vgain)
            img[:, :, 3:] = np.clip(img[:, :, 3:].astype(np.float32) * v, 0, 255).astype(img.dtype)
        labels["img"] = img
        return labels


# =============================================================================
# CUSTOM DATASET - 6-channel (RGB 3ch + IR 3ch)
# =============================================================================

class MidFusionYOLODataset(YOLODataset):
    """
    Custom YOLO dataset that loads paired RGB+IR images as 6-channel tensors.
    RGB: 3 channels, IR: 3 channels (grayscale repeated or loaded as-is).
    """

    def __init__(self, *args, ir_root=None, **kwargs):
        self.ir_root = Path(ir_root) if ir_root else None
        super().__init__(*args, **kwargs)
        LOGGER.info(f"Mid-fusion dataset initialized with IR root: {self.ir_root}")

    def load_image(self, i, rect_mode=True):
        """Load RGB and IR images, combine into 6-channel."""
        im = self.ims[i]
        if im is None:
            im_file = self.im_files[i]
            im, hw_orig, hw_resized = self._load_fused_image(im_file, rect_mode)

            self.ims[i] = im
            self.im_hw0[i] = hw_orig
            self.im_hw[i] = hw_resized

            if self.augment:
                self.buffer.append(i)
                if len(self.buffer) >= self.max_buffer_length:
                    j = self.buffer.pop(0)
                    if self.cache != "ram":
                        self.ims[j], self.im_hw0[j], self.im_hw[j] = None, None, None

        return self.ims[i], self.im_hw0[i], self.im_hw[i]

    def _load_fused_image(self, im_file, rect_mode=True):
        """Load and fuse RGB + IR images into 6 channels."""
        # Load RGB image (BGR format from cv2)
        im = cv2.imread(im_file)
        if im is None:
            raise FileNotFoundError(f"Image not found: {im_file}")

        h0, w0 = im.shape[:2]

        # Load corresponding IR image (as 3-channel)
        ir_im = self._load_ir_image(im_file, (h0, w0))

        # Resize if needed
        r = self.imgsz / max(h0, w0)
        if r != 1:
            interp = cv2.INTER_LINEAR if r > 1 else cv2.INTER_AREA
            new_size = (int(w0 * r), int(h0 * r))
            im = cv2.resize(im, new_size, interpolation=interp)
            ir_im = cv2.resize(ir_im, new_size, interpolation=interp)

        # Ensure dimensions match
        if ir_im.shape[:2] != im.shape[:2]:
            ir_im = cv2.resize(ir_im, (im.shape[1], im.shape[0]))

        # Stack BGR + IR into 6 channels (BGR_3 + IR_3)
        fused = np.dstack([im, ir_im])  # (H, W, 6)

        return fused, (h0, w0), fused.shape[:2]

    def _load_ir_image(self, rgb_path, shape):
        """Load corresponding IR image as 3-channel."""
        if self.ir_root is None:
            return np.zeros((*shape, 3), dtype=np.uint8)

        filename = Path(rgb_path).name
        rgb_path_str = str(rgb_path)

        if '/train/' in rgb_path_str or '\\train\\' in rgb_path_str:
            ir_path = self.ir_root / "train" / "images" / filename
        elif '/val/' in rgb_path_str or '\\val\\' in rgb_path_str:
            ir_path = self.ir_root / "val" / "images" / filename
        else:
            ir_path = self.ir_root / "train" / "images" / filename
            if not ir_path.exists():
                ir_path = self.ir_root / "val" / "images" / filename

        ir_im = cv2.imread(str(ir_path))
        if ir_im is None:
            # Try grayscale and convert to 3-channel
            ir_gray = cv2.imread(str(ir_path), cv2.IMREAD_GRAYSCALE)
            if ir_gray is not None:
                ir_im = cv2.cvtColor(ir_gray, cv2.COLOR_GRAY2BGR)
            else:
                LOGGER.warning(f"IR image not found: {ir_path}, using zeros")
                return np.zeros((*shape, 3), dtype=np.uint8)

        return ir_im

    def build_transforms(self, hyp=None):
        """Override to replace RandomHSV with ChannelAwareHSV for 6-channel images."""
        from ultralytics.data.augment import RandomHSV
        transforms = super().build_transforms(hyp)
        hgain = hyp.hsv_h if hyp and hasattr(hyp, 'hsv_h') else 0.015
        sgain = hyp.hsv_s if hyp and hasattr(hyp, 'hsv_s') else 0.7
        vgain = hyp.hsv_v if hyp and hasattr(hyp, 'hsv_v') else 0.4
        custom = ChannelAwareHSV(hgain=hgain, sgain=sgain, vgain=vgain)
        self._replace_transform(transforms, RandomHSV, custom)
        return transforms

    @staticmethod
    def _replace_transform(compose, target_cls, replacement):
        """Recursively replace all instances of target_cls in a Compose tree."""
        if not hasattr(compose, 'transforms'):
            return
        for i, t in enumerate(compose.transforms):
            if isinstance(t, target_cls):
                compose.transforms[i] = replacement
            elif hasattr(t, 'transforms'):
                MidFusionYOLODataset._replace_transform(t, target_cls, replacement)


# =============================================================================
# MID-FUSION MODEL WRAPPER
# =============================================================================

class MidFusionModelWrapper(nn.Module):
    """
    Wrapper that makes MidFusionYOLOv8 compatible with Ultralytics trainer.
    Takes 6-channel input (RGB_3 + IR_3), splits internally.
    """

    def __init__(self, mid_fusion_model: MidFusionYOLOv8):
        super().__init__()
        self.mid_fusion = mid_fusion_model

        # Copy required attributes for Ultralytics compatibility
        self.nc = mid_fusion_model.nc
        self.names = {i: name for i, name in enumerate(CLASS_NAMES)}
        self.args = mid_fusion_model.args

        # Get stride from detect head
        if hasattr(mid_fusion_model, 'detect'):
            self.stride = mid_fusion_model.detect.stride
        else:
            self.stride = torch.tensor([8., 16., 32.])

        # Required by AutoBackend during final validation
        self.yaml = {'channels': 6, 'nc': self.nc}

    def forward(self, x, *args, **kwargs):
        """Forward pass: handles both batch dict (training) and tensor (inference)."""
        if isinstance(x, dict):
            # Training mode: trainer passes full batch dict
            return self.loss(x, *args, **kwargs)
        # Inference mode: x is a 6-ch image tensor
        rgb = x[:, :3, :, :]
        ir = x[:, 3:6, :, :]
        return self.mid_fusion(rgb, ir)

    def loss(self, batch, preds=None):
        """Compute loss from batch dict (called during training)."""
        if preds is None:
            imgs = batch['img']
            rgb = imgs[:, :3, :, :]
            ir = imgs[:, 3:6, :, :]
            preds = self.mid_fusion(rgb, ir)
        if not hasattr(self, 'criterion'):
            self.criterion = self.init_criterion()
        return self.criterion(preds, batch)

    @property
    def model(self):
        """Property for v8DetectionLoss compatibility (model[-1] = Detect head)."""
        return self.mid_fusion.model

    def init_criterion(self):
        """Initialize loss function (called by Ultralytics trainer)."""
        return v8DetectionLoss(self)

    def fuse(self, verbose=False):
        """Placeholder for model fusion (required by trainer)."""
        return self

    def freeze_backbones(self):
        self.mid_fusion.freeze_backbones()

    def unfreeze_backbones(self):
        self.mid_fusion.unfreeze_backbones()

    def get_trainable_params(self):
        return self.mid_fusion.get_trainable_params()


# =============================================================================
# CUSTOM TRAINER AND VALIDATOR
# =============================================================================

class MidFusionDetectionTrainer(DetectionTrainer):
    """Custom trainer for mid-level fusion with 6-channel input."""

    def __init__(self, cfg=DEFAULT_CFG, overrides=None, _callbacks=None,
                 mid_fusion_model=None, phase="phase1"):
        # Store model before calling super
        self._mid_fusion_model = mid_fusion_model
        self._phase = phase

        super().__init__(cfg, overrides, _callbacks)

        self.ir_root = _IR_ROOT
        LOGGER.info(f"Mid-fusion trainer initialized ({phase}) with IR root: {self.ir_root}")

    def _setup_train(self, *args, **kwargs):
        """Override to re-freeze backbones after Ultralytics' default setup unfreezes them."""
        super()._setup_train(*args, **kwargs)
        # Ultralytics trainer unfreezes all layers by default.
        # Re-apply our freeze for phase1.
        if self._phase == "phase1" and hasattr(self.model, 'freeze_backbones'):
            self.model.freeze_backbones()
            LOGGER.info("Re-froze backbones after trainer setup (Phase 1)")

    def get_model(self, cfg=None, weights=None, verbose=True):
        """Return our pre-built mid-fusion model wrapped for compatibility."""
        if self._mid_fusion_model is not None:
            model = MidFusionModelWrapper(self._mid_fusion_model)
            model = model.to(self.device)
            return model

        # Fallback: build fresh model
        model = MidFusionYOLOv8(
            nc=NC,
            fusion_type='mlp',
            rgb_weights=str(DEFAULT_RGB_WEIGHTS) if DEFAULT_RGB_WEIGHTS.exists() else None,
            ir_weights=str(DEFAULT_IR_WEIGHTS) if DEFAULT_IR_WEIGHTS.exists() else None,
        )
        wrapped = MidFusionModelWrapper(model)
        wrapped = wrapped.to(self.device)
        return wrapped

    def build_dataset(self, img_path, mode="train", batch=None):
        """Build 6-channel fusion dataset."""
        gs = max(int(self.model.stride.max() if hasattr(self.model, 'stride') else 32), 32)

        ir_root = self.ir_root
        if ir_root is None:
            img_path_str = str(img_path)
            if 'rgb' in img_path_str:
                ir_base = img_path_str.replace('/rgb/', '/ir/').replace('\\rgb\\', '\\ir\\')
                ir_root = Path(ir_base).parent.parent

        return MidFusionYOLODataset(
            img_path=img_path,
            imgsz=self.args.imgsz,
            batch_size=batch,
            augment=mode == "train",
            hyp=self.args,
            rect=self.args.rect or mode == "val",
            cache=self.args.cache or None,
            single_cls=self.args.single_cls or False,
            stride=gs,
            pad=0.0 if mode == "train" else 0.5,
            prefix=f"{mode}: ",
            task=self.args.task,
            classes=self.args.classes,
            data=self.data,
            fraction=self.args.fraction if mode == "train" else 1.0,
            ir_root=ir_root,
        )

    def get_validator(self):
        """Return validator with 6-channel support."""
        self.loss_names = "box_loss", "cls_loss", "dfl_loss"
        return MidFusionDetectionValidator(
            self.test_loader,
            save_dir=self.save_dir,
            args=self.args,
            _callbacks=self.callbacks,
            ir_root=self.ir_root,
        )

    def final_eval(self):
        """Skip default final_eval which reloads model through AutoBackend.
        Per-epoch validation already provides proper metrics."""
        LOGGER.info("Skipping final_eval (per-epoch validation already computed proper mAP)")


class MidFusionDetectionValidator(DetectionValidator):
    """Validator for 6-channel mid-fusion model."""

    def __init__(self, *args, ir_root=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.ir_root = ir_root

    def build_dataset(self, img_path, mode="val", batch=None):
        """Build 6-channel validation dataset."""
        gs = max(int(self.model.stride.max() if hasattr(self.model, 'stride') else 32), 32)

        ir_root = self.ir_root
        if ir_root is None:
            img_path_str = str(img_path)
            if 'rgb' in img_path_str:
                ir_base = img_path_str.replace('/rgb/', '/ir/').replace('\\rgb\\', '\\ir\\')
                ir_root = Path(ir_base).parent.parent

        return MidFusionYOLODataset(
            img_path=img_path,
            imgsz=self.args.imgsz,
            batch_size=batch,
            augment=False,
            hyp=self.args,
            rect=True,
            cache=self.args.cache or None,
            single_cls=self.args.single_cls or False,
            stride=gs,
            pad=0.5,
            prefix="val: ",
            task=self.args.task,
            classes=self.args.classes,
            data=self.data,
            ir_root=ir_root,
        )


# =============================================================================
# ARGUMENT PARSER
# =============================================================================

def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Train Mid-Level Fusion YOLOv8 (Ultralytics)')

    # Model
    parser.add_argument('--fusion-type', type=str, default='mlp',
                       choices=['channel_attention', 'spatial_attention', 'cross_modal',
                               'mlp', 'concat', 'adaptive'],
                       help='Type of fusion module')
    parser.add_argument('--rgb-weights', type=str, default=str(DEFAULT_RGB_WEIGHTS),
                       help='Pre-trained RGB model weights')
    parser.add_argument('--ir-weights', type=str, default=str(DEFAULT_IR_WEIGHTS),
                       help='Pre-trained IR model weights')

    # Dataset
    parser.add_argument('--data', type=str, default=str(DATA_YAML),
                       help='Dataset YAML path')
    parser.add_argument('--ir-root', type=str, default=str(IR_ROOT),
                       help='IR images root directory')
    parser.add_argument('--imgsz', type=int, default=640,
                       help='Input image size')

    # Training - Phase 1 (Frozen Backbones)
    parser.add_argument('--phase1-epochs', type=int, default=30,
                       help='Phase 1 epochs (frozen backbones)')
    parser.add_argument('--phase1-lr', type=float, default=0.01,
                       help='Phase 1 learning rate')
    parser.add_argument('--skip-phase1', action='store_true',
                       help='Skip phase 1, train full model from start')
    parser.add_argument('--phase1-weights', type=str, default=None,
                       help='Path to Phase 1 best.pt checkpoint (used when skipping Phase 1)')

    # Training - Phase 2 (Full Fine-tuning)
    parser.add_argument('--phase2-epochs', type=int, default=200,
                       help='Phase 2 epochs (full fine-tuning)')
    parser.add_argument('--phase2-lr', type=float, default=0.001,
                       help='Phase 2 learning rate')

    # Training - General
    parser.add_argument('--batch', type=int, default=8,
                       help='Batch size')
    parser.add_argument('--workers', type=int, default=2,
                       help='Dataloader workers')
    parser.add_argument('--device', type=str, default='0',
                       help='CUDA device')
    parser.add_argument('--optimizer', type=str, default='SGD',
                       choices=['SGD', 'Adam', 'AdamW'],
                       help='Optimizer')
    parser.add_argument('--patience', type=int, default=50,
                       help='Early stopping patience')

    # Output
    parser.add_argument('--project', type=str, default=str(OUTPUT_DIR),
                       help='Output project directory')
    parser.add_argument('--name', type=str, default='',
                       help='Run name (auto-generated if empty)')
    parser.add_argument('--exist-ok', action='store_true',
                       help='Allow overwriting existing run')

    return parser.parse_args()


# =============================================================================
# MAIN
# =============================================================================

def main():
    """Main training function using Ultralytics pipeline."""
    global _IR_ROOT

    args = parse_args()
    _IR_ROOT = args.ir_root

    # Setup output directory
    if not args.name:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        args.name = f'{args.fusion_type}_{timestamp}'

    print("=" * 70)
    print("MID-LEVEL FUSION YOLOv8 TRAINING (Ultralytics Pipeline)")
    print("=" * 70)
    print(f"Fusion Type:     {args.fusion_type}")
    print(f"RGB Weights:     {args.rgb_weights}")
    print(f"IR Weights:      {args.ir_weights}")
    p1_status = 'Skipped' if args.skip_phase1 else f'{args.phase1_epochs} epochs @ lr={args.phase1_lr}'
    if args.skip_phase1 and args.phase1_weights:
        p1_status += f' (loading checkpoint: {args.phase1_weights})'
    print(f"Phase 1:         {p1_status}")
    print(f"Phase 2:         {args.phase2_epochs} epochs @ lr={args.phase2_lr}")
    print(f"Batch Size:      {args.batch}")
    print(f"Image Size:      {args.imgsz}")
    print(f"Device:          {args.device}")
    print(f"Output:          {args.project}/{args.name}")
    print("=" * 70)

    # Check GPU
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    print()

    # Build model
    LOGGER.info("Building Mid-Fusion Model...")
    model = MidFusionYOLOv8(
        nc=NC,
        fusion_type=args.fusion_type,
        rgb_weights=args.rgb_weights if Path(args.rgb_weights).exists() else None,
        ir_weights=args.ir_weights if Path(args.ir_weights).exists() else None,
    )

    total_params = sum(p.numel() for p in model.parameters())
    LOGGER.info(f"Total parameters: {total_params:,}")

    # =========================================================================
    # LOAD PHASE 1 CHECKPOINT (if restarting Phase 2 only)
    # =========================================================================
    if args.skip_phase1 and args.phase1_weights:
        p1_path = Path(args.phase1_weights)
        if not p1_path.exists():
            raise FileNotFoundError(f"Phase 1 weights not found: {p1_path}")

        print(f"\nLoading Phase 1 checkpoint: {p1_path}")
        ckpt = torch.load(str(p1_path), map_location='cpu', weights_only=False)

        # Extract state dict from checkpoint -- Ultralytics saves in various formats
        saved_sd = None

        if isinstance(ckpt, dict) and 'model' in ckpt:
            saved_model = ckpt['model']
            print(f"  Checkpoint 'model' key type: {type(saved_model)}")

            if isinstance(saved_model, dict):
                # Already a state dict
                saved_sd = saved_model
            elif saved_model is not None and isinstance(saved_model, nn.Module):
                # nn.Module object -- call float() first (Ultralytics saves as half)
                saved_sd = saved_model.float().state_dict()
            elif saved_model is not None and hasattr(saved_model, 'state_dict'):
                sd = saved_model.state_dict()
                if sd is not None:
                    saved_sd = sd

        elif isinstance(ckpt, dict) and 'state_dict' in ckpt:
            saved_sd = ckpt['state_dict']

        elif isinstance(ckpt, dict):
            # The checkpoint itself might be the state dict
            # Check if keys look like parameter names
            sample_keys = list(ckpt.keys())[:3]
            if any('.' in k for k in sample_keys):
                saved_sd = ckpt

        if saved_sd is None:
            # Last resort: try ema_model key (some Ultralytics versions)
            if isinstance(ckpt, dict) and 'ema' in ckpt and ckpt['ema'] is not None:
                ema = ckpt['ema']
                if isinstance(ema, nn.Module):
                    saved_sd = ema.float().state_dict()
                    print("  Using EMA model weights")

        if saved_sd is None:
            raise RuntimeError(
                f"Could not extract state dict from checkpoint. "
                f"Checkpoint keys: {list(ckpt.keys()) if isinstance(ckpt, dict) else type(ckpt)}"
            )

        print(f"  Extracted {len(saved_sd)} weight tensors from checkpoint")

        # The checkpoint contains MidFusionModelWrapper state dict.
        # Keys are prefixed with "mid_fusion." -- map to our MidFusionYOLOv8.
        model_sd = model.state_dict()
        loaded = 0
        skipped = []
        for key, val in saved_sd.items():
            if not isinstance(val, torch.Tensor):
                continue
            # Strip the wrapper prefix if present
            mapped_key = key
            if mapped_key.startswith('mid_fusion.'):
                mapped_key = mapped_key[len('mid_fusion.'):]

            if mapped_key in model_sd and model_sd[mapped_key].shape == val.float().shape:
                model_sd[mapped_key] = val.float()
                loaded += 1
            else:
                skipped.append(key)

        model.load_state_dict(model_sd, strict=False)
        LOGGER.info(f"Phase 1 checkpoint loaded: {loaded} keys loaded, {len(skipped)} skipped")
        print(f"  -> {loaded} weight tensors restored from Phase 1")
        if skipped:
            print(f"  -> {len(skipped)} keys skipped (first 5: {skipped[:5]})")

    # =========================================================================
    # PHASE 1: Frozen Backbones
    # =========================================================================
    if not args.skip_phase1 and args.phase1_epochs > 0:
        print("\n" + "=" * 70)
        print("PHASE 1: Training with FROZEN Backbones")
        print("=" * 70)

        model.freeze_backbones()

        # Phase 1 training config
        phase1_overrides = {
            'model': 'yolov8n.yaml',  # Placeholder; get_model() returns our custom model
            'data': args.data,
            'task': 'detect',
            'epochs': args.phase1_epochs,
            'patience': 0,  # No early stopping in phase 1
            'batch': args.batch,
            'imgsz': args.imgsz,
            'device': args.device,
            'workers': args.workers,
            'optimizer': args.optimizer,
            'lr0': args.phase1_lr,
            'lrf': 0.01,
            'project': args.project,
            'name': args.name + '_phase1',
            'exist_ok': args.exist_ok,
            'val': True,
            'plots': True,
            'cache': False,
        }

        trainer = MidFusionDetectionTrainer(
            overrides=phase1_overrides,
            mid_fusion_model=model,
            phase="phase1",
        )
        trainer.train()

        LOGGER.info("Phase 1 Complete!")

    # =========================================================================
    # PHASE 2: Full Fine-tuning
    # =========================================================================
    print("\n" + "=" * 70)
    print("PHASE 2: Full Fine-tuning (All Layers Unfrozen)")
    print("=" * 70)

    model.unfreeze_backbones()

    phase2_overrides = {
        'model': 'yolov8n.yaml',  # Placeholder; get_model() returns our custom model
        'data': args.data,
        'task': 'detect',
        'epochs': args.phase2_epochs,
        'patience': args.patience,
        'batch': args.batch,
        'imgsz': args.imgsz,
        'device': args.device,
        'workers': args.workers,
        'optimizer': args.optimizer,
        'lr0': args.phase2_lr,
        'lrf': 0.01,
        'warmup_epochs': 5.0,      # Gentle warmup for unfrozen backbones
        'weight_decay': 0.001,     # Higher regularization for stability
        'project': args.project,
        'name': args.name + '_phase2',
        'exist_ok': args.exist_ok,
        'val': True,
        'plots': True,
        'cache': False,
    }

    trainer = MidFusionDetectionTrainer(
        overrides=phase2_overrides,
        mid_fusion_model=model,
        phase="phase2",
    )
    results = trainer.train()

    print("\n" + "=" * 70)
    print("TRAINING COMPLETE")
    print("=" * 70)
    print(f"Best weights: {args.project}/{args.name}_phase2/weights/best.pt")
    print("=" * 70)


if __name__ == '__main__':
    main()
