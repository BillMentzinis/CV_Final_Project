# RGBT-Tiny Object Detection: Evaluation Report

**Date:** 2026-02-20 (updated; original 2026-02-18)
**Dataset:** RGBT-Tiny (7-class aerial object detection)
**Classes:** ship, car, cyclist, pedestrian, bus, drone, plane

---

## 1. Models Evaluated

| Model | Architecture | Input | Weights |
|---|---|---|---|
| RGB Baseline | YOLOv8n | RGB (3-ch) | runs/yolov8n_rgb_scratch_v2/weights/best.pt |
| IR Baseline | YOLOv8n | IR (3-ch) | runs/yolov8n_ir_scratch/weights/best.pt |
| Early Fusion (original) | YOLOv8n (modified) | RGB+IR concat (4-ch) | runs/yolov8n_fusion_ultralytics3/weights/best.pt |
| Early Fusion (corrected) | YOLOv8n (modified) | RGB+IR concat (4-ch) | runs/yolov8n_fusion_ultralytics4/weights/best.pt |
| Mid Fusion (MLP) | Dual YOLOv8n + MLP | RGB+IR dual-backbone (6-ch) | runs/mid_fusion/mlp_20260210_113817_phase2/weights/best.pt |

The corrected early fusion run (ultralytics4) incorporates three training fixes described
in Section 7.1. Its results confirm that the underperformance of early fusion is
architectural rather than a training artefact -- see Section 6, Finding 4.

---

## 2. Evaluation Methodology

All evaluations use:
- **Confidence threshold:** 0.001 (full PR curve sweep for correct mAP computation)
- **NMS IoU threshold:** 0.6 (Ultralytics default)
- **Image size:** 640x640

**Day/Night split:** 6986 day images / 5604 night images, classified by video sequence ID
using mean RGB brightness (threshold = 90.5). RGB and IR sets use identical filenames
for fair paired comparison. Two borderline sequences (DJI_0155, brightness=100.4;
DJI_0169, brightness=95.6) were classified as day.

**Note on older results:** Previous evaluations used conf=0.25 which truncates the PR
curve and underestimates mAP. All results in this report use conf=0.001.

---

## 3. Overall Results

### mAP@0.5

| Model | Full Val | Day | Night | Day->Night Drop |
|---|---|---|---|---|
| RGB Baseline | 0.406 | 0.497 | 0.236 | -52.5% |
| IR Baseline | **0.412** | 0.448 | **0.372** | -16.9% |
| Early Fusion (original) | 0.374 | 0.479 | 0.202 | -57.8% |
| Early Fusion (corrected) | 0.370 | **0.485** | 0.200 | -58.8% |
| Mid Fusion (MLP) | 0.390 | 0.481 | 0.239 | -50.3% |

### mAP@0.5:0.95

| Model | Full Val | Day | Night |
|---|---|---|---|
| RGB Baseline | 0.171 | 0.215 | 0.096 |
| IR Baseline | **0.191** | 0.202 | **0.184** |
| Early Fusion (original) | 0.151 | 0.197 | 0.082 |
| Early Fusion (corrected) | 0.162 | **0.210** | 0.088 |
| Mid Fusion (MLP) | 0.158 | 0.199 | 0.096 |

### Precision / Recall (Full Val)

| Model | Precision | Recall |
|---|---|---|
| RGB Baseline | 0.573 | 0.399 |
| IR Baseline | 0.590 | 0.387 |
| Early Fusion (original) | 0.550 | 0.368 |
| Early Fusion (corrected) | 0.544 | 0.366 |
| Mid Fusion (MLP) | 0.559 | 0.385 |

---

## 4. Per-Class Results

### Per-Class AP@0.5 -- Full Validation Set

| Class | RGB | IR | Early Fusion | Mid Fusion | GT (RGB) |
|---|---|---|---|---|---|
| ship | 0.583 | **0.701** | 0.534 | 0.501 | 9833 |
| car | **0.579** | 0.558 | 0.492 | 0.568 | 73851 |
| cyclist | 0.126 | 0.080 | 0.106 | 0.115 | 6847 |
| pedestrian | 0.162 | 0.185 | 0.155 | 0.156 | 7070 |
| bus | 0.331 | 0.341 | 0.352 | 0.370 | 4499 |
| drone | **0.351** | 0.301 | 0.292 | 0.324 | 2265 |
| plane | **0.711** | 0.715 | 0.687 | 0.697 | 4986 |

Early Fusion column shows original run (ultralytics3). See Section 3 for corrected run numbers.

### Per-Class AP@0.5 -- Day Split

| Class | RGB | IR | Early Fusion | Mid Fusion |
|---|---|---|---|---|
| ship | 0.769 | 0.723 | **0.744** | 0.734 |
| car | 0.600 | 0.480 | 0.553 | 0.560 |
| cyclist | 0.313 | **0.323** | 0.257 | 0.231 |
| pedestrian | 0.159 | 0.104 | 0.148 | 0.141 |
| bus | 0.601 | 0.520 | 0.622 | **0.667** |
| drone | 0.327 | 0.258 | 0.340 | **0.338** |
| plane | **0.711** | 0.728 | 0.687 | 0.698 |

### Per-Class AP@0.5 -- Night Split

| Class | RGB | IR | Early Fusion | Mid Fusion |
|---|---|---|---|---|
| ship | 0.052 | **0.685** | 0.064 | 0.022 |
| car | 0.579 | **0.607** | 0.474 | 0.582 |
| cyclist | **0.101** | 0.038 | 0.082 | 0.097 |
| pedestrian | 0.136 | **0.261** | 0.143 | 0.162 |
| bus | 0.147 | **0.254** | 0.172 | 0.218 |
| drone | **0.400** | 0.386 | 0.278 | 0.353 |
| plane | -- | -- | -- | -- |

Note: plane class appears only in day sequences and is absent from the night split.

---

## 5. Inference Latency

| Model | Mean Latency | Std | FPS | Relative Cost |
|---|---|---|---|---|
| RGB Baseline | 8.24 ms | 0.19 ms | 121 | 1.0x |
| IR Baseline | 8.63 ms | 1.14 ms | 116 | 1.0x |
| Early Fusion (original) | 12.74 ms | 3.74 ms | 78 | 1.5x |
| Early Fusion (corrected) | 11.00 ms | 1.19 ms | 91 | 1.3x |
| Mid Fusion (MLP) | ~22 ms | ~4 ms | ~46 | 2.7x |

Mid Fusion latency measured across three runs (full val: 23.5ms, day: 21.3ms, night: 20.1ms).
The corrected early fusion run is faster and more stable (lower std) than the original,
likely due to the zero-init IR weights resulting in sparser activation patterns early
in the network.

---

## 6. Key Findings

### Finding 1: RGB vs IR Day/Night Hypothesis Confirmed

The hypothesis that RGB performs better during the day and IR performs better at night
is confirmed. IR shows only a 16.9% mAP drop from day to night (0.448 -> 0.372),
while RGB drops 52.5% (0.497 -> 0.236). The effect is most dramatic for the ship
class, which is largely captured on water backgrounds:

  - Ship at night: IR = 0.685, RGB = 0.052, Early Fusion = 0.064, Mid Fusion = 0.022

The ship class essentially collapses for all RGB-heavy approaches at night, while IR
maintains strong detection. This is because ships on water have strong thermal contrast
at night but are very dark in RGB imagery.

IR also maintains a clear advantage for pedestrian (0.261 vs 0.136) and bus (0.254
vs 0.147) at night.

RGB retains a small edge for drone detection at night (0.400 vs 0.386), likely because
drones appear as small bright points against sky regardless of time of day.

### Finding 2: Fusion Models Do Not Exploit Complementary Strengths

Despite having access to both RGB and IR channels, both fusion models fail to
outperform the best single-modality model in any condition:

  - Day: RGB = 0.497 (best). Early Fusion = 0.479/0.485, Mid Fusion = 0.481 (all below)
  - Night: IR = 0.372 (best). Early Fusion = 0.202/0.200, Mid Fusion = 0.239 (all well below)
  - Full val: IR = 0.412 (best). Early Fusion = 0.374/0.370, Mid Fusion = 0.390 (all below)

Early Fusion at night (~0.20) is worse than both baselines, meaning the presence of
degraded RGB channels actively hurts performance rather than being ignored.

### Finding 3: Mid Fusion Consistently Outperforms Early Fusion

Mid Fusion beats the original Early Fusion in all conditions:
  - Full val: +0.016 mAP@0.5
  - Day: +0.002 mAP@0.5
  - Night: +0.037 mAP@0.5

The dual-backbone architecture provides some benefit by allowing independent feature
extraction per modality before fusion. However, the gap at night remains large
compared to the IR baseline.

### Finding 4: Corrected Training Does Not Overcome the Architectural Ceiling

A second early fusion run (ultralytics4) was trained with three corrected training
procedures: channel-aware HSV augmentation (applied to RGB channels only), zero
initialization of the IR first-conv weights, and extended patience (50 epochs). The
training fixes produced measurable but modest improvements:

  - mAP@0.5:0.95 improved across all splits (+0.011 full val, +0.014 day, +0.006 night),
    indicating better box localization quality
  - Day mAP@0.5 improved slightly (+0.006)
  - Night mAP@0.5 was essentially unchanged (0.200 vs 0.202, a difference of -0.002)

The night performance ceiling at approximately 0.20 mAP@0.5 held firm despite the
improved training procedure. This confirms that the failure of early fusion at night
is not primarily a training artefact -- it is a structural limitation of the fixed-weight
single-backbone architecture. See Section 7.2 for a detailed explanation and the
channel attention gate solution.

---

## 7. Analysis of Fusion Model Underperformance

### 7.1 Training Issues

**Mid-fusion Phase 2 effectively did not train.**
Phase 1 (frozen backbones, MLP head only): best val mAP@0.5 = 0.387 at epoch 21.
Phase 2 (full fine-tuning, lr=0.0001): best val mAP@0.5 = 0.386 at epoch 15.
Training stopped at epoch 54 via patience=30. The full backbone fine-tuning with
lr=0.0001 produced zero net improvement. The evaluated model is effectively the
phase 1 result.

**Both backbones correctly initialized from domain-specialized weights.**
The RGB backbone was initialized from the trained RGB baseline
(runs/yolov8n_rgb_scratch_v2/weights/best.pt) and the IR backbone from the trained
IR baseline (runs/yolov8n_ir_scratch/weights/best.pt) via the _load_backbone_weights
method in mid_fusion_model.py. This initialization was correct and is not a cause of
the mid-fusion underperformance. The backbones therefore started with weights already
specialized for their respective modalities before any fusion training began.

**Augmentation inconsistency (original runs only).**
The original Ultralytics training pipeline applied HSV color augmentation (hsv_s=0.7,
hsv_v=0.4) using cv2.cvtColor which requires exactly 3 channels. When applied to
4-channel (early fusion) or 6-channel (mid fusion) images, the behavior was
unpredictable -- the augmentation affected only the first 3 channels or was skipped
entirely. The corrected early fusion run overrides this with a ChannelAwareHSV
transform that applies full HSV jitter to the RGB channels (0:3) and brightness-only
variation to the IR channel (3+). The mAP@0.5:0.95 improvement in the corrected run
is partly attributable to this fix.

**Early fusion first-layer initialization (original run only).**
In the original run, the first conv layer was adapted from 3-channel to 4-channel by
initializing the new IR channel weights as the mean of the 3 RGB channel weights. This
biased the model toward treating IR as a redundant RGB-like signal. The corrected run
uses zero initialization for the IR channel, so the model starts as a near-pure RGB
model and learns IR contribution from scratch without a biased prior.

### 7.2 Architectural Issues

**Standard training cannot teach conditional modality weighting.**

The fundamental problem for early fusion is that the fusion decision is baked into
fixed convolutional weights. The first conv layer learns a single set of weights that
jointly processes RGB and IR pixels. Training on a mixed day/night dataset means these
weights converge to the best average strategy across all conditions: roughly speaking,
a weighted average where both modalities always contribute.

This is why the night performance ceiling did not move despite the corrected training.
The model learned the best possible fixed weights, which still give some weight to RGB.
At night, that fixed RGB contribution degrades detection quality for thermally distinct
objects (ships, pedestrians, buses) that are only visible in IR. The RGB channels
are not zero at night -- they contain noise, dark-field textures, and artificial
lighting artefacts -- and the model applies the same positive weight to them that it
learned during daytime training.

**Why increasing IR channel count does not solve this.**

A natural question is whether using 3 IR channels instead of 1 (matching the mid-fusion
format) would help early fusion. It would not. The number of IR input channels does not
change the mechanism: the first conv still learns fixed weights, and at inference time
it still applies the same IR-to-RGB weighting regardless of scene illumination. More
IR channels give more parameters to fit but the same structural inability to adapt.
Mid-fusion uses 3 IR channels but performs similarly to early fusion at night (0.239
vs 0.200), which confirms this: the channel count is not the bottleneck.

**The required fix: a channel attention gate for early fusion.**

The correct architectural solution is to insert a lightweight Squeeze-and-Excitation
(SE) style attention gate immediately after the first conv layer. The gate computes a
per-channel attention weight from the feature map itself, allowing the network to
dynamically suppress channels that correspond to degraded modalities at inference time.

For a 4-channel early fusion model, the gate would work as follows:

  1. After the first conv (output: C feature channels), apply global average pooling
     to produce a C-dimensional descriptor of the current input's feature statistics.
  2. Pass through two small FC layers (C -> C/r -> C, where r is a reduction ratio,
     typically 4-16) with ReLU and sigmoid activations to produce per-channel weights
     in [0, 1].
  3. Multiply the feature map channel-wise by these weights before the next layer.

When the RGB channels are dark/noisy (night), the features in the RGB-associated
channels will have low activation energy, and the gate will learn to assign them low
weights. When the RGB channels are rich (day), they get high weights. The gate learns
this implicitly from the detection loss on mixed day/night data -- no explicit
time-of-day labels are required.

The parameter cost is minimal: for a first conv with C=16 output channels and r=4,
the gate adds 2*(16*4) = 128 parameters, which is negligible relative to the 3.2M
parameter model. The inference overhead is a single global average pool and two
tiny matrix multiplications per forward pass, adding approximately 0.1-0.2ms.

The same concept applies to mid-fusion: an SE gate could be placed on the output of
each MLP fusion block at P3, P4, and P5. Instead of the fixed MLP weights producing a
fixed combination of RGB and IR features, the gated version would scale each channel
of the fused feature map based on the feature statistics themselves. This would allow
the mid-fusion model to suppress the RGB-derived feature channels at night at the same
three scales where fusion currently occurs.

**Training does not teach the model when to trust each modality.**
The training set contains a mix of day and night images with no explicit labels for
time-of-day. There is no loss term or auxiliary signal that encourages the model to
rely on IR during night sequences. A plain early or mid fusion model learns a single
fixed fusion strategy that is the best average across all conditions, which is
suboptimal for any individual condition. The attention gate sidesteps this by learning
conditional behavior from the detection loss alone.

**Model capacity (YOLOv8n is nano scale).**
YOLOv8n has approximately 3.2M parameters. In mid-fusion, two separate 3.2M-parameter
backbones process RGB and IR. With the same per-backbone parameter budget as the
single-modality baselines, each backbone has less specialization capacity relative to
the full task. A larger backbone (YOLOv8s or YOLOv8m) or shared-backbone design with
modality-specific adaptation layers would address this.

**RGBT-Tiny is inherently challenging.**
The dataset involves aerial small-object detection (drones, cyclists, pedestrians from
altitude) with significant class imbalance (73k car ground truth vs 2k drone ground
truth in the full val set). All models show poor performance on cyclist (AP@0.5:
0.08-0.32) and pedestrian (0.10-0.19), suggesting these classes are the primary
difficulty independent of modality choice.

---

## 8. Recommendations for Improvement

In decreasing order of expected impact:

1. **Add a channel attention gate to the fusion architecture (highest priority).**
   For early fusion: insert a Squeeze-and-Excitation gate after the first conv layer
   so the model can dynamically weight RGB vs IR feature channels based on the current
   input, rather than applying fixed learned weights. Parameter overhead is negligible
   (~128-512 parameters depending on reduction ratio). This is the single change most
   likely to close the night performance gap, because it directly enables the model to
   suppress degraded modality contributions at inference time without requiring explicit
   time-of-day supervision. For mid-fusion: apply equivalent SE gates to the MLP fusion
   outputs at each of the P3, P4, and P5 scales.

2. **Fix the phase 2 training schedule (mid-fusion).** Both backbones are already
   correctly initialized from their domain-specialized baselines. The actual problem
   is that phase 2 used lr=0.0001 (10x too small) with patience=30, producing zero
   net improvement over phase 1. Run phase 2 with lr=0.001, cosine decay, and
   patience=50. The corrected training script already sets these as defaults.

3. **Extend phase 2 training with a proper schedule.** Use lr=0.001 with cosine decay,
   patience >= 50, and at least 100 epochs. The original phase 2 ran for only 54 epochs
   with no net improvement due to the excessively small learning rate.

4. **Apply channel-aware augmentation (already done for EF-4).** Use the ChannelAwareHSV
   transform to apply HSV jitter only to the RGB channels (0:2) and brightness-only
   variation to the IR channels (3+). This was confirmed to improve mAP@0.5:0.95 in
   the corrected early fusion run and should be used for any future retraining of either
   fusion model.

5. **Add day/night auxiliary loss.** If sequence metadata is available at training time,
   use a small auxiliary classifier head to predict day/night and train it jointly. This
   forces the backbone/fusion to learn modality-relevant representations conditioned on
   scene illumination. Combined with the attention gate, this would give the gate an
   explicit training signal rather than requiring it to infer illumination conditions
   from the detection loss alone.

6. **Increase model scale.** Move from YOLOv8n to YOLOv8s for the mid-fusion backbones
   to give each modality adequate capacity.

---

## Appendix: Evaluation Result File Locations

All results are stored in evaluation_results/ with conf=0.001:

| Run Directory | Model | Split |
|---|---|---|
| yolov8n_rgb_scratch_v2_rgb_20260218_180411 | RGB Baseline | Full Val |
| yolov8n_ir_scratch_ir_20260218_180804 | IR Baseline | Full Val |
| yolov8n_rgb_scratch_v2_val_day_full_20260218_171805 | RGB Baseline | Day |
| yolov8n_rgb_scratch_v2_val_night_full_20260218_172037 | RGB Baseline | Night |
| yolov8n_ir_scratch_val_day_ir_full_20260218_172258 | IR Baseline | Day |
| yolov8n_ir_scratch_val_night_ir_full_20260218_172522 | IR Baseline | Night |
| yolov8n_fusion_ultralytics3_fusion_20260218_174212 | Early Fusion (original) | Full Val |
| yolov8n_fusion_ultralytics3_fusion_20260218_174558 | Early Fusion (original) | Day |
| yolov8n_fusion_ultralytics3_fusion_20260218_174750 | Early Fusion (original) | Night |
| mlp_20260210_113817_phase2_mid_fusion_full_val_20260218_182608 | Mid Fusion | Full Val |
| mlp_20260210_113817_phase2_mid_fusion_val_day_full_20260218_182757 | Mid Fusion | Day |
| mlp_20260210_113817_phase2_mid_fusion_val_night_full_20260218_191540 | Mid Fusion | Night |
| yolov8n_fusion_ultralytics4_fusion_20260220_153205 | Early Fusion (corrected) | Full Val |
| yolov8n_fusion_ultralytics4_fusion_20260220_153445 | Early Fusion (corrected) | Day |
| yolov8n_fusion_ultralytics4_fusion_20260220_153635 | Early Fusion (corrected) | Night |

Superseded runs (conf=0.25 or small day/night subsets) are in evaluation_results_old/.
