# Flood Segmentation with an Attentive U-Net + Mamba + KAN

A deep-learning model for **flood-water segmentation from Sentinel-1 SAR imagery**. The network is a U-Net-style encoder–decoder that combines Mamba-style sequence blocks in the encoder, a Self-Organizing Map (SOM) and Kolmogorov–Arnold Network (KAN) at the bottleneck, KAN-gated attention on the skip connections, and deformable convolutions in the decoder.

## Results

Evaluated on a held-out test set (15% of the data), using the threshold that maximises IoU.

| Metric | Result |
| --- | --- |
| Overall Accuracy | 90.08% |
| Precision | 83.86% |
| Recall | 86.18% |
| F1-Score | 85.01% |
| IoU | 73.92% |

### Qualitative results

Each row shows the input SAR patch, the ground-truth flood mask, and the model prediction.

![Sample predictions 1](assets/sample_predictions_1.png)
![Sample predictions 2](assets/sample_predictions_2.png)
![Sample predictions 3](assets/sample_predictions_3.png)

### Training curves

| IoU | Loss |
| :---: | :---: |
| ![IoU curve](assets/iou_curve.png) | ![Loss curve](assets/loss_curve.png) |

## Architecture

![Architecture](assets/architecture.png)

| Stage | Module | Output shape |
| --- | --- | --- |
| Input | SAR image (VV, VH, VV−VH) | (B, 3, H, W) |
| Encoder 1 | 2× (Conv3×3 + BN + ReLU) | (B, 64, H, W) |
| Encoder 2 | Mamba stage (2 blocks) after MaxPool | (B, 128, H/2, W/2) |
| Encoder 3 | Mamba stage (3 blocks) after MaxPool | (B, 256, H/4, W/4) |
| Encoder 4 | Mamba stage (2 blocks) after MaxPool | (B, 512, H/8, W/8) |
| Bottleneck | SOM (8×8 grid, 64 channels) concatenated with encoder features, then KAN | (B, 512, H/8, W/8) |
| Skip connections | GAP → LayerNorm → KAN → Sigmoid channel gate, plus a spatial gate (KAN-SCSE) | per-scale |
| Decoder 3 / 2 | UpConv + Deformable Convolution block | 256 / 128 channels |
| Decoder 1 | UpConv + standard conv block | (B, 64, H, W) |
| Output | 1×1 conv | (B, 1, H, W) |

Key components:

- **Mamba blocks**: LayerNorm, a linear projection, a depthwise 1D convolution over the flattened spatial sequence, GELU, an output projection, and a residual connection.
- **SOM layer**: computes the distance from each bottleneck feature to 64 learnable centroids and returns a log-scaled distance map.
- **KANLinear**: a B-spline-based KAN layer (grid size 5, spline order 3) used at the bottleneck and, with grid size 3, in the attention gates.
- **KAN-SCSE attention**: channel attention from a KAN, combined with a spatial attention branch.
- **Deformable convolution blocks**: `torchvision.ops.DeformConv2d` in the two deepest decoder stages.
- **Deep supervision**: auxiliary 1×1 heads on decoder stages 2 and 3, used during training only.

## Dataset

The code expects Sentinel-1 SAR tiles with hand-labelled flood masks, laid out as follows (the file naming matches the Sen1Floods11 hand-labelled data):

```
bitemporaldataset/
├── post/     *_S1Hand.tif      # 2-band Sentinel-1 (VV, VH) images
└── labels/   *_LabelHand.tif   # flood masks (1 = flood, 0 = non-flood, -1 = invalid)
```

Preprocessing:

- NaNs are replaced with −25 dB. VV is clipped to [−23, 0] and VH to [−28, −5], then both are normalised to [0, 1].
- A third channel (VV − VH) is added, giving a 3-channel input.
- Only tiles where at least 10% of valid pixels are flood are kept.
- Invalid pixels (label −1) are masked out of both the loss and the metrics.
- The split is 70% train / 15% validation / 15% test (`random_state=42`).

## Training setup

| Setting | Value |
| --- | --- |
| Patch size | 256×256 (random crops for training; stride-128 sliding window for val/test) |
| Augmentation | Random horizontal/vertical flips, 90° rotations, multiplicative speckle-style noise |
| Loss | 0.5 × Focal + 0.5 × Dice, with deep supervision (1.0 / 0.3 / 0.1 weights) |
| Optimizer | AdamW (lr 1e-4, weight decay 1e-2) |
| Scheduler | Cosine annealing (to 1e-6) |
| Epochs | 100 |
| Batch size | 4, with 4-step gradient accumulation (effective batch of 16) |
| Precision | Mixed precision (AMP), gradient clipping at 1.0 |
| Model selection | Best validation IoU |
| Eval thresholds | 0.35, 0.40, 0.42, 0.45, 0.50, 0.55 |

## Getting started

### Requirements

```bash
pip install torch torchvision numpy tifffile tqdm scikit-learn matplotlib
```

A CUDA GPU is recommended. The training loop uses CUDA mixed precision.

### Run

The notebook was developed in Google Colab with the dataset stored on Google Drive.

1. Upload the dataset to Google Drive and set `DRIVE_ROOT` in the notebook to its location.
2. Open `finalcode.ipynb` in Colab and run all cells.
3. The notebook trains the model, saves checkpoints and the best weights to Drive, then reports test metrics and saves a figure of 10 sample predictions.

To run outside Colab, remove the `google.colab` import and the `drive.mount(...)` call, and point `DRIVE_ROOT` to a local folder.

## Repository structure

```
.
├── finalcode.ipynb        # model, training, evaluation, visualisation
├── assets/                # architecture diagram, results figures
└── README.md
```

## Acknowledgements

- Flood imagery and labels: [Sen1Floods11](https://github.com/cloudtostreet/Sen1Floods11) (Sentinel-1 data from ESA / Copernicus).
- Built with PyTorch and torchvision.

## License

Add your preferred license here (for example MIT).
