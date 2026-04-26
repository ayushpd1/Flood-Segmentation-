# Flood Segmentation using Attentive UNet-Mamba

This repository contains the implementation of **AttentiveUNetMamba**, a novel deep learning architecture designed for highly accurate flood segmentation from synthetic aperture radar (SAR) imagery (such as Sentinel-1). The model leverages State Space Models (Mamba), Deformable Convolutions, Kolmogorov-Arnold Networks (KAN), and Self-Organizing Maps (SOM) to effectively capture both local details and global contexts.

## Model Architecture

![Architecture Diagram](architecture.png)

The `AttentiveUNetMamba` follows an encoder-decoder (U-Net) structure with advanced modules:
*   **Encoder (MambaStages):** Replaces standard convolutions in deeper layers with Vision Mamba blocks to efficiently model long-range spatial dependencies.
*   **Bottleneck (SOM + KAN):** Uses a Self-Organizing Map (SOM) layer fused with Kolmogorov-Arnold Network (KAN) linear layers to create a robust and adaptive latent representation.
*   **Attention Skip Connections (KAN-scSE):** Enhances the traditional skip connections using Spatial and Channel Squeeze & Excitation blocks powered by KANs, allowing the network to focus on relevant semantic features.
*   **Decoder (Deformable Convolutions):** Employs Deformable Convolutions to better adapt to the complex and irregular shapes of flooded areas.

## Features

*   **Hybrid Architecture**: Combines CNNs, Mamba (State Space Models), KANs, and SOMs.
*   **Loss Function**: Utilizes a custom `FocalDiceLoss` (Focal Loss + Dice Loss) to address class imbalance typical in flood mapping.
*   **Mixed Precision Training**: Uses `torch.amp` for faster training and reduced memory consumption.
*   **Dynamic Data Augmentation**: Includes random rotations, flips, and noise injections during training.
*   **Automated Threshold Optimization**: Dynamically searches for the optimal binarization threshold based on the validation Intersection over Union (IoU).

## Dataset Preparation

The model expects post-event images and labels, specifically looking for `_S1Hand.tif` (SAR data) and `_LabelHand.tif` (Ground Truth masks).
The data loader performs the following steps:
*   Reads Sentinel-1 VV and VH polarizations from `.tif` files. 
*   Normalizes the bands and stacks them into a 3-channel input: `[VV, VH, VV - VH]`.
*   Automatically filters the images to include only those containing at least 10% flood pixels to ensure effective learning.
*   Automatically splits the dataset into **70% Training | 15% Validation | 15% Testing**.

## Requirements

Ensure you have the following libraries installed:
```bash
pip install torch torchvision tifffile tqdm scikit-learn matplotlib
```
*Note: The model utilizes a custom PyTorch implementation of Mamba provided in the notebook. It is recommended to run this on a CUDA-enabled GPU (e.g., Google Colab T4/V100/A100).*

## Usage

### 1. Training
The complete training pipeline is provided in `finalcode.ipynb`. To train the model:
1. Update the `DRIVE_ROOT` path in the notebook to point to your dataset directory.
2. Execute the notebook cells. The script will automatically load the data, apply the data splits, and begin training for 100 epochs using the `AdamW` optimizer and a `CosineAnnealingLR` scheduler.
3. The model weights with the best validation IoU will be saved as `best_flood_model.pth`.

### 2. Evaluation
After training, the notebook evaluates the model on the unseen Test Set. It calculates the optimal prediction threshold and outputs the following metrics:
*   Overall Accuracy (OA)
*   Precision
*   Recall
*   F1-Score
*   Final Test IoU

### 3. Visualization
The script automatically generates a plot of 10 sample predictions from the test set, allowing visual comparison between the **Input SAR Image**, **Ground Truth Mask**, and **Model Prediction**. This visual evaluation is saved as `final_predictions_sample.png`.

## Acknowledgements
*   [Mamba: Linear-Time Sequence Modeling with Selective State Spaces](https://arxiv.org/abs/2312.00752)
*   [KAN: Kolmogorov-Arnold Networks](https://arxiv.org/abs/2404.19756)
