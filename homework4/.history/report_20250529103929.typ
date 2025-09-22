#import "template.typ": *

// Take a look at the file `template.typ` in the file panel
// to customize this template and discover how it works.
#show: project.with(
  title: "Computer Vision: Homework 4",
  authors: (
    (name: "Yiming Liu", phone: "2023010747"),
  ),
)
= Introduction

This project focuses on semantic segmentation on the Cityscapes dataset by fine-tuning a state-of-the-art vision transformer architecture.

Our approach leverages the InternImage #link("https://arxiv.org/abs/2211.05778")[InternImage] backbone, a vision foundation model that utilizes Deformable Convolution v3 (DCNv3) as its core operator. This architecture has demonstrated superior performance on various vision tasks by effectively modeling long-range dependencies and spatial deformations. To address the segmentation task, we employ the #link("https://arxiv.org/abs/2105.15203")[SegFormer] decoder head, which combines the efficiency of transformers with the effectiveness of multi-level feature fusion for dense prediction tasks.

= Architecture/Algorithm

== Overall Architecture
The segmentation model adopts an encoder-decoder architecture consisting of:
- Backbone: InternImage with DCNv3 core operations
- Decoder: SegFormer head for semantic segmentation
- Loss Function: Cross-entropy loss for pixel-wise classification

#figure(
  image("arch.png", width: 50%),
  caption: "Architecture of InternImage"
)


== InternImage Backbone
The InternImage backbone is configured with the following specifications:
- Core Operation: DCNv3 (Deformable Convolution v3)
- Channel Dimensions: [192, 384, 768, 1536] across four hierarchical levels
- Layer Depths: [5, 5, 24, 5] blocks per level (total 39 layers)
- Groups: [12, 24, 48, 96] for efficient computation
- MLP Ratio: 4.0 for feed-forward network expansion
- Drop Path Rate: 0.4 for regularization
- Normalization: Layer Normalization (LN)
- Activation: GELU activation function

The backbone employs a hierarchical structure with four levels, where each level processes features at different spatial resolutions. The DCNv3 operation enables adaptive spatial sampling, allowing the model to focus on relevant image regions and handle geometric variations effectively.

== SegFormer Decoder Head
The decoder head processes multi-scale features from the backbone:
- Input Channels: [192, 384, 768, 1536] from four backbone levels
- Output Channels: 256 unified feature dimension
- Number of Classes: 150 (extended Cityscapes classes)
- Feature Fusion: Multi-level feature aggregation with 1×1 convolutions
- Final Classification: 1×1 convolution layer for pixel-wise prediction

== Training Configuration
- Hardware: 4× NVIDIA RTX A6000 GPUs (~30GB memory usage per GPU)
#image("cuda.png", width: 50%)
CUDA Version: 11.3 (critical compatibility requirement)
PyTorch Version: 1.11.0+cu113 (version matching is essential)
Optimizer: AdamW with layer-wise learning rate decay
Base Learning Rate: 2×10⁻⁵
Layer Decay Rate: 0.94 (deeper layers have higher learning rates)
Weight Decay: 0.05
Gradient Clipping: Max norm of 0.1
Learning Rate Schedule: Polynomial decay with linear warmup
Batch Size: 2 samples per GPU (total batch size: 8)
Input Resolution: 512×1024 pixels
Maximum Iterations: 20,000

Cross-Validation Strategy
The model employs a rigorous 3-fold cross-validation approach using a custom data splitting strategy:
Data Preparation Process:

Combined Dataset: Both training and validation sets from original Cityscapes split are combined
Shuffling: Files are randomly shuffled with fixed seed (42) for reproducibility
K-Fold Split: Data is divided into 3 folds using scikit-learn's KFold
Split Generation: Custom script prepare_cityscapes_folds.py generates train/val splits for each fold

Training Protocol:

Current Fold: Fold 2 configuration shown in logs
Training Samples: 2,317 images (for fold 2)
Validation Samples: 1,158 images (for fold 2)
Automation: run_kfold_training.sh script manages training across all folds
Evaluation: Each fold provides independent performance metrics

Data Augmentation Pipeline
The training pipeline includes several augmentation techniques:

Multi-scale Training: Random scaling with ratio range (0.5, 2.0)
Random Cropping: 512×1024 patches with category max ratio of 0.75
Random Horizontal Flipping: 50% probability
Photometric Distortion: Color space augmentations
Normalization: ImageNet statistics normalization

Transfer Learning Strategy

Pre-trained Weights: Model initialized from Mapillary-trained InternImage-XL checkpoint
Fine-tuning: Full model fine-tuning on Cityscapes with domain adaptation
Weight Loading: Pretrained weights loaded from HuggingFace model hub

This architecture combines the spatial modeling capabilities of deformable convolutions with the efficiency of transformer-based decoders, enhanced by robust cross-validation and transfer learning strategies, providing a comprehensive solution for urban scene segmentation tasks.

= Results
= Discussion(Analysis)
= Conclusion
= References