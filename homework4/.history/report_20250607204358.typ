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
We leverages the InternImage #link("https://arxiv.org/abs/2211.05778")[InternImage] backbone, a vision foundation model that utilizes Deformable Convolution v3 (DCNv3) as its core operator. This architecture has demonstrated superior performance on various vision tasks by effectively modeling long-range dependencies and spatial deformations. To address the segmentation task, we employ the #link("https://arxiv.org/abs/2105.15203")[SegFormer] decoder head, which combines the efficiency of transformers with the effectiveness of multi-level feature fusion for dense prediction tasks.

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

== SegFormer Decoder Head
The decoder head processes multi-scale features from the backbone:
- Input Channels: [192, 384, 768, 1536] from four backbone levels
- Output Channels: 256 unified feature dimension
- Number of Classes: 150 (extended Cityscapes classes)
- Feature Fusion: Multi-level feature aggregation with 1×1 convolutions
- Final Classification: 1×1 convolution layer for pixel-wise prediction

== Training Configuration
- Hardware: 4× NVIDIA RTX A6000 GPUs (\~30GB memory usage per GPU)
#image("cuda.png")
- CUDA Version: 11.3
- PyTorch Version: 1.11.0+cu113 (version matching is essential)
- Optimizer: AdamW with layer-wise learning rate decay
- Base Learning Rate: 2×$10^(-5)$
- Layer Decay Rate: 0.94 (deeper layers have higher learning rates)
- Weight Decay: 0.05
- Gradient Clipping: Max norm of 0.1
- Learning Rate Schedule: Polynomial decay with linear warmup
- Batch Size: 2 samples per GPU (total batch size: 8)
- Input Resolution: 512×1024 pixels
- Maximum Iterations: 20,000

== Cross-Validation Strategy
We employ a 3-fold cross-validation approach using a custom data splitting strategy:
- Data Preparation Process:
  - Combined Dataset: Both training and validation sets from original Cityscapes split are combined
  - Shuffling: Files are randomly shuffled with fixed seed (42) for reproducibility
  - K-Fold Split: Data is divided into 3 folds using scikit-learn's KFold
  - Split Generation: prepare_cityscapes_folds.py generates train/val splits for each fold

== Data Augmentation Pipeline
The training pipeline includes several augmentation techniques:
- Multi-scale Training: Random scaling with ratio range (0.5, 2.0)
- Random Cropping: 512×1024 patches with category max ratio of 0.75
- Random Horizontal Flipping: 50% probability
- Photometric Distortion: Color space augmentations
- Normalization: ImageNet statistics normalization

= Results and Discussion
To run the code, we first need to download the Cityscapes dataset and use `uv` to create a virtual environment and install the dependencies.

```bash
uv venv --python 3.9
source .venv/bin/activate
uv pip install torch==1.11.0+cu113 torchvision==0.12.0+cu113
uv pip install future tensorboard opencv-python openmim timm==0.6.11 mmdet==2.28.1 termcolor yacs pyyaml scipy numpy==1.26.4 pydantic==1.10.1 tomli platformdirs
mim install mmcv-full==1.5.0
mim install mmsegmentation==0.27.0
cd ./ops_dcnv3
sh ./make.sh
python test.py
uv pip install yapf==0.40.1
```



Then, split the dataset into 3 folds by running the following command:

```bash
uv run prepare_cityscapes_folds.py /path/to/your/cityscapes
```

Then, we should change the root path in the `run_kfold_training.sh` script and run the training script by running the following command:

```bash
bash run_kfold_training.sh
```

The training process will be automatically managed by the script, and the results will be saved in the `work_dirs` directory. We can visualize the training process:

#image("loss.png")
#image("class.png")

We can see that the best model is the fold 1, and the mIoU is 0.8308. This result is competitive with state-of-the-art semantic segmentation methods. The InternImage backbone's ability to capture long-range dependencies through DCNv3 operations appears to be particularly effective for urban scene understanding.
The 3-fold cross-validation approach provides robust performance estimation and reveals the model's generalization capability. The performance variance across folds indicates that while the method is generally stable, careful data preprocessing and augmentation strategies remain important for optimal results.

We have uploaded fold 1-3 (including the model and the training log) to huggingface, which can be accessed at #link("https://huggingface.co/Leonardo6/cityscapes_kfold")[Leonardo6/cityscapes_kfold].

After the training process is finished, we can use the following command to visualize the results:

```bash
CUDA_VISIBLE_DEVICES=0 python image_demo.py \
  /path/to/your/image.jpg \
  configs/cityscapes/model.py  \
  /path/to/your/model.pth  \
  --palette cityscapes
```
The result is saved in the `demo` directory.

We use the first image in the test set to visualize the results:

#figure(
  image("seg.png", width: 50%),
  caption: "Visualization of the results"
)
We can see that the segmentation result is quite good.

After training the k-fold model, we also train a best model by utilizing a stronger pretrained model (architecture is the same as the k-fold model) and running for more steps. The training script is in the `run_best_training.sh` script. And the final result of our best model is 0.8491. The model and training log are also uploaded to huggingface, which can be accessed at #link("https://huggingface.co/Leonardo6/cityscapes_kfold")[Leonardo6/cityscapes_kfold].

= Conclusion
This project successfully combines InternImage backbone with SegFormer decoder for semantic segmentation on the Cityscapes dataset. We achieves competitive performance with an mIoU of 0.8491. The checkpoint is uploaded to huggingface, which can be accessed at #link("https://huggingface.co/Leonardo6/cityscapes_kfold")[Leonardo6/cityscapes_kfold].
= References
#link("https://arxiv.org/pdf/2105.15203")[SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers]

#link("https://github.com/OpenGVLab/InternImage")[InternImage: Exploring Large-Scale Vision Foundation Models with Deformable Convolution]

#link("https://github.com/open-mmlab/mmsegmentation?tab=readme-ov-file")[MMSegmentation Code]

#link("https://github.com/OpenGVLab/InternImage")[InternImage Code]
