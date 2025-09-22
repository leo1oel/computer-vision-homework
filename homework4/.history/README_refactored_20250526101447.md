# DeepLabV3Plus-Pytorch 重构版本

基于 [VainF/DeepLabV3Plus-Pytorch](https://github.com/VainF/DeepLabV3Plus-Pytorch) 仓库重构的语义分割项目，添加了交叉验证和消融研究功能。

## 主要特性

- 🏗️ **模块化架构**: 基于 DeepLabV3Plus 官方实现的模块化设计
- 🔄 **交叉验证**: 支持 K-fold 交叉验证训练
- 🔬 **消融研究**: 自动化消融研究，测试不同组件的影响
- 📊 **多种模型**: 支持 DeepLabV3 和 DeepLabV3+ 的多种骨干网络
- 🎯 **多种损失函数**: CrossEntropy, Focal Loss, Dice Loss, Combined Loss
- 📈 **丰富的评估指标**: mIoU, Pixel Accuracy, Class Accuracy, FPS 等
- 🎨 **可视化**: 预测结果可视化和训练过程监控

## 支持的模型

### DeepLabV3
- `deeplabv3_resnet50`
- `deeplabv3_resnet101` 
- `deeplabv3_mobilenet`

### DeepLabV3+
- `deeplabv3plus_resnet50`
- `deeplabv3plus_resnet101`
- `deeplabv3plus_mobilenet`

## 安装

```bash
# 克隆仓库
git clone <your-repo-url>
cd homework4

# 安装依赖
pip install -r requirements.txt
```

## 数据准备

### Cityscapes 数据集

1. 下载 Cityscapes 数据集
2. 按以下结构组织数据：

```
data/
├── cityscapes/
│   ├── leftImg8bit/
│   │   ├── train/
│   │   ├── val/
│   │   └── test/
│   └── gtFine/
│       ├── train/
│       ├── val/
│       └── test/
```

## 使用方法

### 1. 交叉验证训练

```bash
# 5-fold 交叉验证训练 DeepLabV3+ ResNet50
python src/main_refactored.py \
    --data_root /path/to/cityscapes \
    --model deeplabv3plus_resnet50 \
    --k_folds 5 \
    --epochs 50 \
    --batch_size 8 \
    --lr 1e-4 \
    --loss_type combined \
    --use_augmentation

# 使用不同的优化器和调度器
python src/main_refactored.py \
    --data_root /path/to/cityscapes \
    --model deeplabv3plus_resnet101 \
    --k_folds 3 \
    --optimizer adamw \
    --scheduler cosine \
    --epochs 100
```

### 2. 消融研究

```bash
# 运行完整的消融研究
python src/main_refactored.py \
    --data_root /path/to/cityscapes \
    --ablation_study \
    --epochs 30

# 消融研究会自动测试：
# - 不同模型架构 (DeepLabV3 vs DeepLabV3+, 不同骨干网络)
# - 不同损失函数 (CE, Focal, Dice, Combined)
# - 数据增强的影响
# - 不同优化器 (SGD, Adam, AdamW)
# - 不同学习率调度器
```

### 3. 模型评估

```bash
# 评估训练好的模型
python src/evaluate_refactored.py \
    --model deeplabv3plus_resnet50 \
    --checkpoint results/checkpoints/best_model_fold_0.pth \
    --data_root /path/to/cityscapes \
    --split val \
    --save_results

# 评估结果包括：
# - Pixel Accuracy
# - Mean Class Accuracy  
# - Mean IoU
# - Frequency Weighted IoU
# - 每个类别的 IoU 和准确率
# - 推理速度 (FPS)
```

### 4. 模型预测

```bash
# 单张图片预测
python src/predict_refactored.py \
    --model deeplabv3plus_resnet50 \
    --checkpoint results/checkpoints/best_model_fold_0.pth \
    --input /path/to/image.jpg \
    --output results/predictions \
    --visualize

# 批量预测
python src/predict_refactored.py \
    --model deeplabv3plus_resnet50 \
    --checkpoint results/checkpoints/best_model_fold_0.pth \
    --input /path/to/images/ \
    --output results/predictions \
    --visualize
```

## 主要参数说明

### 模型参数
- `--model`: 模型架构选择
- `--output_stride`: 输出步长 (8 或 16)
- `--pretrained`: 是否使用预训练骨干网络

### 训练参数
- `--epochs`: 训练轮数
- `--batch_size`: 批大小
- `--lr`: 学习率
- `--optimizer`: 优化器 (sgd, adam, adamw)
- `--scheduler`: 学习率调度器 (step, cosine, plateau, poly)
- `--loss_type`: 损失函数类型 (ce, focal, dice, combined)

### 交叉验证参数
- `--k_folds`: 交叉验证折数
- `--seed`: 随机种子

### 数据参数
- `--data_root`: 数据集根目录
- `--img_height`: 输入图像高度
- `--img_width`: 输入图像宽度
- `--use_augmentation`: 是否使用数据增强

## 输出文件

### 训练输出
```
results/
├── checkpoints/
│   ├── best_model_fold_0.pth
│   ├── best_model_fold_1.pth
│   └── ...
└── logs/
    ├── cv_results_20231201_120000.json
    └── ablation_results_20231201_120000.json
```

### 评估输出
```
results/evaluation/
└── evaluation_results_val.json
```

### 预测输出
```
results/predictions/
├── image_pred.npy          # 预测标签 (numpy 数组)
├── image_colored.png       # 彩色预测图
└── image_visualization.png # 可视化结果
```

## 消融研究结果分析

消融研究会生成详细的 JSON 报告，包含：

```json
{
  "config": {"name": "DeepLabV3Plus-ResNet50"},
  "mean_miou": 0.7234,
  "std_miou": 0.0123,
  "fold_results": [0.7156, 0.7298, 0.7248]
}
```

可以通过比较不同配置的 `mean_miou` 来分析各组件的贡献。

## 最佳实践建议

### 1. 模型选择
- **高精度**: `deeplabv3plus_resnet101` + `output_stride=8`
- **平衡**: `deeplabv3plus_resnet50` + `output_stride=16`  
- **轻量级**: `deeplabv3plus_mobilenet` + `output_stride=16`

### 2. 训练配置
- **损失函数**: `combined` (结合 CE + Dice + Focal)
- **优化器**: `adamw` with `weight_decay=1e-4`
- **调度器**: `cosine` 或 `poly`
- **数据增强**: 建议开启

### 3. 硬件要求
- **GPU 内存**: 至少 8GB (batch_size=4)
- **推荐配置**: 16GB+ GPU, batch_size=8-16

## 性能基准

在 Cityscapes 验证集上的预期性能：

| 模型 | mIoU | FPS | GPU 内存 |
|------|------|-----|----------|
| DeepLabV3Plus-MobileNet | ~72% | ~45 | ~4GB |
| DeepLabV3Plus-ResNet50 | ~77% | ~25 | ~8GB |
| DeepLabV3Plus-ResNet101 | ~78% | ~18 | ~12GB |

## 故障排除

### 常见问题

1. **CUDA 内存不足**
   - 减小 `batch_size`
   - 使用 `output_stride=16` 而不是 8
   - 选择更轻量的模型

2. **训练速度慢**
   - 增加 `num_workers`
   - 使用更小的输入分辨率
   - 启用混合精度训练

3. **mIoU 较低**
   - 检查数据预处理
   - 尝试不同的损失函数
   - 增加训练轮数
   - 调整学习率

## 引用

如果使用了这个重构版本，请引用原始的 DeepLabV3Plus 论文：

```bibtex
@article{chen2018encoder,
  title={Encoder-decoder with atrous separable convolution for semantic image segmentation},
  author={Chen, Liang-Chieh and Zhu, Yukun and Papandreou, George and Schroff, Florian and Adam, Hartwig},
  journal={ECCV},
  year={2018}
}
```

## 许可证

MIT License - 详见 LICENSE 文件 