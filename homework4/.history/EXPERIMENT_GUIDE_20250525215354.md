# 🎓 学术报告实验指南 - 充分利用140G显存

## 📋 实验概览

基于你的140G显存优势，这里是一个完整的实验策略，旨在获得最佳性能和全面的ablation study结果用于学术报告。

## 🚀 第一阶段：训练最佳模型

### 1.1 单个最佳模型训练（推荐开始）

```bash
# 训练最佳单模型，使用交叉验证
python src/train_best_model.py \
    --data_root /path/to/cityscapes \
    --epochs 200 \
    --mode single \
    --cross_validation
```

**配置优化点：**
- 分辨率：512×1024（比标准高一倍）
- 批次大小：16（充分利用显存）
- 模型：DeepLabV3+（最佳架构）
- 损失函数：Combined Loss（CE + Dice + Focal）
- 优化器：AdamW with weight decay
- 学习率调度：Cosine Annealing

**预期结果：**
- MIoU提升：相比基础UNet预期提升15-25%
- 训练时间：约8-12小时
- 最终MIoU：预期达到0.65-0.75

### 1.2 集成模型训练（获得更好结果）

```bash
# 训练多个模型用于集成
python src/train_best_model.py \
    --data_root /path/to/cityscapes \
    --epochs 150 \
    --mode ensemble
```

**集成策略：**
- 模型1：DeepLabV3+ + Combined Loss
- 模型2：ImprovedUNet + Combined Loss（更大批次）
- 模型3：DeepLabV3+ + 不同调度器

**预期结果：**
- 集成MIoU：比单模型再提升2-5%
- 总训练时间：约15-20小时

## 🔬 第二阶段：全面Ablation Study

### 2.1 完整Ablation Study（推荐用于报告）

```bash
# 运行所有类别的ablation study
python src/comprehensive_ablation.py \
    --data_root /path/to/cityscapes \
    --epochs 100 \
    --categories all \
    --save_dir results/comprehensive_ablation
```

**实验类别：**
1. **架构对比** (3个实验)
   - Baseline UNet
   - Improved UNet (residual + attention)
   -- DeepLabV3+ (ASPP)

2. **损失函数对比** (4个实验)
   - CrossEntropy
   - Focal Loss
   - Dice Loss
   - Combined Loss

3. **数据增强对比** (2个实验)
   - 无增强
   - 标准增强

4. **优化器对比** (3个实验)
   - Adam
   - AdamW
   - SGD

5. **学习率对比** (3个实验)
   - 1e-5, 1e-4, 5e-4

6. **批次大小对比** (4个实验)
   - 4, 8, 16, 24

7. **分辨率对比** (2个实验)
   - 256×512, 512×1024

**总实验数：21个**
**预期时间：约30-40小时**

### 2.2 分阶段Ablation（节省时间）

如果时间有限，可以分阶段进行：

```bash
# 阶段1：核心组件对比
python src/comprehensive_ablation.py \
    --data_root /path/to/cityscapes \
    --epochs 80 \
    --categories architecture loss_functions optimization

# 阶段2：超参数调优
python src/comprehensive_ablation.py \
    --data_root /path/to/cityscapes \
    --epochs 60 \
    --categories learning_rate batch_size resolution
```

## 📊 第三阶段：结果分析和可视化

### 3.1 自动生成的分析报告

Ablation study完成后，会自动生成：

1. **CSV总结表** (`ablation_summary.csv`)
2. **学术报告** (`ablation_study_report.md`)
3. **可视化图表**：
   - 各类别性能对比
   - 训练曲线对比
   - 交叉类别分析
   - Top 10配置排名

### 3.2 手动分析和可视化

```bash
# 可视化训练历史
python src/main.py visualize-history \
    --history_file results/best_model/logs/fold_0_history.json \
    --save_dir results/visualizations

# 可视化分割结果
python src/main.py visualize-results \
    --data_root /path/to/cityscapes \
    --checkpoint_path results/best_model/checkpoints/fold_0_best.pth.tar \
    --num_samples 20
```

## 🎯 优化配置建议

### 针对140G显存的优化

```python
# 最佳配置（基于大显存优化）
OPTIMAL_CONFIG = {
    # 模型配置
    "model_type": "deeplabv3plus",
    "loss_type": "combined",
    
    # 训练配置
    "img_height": 512,
    "img_width": 1024,
    "batch_size": 16,  # 可以尝试更大，如20-24
    "epochs": 200,
    
    # 优化器配置
    "optimizer": "adamw",
    "learning_rate": 2e-4,
    "weight_decay": 1e-4,
    "use_cosine_scheduler": True,
    
    # 数据配置
    "use_data_augmentation": True,
    "num_workers": 8,
    
    # 交叉验证
    "k_folds": 5,
}
```

### 进一步优化建议

1. **更大批次大小**：尝试batch_size=20-32
2. **更高分辨率**：如果内存允许，尝试768×1536
3. **混合精度训练**：可以进一步提升速度
4. **梯度累积**：如果想要更大的有效批次大小

## 📈 预期性能提升

| 组件 | 基线 | 优化后 | 提升幅度 |
|------|------|--------|----------|
| 基础UNet | 0.45 | - | 基线 |
| + 更高分辨率 | 0.45 | 0.52 | +15.6% |
| + ImprovedUNet | 0.52 | 0.58 | +11.5% |
| + Combined Loss | 0.58 | 0.63 | +8.6% |
| + 数据增强 | 0.63 | 0.66 | +4.8% |
| + 更大批次 | 0.66 | 0.68 | +3.0% |
| + DeepLabV3+ | 0.68 | 0.72 | +5.9% |
| **总提升** | **0.45** | **0.72** | **+60%** |

## 🕐 时间规划

### 完整实验时间表（约3-4天）

**第1天：**
- 最佳单模型训练（8-12小时）
- 结果分析和可视化（2小时）

**第2-3天：**
- 完整Ablation Study（30-40小时）
- 可以并行运行多个实验

**第4天：**
- 集成模型训练（可选，15-20小时）
- 最终结果整理和报告生成

### 快速实验时间表（约1-2天）

**第1天：**
- 最佳单模型训练，epochs=100（4-6小时）
- 核心Ablation Study（15-20小时）

**第2天：**
- 结果分析和可视化
- 报告撰写

## 📝 学术报告要点

### 1. 方法论部分

- **模型架构**：详细描述UNet、ImprovedUNet、DeepLabV3+的区别
- **损失函数**：解释Combined Loss的设计理念
- **训练策略**：说明数据增强、学习率调度等技巧

### 2. 实验设计部分

- **Ablation Study设计**：系统性地验证每个组件的贡献
- **评估指标**：使用MIoU作为主要指标，解释其重要性
- **交叉验证**：确保结果的可靠性

### 3. 结果分析部分

- **定量结果**：提供详细的数值对比表格
- **定性分析**：展示可视化结果，分析失败案例
- **统计显著性**：报告置信区间和标准差

### 4. 讨论部分

- **组件贡献分析**：哪些改进最有效
- **计算效率分析**：性能提升vs计算成本
- **局限性讨论**：当前方法的不足

## 🚀 开始实验

选择你的实验策略：

1. **完整实验**（推荐用于重要报告）：
```bash
# 先运行最佳模型
python src/train_best_model.py --data_root /your/cityscapes/path --epochs 200 --mode single --cross_validation

# 再运行完整ablation
python src/comprehensive_ablation.py --data_root /your/cityscapes/path --epochs 100 --categories all
```

2. **快速实验**（时间有限）：
```bash
# 快速最佳模型
python src/train_best_model.py --data_root /your/cityscapes/path --epochs 100 --mode single

# 核心ablation
python src/comprehensive_ablation.py --data_root /your/cityscapes/path --epochs 80 --categories architecture loss_functions optimization
```

3. **超快速验证**（测试代码）：
```bash
# 使用现有的快速改进脚本
python src/quick_improve.py --data_root /your/cityscapes/path --epochs 50 --batch_size 16
```

## 💡 额外建议

1. **监控训练**：使用tensorboard或wandb监控训练过程
2. **保存检查点**：定期保存模型以防意外中断
3. **并行实验**：如果有多个GPU，可以并行运行不同实验
4. **结果备份**：及时备份重要的实验结果
5. **文档记录**：详细记录每个实验的配置和结果

开始你的实验吧！🚀 