# src/example_usage.py
"""
DeepLabV3Plus 重构版本使用示例
演示如何使用交叉验证和消融研究功能
"""


def run_command(cmd, description):
    """运行命令并打印描述"""
    print(f"\n{'=' * 60}")
    print(f"运行: {description}")
    print(f"命令: {cmd}")
    print("=" * 60)

    # 注释掉实际执行，只显示命令
    # result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    # if result.returncode != 0:
    #     print(f"错误: {result.stderr}")
    # else:
    #     print(f"成功: {result.stdout}")
    print("(命令已准备好，取消注释 subprocess.run 来实际执行)")


def main():
    """主函数 - 演示各种使用场景"""

    # 数据路径 (请根据实际情况修改)
    data_root = "/path/to/your/cityscapes/data"

    print("DeepLabV3Plus 重构版本使用示例")
    print("请确保已经安装了所有依赖: pip install -r requirements.txt")
    print(f"请将数据路径修改为实际路径: {data_root}")

    # 1. 快速训练示例 (小规模测试)
    cmd1 = f"""python src/main_refactored.py \\
    --data_root {data_root} \\
    --model deeplabv3plus_mobilenet \\
    --k_folds 3 \\
    --epochs 5 \\
    --batch_size 4 \\
    --lr 1e-3 \\
    --img_height 128 \\
    --img_width 256 \\
    --run_id quick_test"""

    run_command(cmd1, "快速训练测试 (3-fold, 5 epochs, 小分辨率)")

    # 2. 标准交叉验证训练
    cmd2 = f"""python src/main_refactored.py \\
    --data_root {data_root} \\
    --model deeplabv3plus_resnet50 \\
    --k_folds 5 \\
    --epochs 50 \\
    --batch_size 8 \\
    --lr 1e-4 \\
    --loss_type combined \\
    --optimizer adamw \\
    --scheduler cosine \\
    --use_augmentation \\
    --run_id standard_training"""

    run_command(cmd2, "标准 5-fold 交叉验证训练")

    # 3. 高精度训练 (ResNet101 + OS8)
    cmd3 = f"""python src/main_refactored.py \\
    --data_root {data_root} \\
    --model deeplabv3plus_resnet101 \\
    --output_stride 8 \\
    --k_folds 5 \\
    --epochs 100 \\
    --batch_size 4 \\
    --lr 5e-5 \\
    --loss_type combined \\
    --optimizer adamw \\
    --scheduler poly \\
    --use_augmentation \\
    --run_id high_accuracy"""

    run_command(cmd3, "高精度训练 (ResNet101 + Output Stride 8)")

    # 4. 消融研究
    cmd4 = f"""python src/main_refactored.py \\
    --data_root {data_root} \\
    --ablation_study \\
    --epochs 20 \\
    --batch_size 8 \\
    --run_id ablation_study"""

    run_command(cmd4, "完整消融研究")

    # 5. 模型评估
    cmd5 = f"""python src/evaluate_refactored.py \\
    --model deeplabv3plus_resnet50 \\
    --checkpoint results/checkpoints/best_model_fold_0.pth \\
    --data_root {data_root} \\
    --split val \\
    --batch_size 8 \\
    --save_results"""

    run_command(cmd5, "模型评估")

    # 6. 单张图片预测
    cmd6 = """python src/predict_refactored.py \\
    --model deeplabv3plus_resnet50 \\
    --checkpoint results/checkpoints/best_model_fold_0.pth \\
    --input /path/to/test/image.jpg \\
    --output results/predictions \\
    --visualize"""

    run_command(cmd6, "单张图片预测")

    # 7. 批量预测
    cmd7 = """python src/predict_refactored.py \\
    --model deeplabv3plus_resnet50 \\
    --checkpoint results/checkpoints/best_model_fold_0.pth \\
    --input /path/to/test/images/ \\
    --output results/predictions \\
    --visualize"""

    run_command(cmd7, "批量图片预测")

    # 8. 轻量级模型训练 (MobileNet)
    cmd8 = f"""python src/main_refactored.py \\
    --data_root {data_root} \\
    --model deeplabv3plus_mobilenet \\
    --k_folds 5 \\
    --epochs 80 \\
    --batch_size 16 \\
    --lr 2e-4 \\
    --loss_type focal \\
    --optimizer adam \\
    --scheduler step \\
    --use_augmentation \\
    --run_id lightweight_model"""

    run_command(cmd8, "轻量级模型训练 (MobileNet)")

    print(f"\n{'=' * 60}")
    print("使用建议:")
    print("1. 首先运行快速测试确保环境配置正确")
    print("2. 根据GPU内存调整batch_size")
    print("3. 消融研究会花费较长时间，建议在充足时间时运行")
    print("4. 高精度训练需要更多GPU内存和时间")
    print("5. 查看 README_refactored.md 获取更多详细信息")
    print("=" * 60)


if __name__ == "__main__":
    main()
