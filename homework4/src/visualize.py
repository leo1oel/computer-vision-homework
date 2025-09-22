import json
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


class CVLogVisualizer:
    def __init__(self, output_dir="cv_results"):
        self.train_logs = []
        self.val_logs = []
        self.fold_data = {}
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)

        # 创建时间戳用于文件命名
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    def load_json_logs(self, json_files):
        """
        加载多个JSON文件，每个文件包含一个fold的训练日志
        json_files: list of file paths
        """
        for i, file_path in enumerate(json_files):
            with open(file_path, "r") as f:
                lines = f.readlines()

            fold_train_logs = []
            fold_val_logs = []

            for line in lines:
                try:
                    log_entry = json.loads(line.strip())
                    if log_entry.get("mode") == "train":
                        log_entry["fold"] = i + 1
                        fold_train_logs.append(log_entry)
                    elif log_entry.get("mode") == "val":
                        log_entry["fold"] = i + 1
                        fold_val_logs.append(log_entry)
                except json.JSONDecodeError:
                    continue

            self.fold_data[f"fold_{i + 1}"] = {
                "train": fold_train_logs,
                "val": fold_val_logs,
            }
            self.train_logs.extend(fold_train_logs)
            self.val_logs.extend(fold_val_logs)

    def get_best_performance(self):
        """获取每个fold的最佳mIoU表现"""
        best_performances = {}

        for fold_name, data in self.fold_data.items():
            val_logs = data["val"]
            if val_logs:
                best_miou = max(val_logs, key=lambda x: x.get("mIoU", 0))
                best_performances[fold_name] = best_miou

        return best_performances

    def plot_training_curves(self, figsize=(15, 10), save=True):
        """绘制训练曲线"""
        if not self.train_logs:
            print("No training logs found!")
            return

        # 创建子图
        fig, axes = plt.subplots(2, 2, figsize=figsize)
        fig.suptitle("Cross Validation Training Curves", fontsize=16)

        # 转换为DataFrame
        train_df = pd.DataFrame(self.train_logs)
        val_df = pd.DataFrame(self.val_logs)

        # 1. Training Loss
        ax1 = axes[0, 0]
        for fold in train_df["fold"].unique():
            fold_data = train_df[train_df["fold"] == fold]
            ax1.plot(
                fold_data["iter"], fold_data["loss"], label=f"Fold {fold}", alpha=0.7
            )
        ax1.set_title("Training Loss")
        ax1.set_xlabel("Iteration")
        ax1.set_ylabel("Loss")
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # 2. Training Accuracy
        ax2 = axes[0, 1]
        for fold in train_df["fold"].unique():
            fold_data = train_df[train_df["fold"] == fold]
            ax2.plot(
                fold_data["iter"],
                fold_data["decode.acc_seg"],
                label=f"Fold {fold}",
                alpha=0.7,
            )
        ax2.set_title("Training Segmentation Accuracy")
        ax2.set_xlabel("Iteration")
        ax2.set_ylabel("Accuracy (%)")
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        # 3. Validation mIoU
        if not val_df.empty:
            ax3 = axes[1, 0]
            for fold in val_df["fold"].unique():
                fold_data = val_df[val_df["fold"] == fold]
                ax3.plot(
                    fold_data["iter"],
                    fold_data["mIoU"],
                    label=f"Fold {fold}",
                    alpha=0.7,
                    marker="o",
                    markersize=4,
                )
            ax3.set_title("Validation mIoU")
            ax3.set_xlabel("Iteration")
            ax3.set_ylabel("mIoU")
            ax3.legend()
            ax3.grid(True, alpha=0.3)

            # 4. Validation Overall Accuracy
            ax4 = axes[1, 1]
            for fold in val_df["fold"].unique():
                fold_data = val_df[val_df["fold"] == fold]
                ax4.plot(
                    fold_data["iter"],
                    fold_data["aAcc"],
                    label=f"Fold {fold}",
                    alpha=0.7,
                    marker="o",
                    markersize=4,
                )
            ax4.set_title("Validation Overall Accuracy")
            ax4.set_xlabel("Iteration")
            ax4.set_ylabel("Overall Accuracy")
            ax4.legend()
            ax4.grid(True, alpha=0.3)

        plt.tight_layout()

        if save:
            save_path = self.output_dir / f"training_curves_{self.timestamp}.png"
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
            print(f"Training curves saved to: {save_path}")

        plt.show()

        return fig

    def plot_class_performance(self, figsize=(15, 8), save=True):
        """绘制各类别的IoU性能"""
        if not self.val_logs:
            print("No validation logs found!")
            return

        # 获取最佳性能
        best_performances = self.get_best_performance()

        # 提取IoU数据
        classes = [
            "road",
            "sidewalk",
            "building",
            "wall",
            "fence",
            "pole",
            "traffic light",
            "traffic sign",
            "vegetation",
            "terrain",
            "sky",
            "person",
            "rider",
            "car",
            "truck",
            "bus",
            "train",
            "motorcycle",
            "bicycle",
        ]

        iou_data = []
        for fold_name, perf in best_performances.items():
            fold_ious = []
            for cls in classes:
                iou_key = f"IoU.{cls}"
                fold_ious.append(perf.get(iou_key, 0))
            iou_data.append(fold_ious)

        # 创建热力图
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=figsize)

        # 1. 热力图显示各fold各类别的IoU
        iou_df = pd.DataFrame(
            iou_data,
            index=[f"Fold {i + 1}" for i in range(len(iou_data))],
            columns=classes,
        )

        sns.heatmap(
            iou_df,
            annot=True,
            fmt=".3f",
            cmap="RdYlBu_r",
            ax=ax1,
            cbar_kws={"label": "IoU"},
        )
        ax1.set_title("Class-wise IoU Performance Across Folds")
        ax1.set_xlabel("Classes")
        ax1.set_ylabel("Folds")

        # 2. 平均IoU和标准差
        mean_ious = np.mean(iou_data, axis=0)
        std_ious = np.std(iou_data, axis=0)

        x_pos = np.arange(len(classes))
        ax2.bar(x_pos, mean_ious, yerr=std_ious, capsize=5, alpha=0.7)
        ax2.set_title("Average Class IoU Across Folds (with std)")
        ax2.set_xlabel("Classes")
        ax2.set_ylabel("Average IoU")
        ax2.set_xticks(x_pos)
        ax2.set_xticklabels(classes, rotation=45, ha="right")
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()

        if save:
            save_path = self.output_dir / f"class_performance_{self.timestamp}.png"
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
            print(f"Class performance plot saved to: {save_path}")

            # 保存IoU数据表
            csv_path = self.output_dir / f"class_iou_data_{self.timestamp}.csv"
            iou_df.to_csv(csv_path)
            print(f"Class IoU data saved to: {csv_path}")

        plt.show()

        return iou_df

    def generate_summary_report(self, save=True):
        """生成总结报告"""
        best_performances = self.get_best_performance()

        report_lines = []
        report_lines.append("=" * 60)
        report_lines.append("CROSS VALIDATION SUMMARY REPORT")
        report_lines.append("=" * 60)

        # 总体统计
        mious = [perf["mIoU"] for perf in best_performances.values()]
        aaccs = [perf["aAcc"] for perf in best_performances.values()]

        report_lines.append("\nOverall Performance:")
        report_lines.append(f"  Mean mIoU: {np.mean(mious):.4f} ± {np.std(mious):.4f}")
        report_lines.append(
            f"  Mean Overall Acc: {np.mean(aaccs):.4f} ± {np.std(aaccs):.4f}"
        )

        # 各fold详细表现
        report_lines.append("\nPer-Fold Best Performance:")
        for fold_name, perf in best_performances.items():
            report_lines.append(f"  {fold_name.upper()}:")
            report_lines.append(f"    Iteration: {perf['iter']}")
            report_lines.append(f"    mIoU: {perf['mIoU']:.4f}")
            report_lines.append(f"    Overall Acc: {perf['aAcc']:.4f}")
            report_lines.append(f"    Mean Class Acc: {perf['mAcc']:.4f}")

        # 最佳fold
        best_fold = max(best_performances.items(), key=lambda x: x[1]["mIoU"])
        report_lines.append(f"\nBest Overall Performance: {best_fold[0].upper()}")
        report_lines.append(f"  mIoU: {best_fold[1]['mIoU']:.4f}")
        report_lines.append(f"  Iteration: {best_fold[1]['iter']}")

        # 类别详细分析
        report_lines.append(
            f"\nDetailed Class Performance (Best Fold - {best_fold[0].upper()}):"
        )
        classes = [
            "road",
            "sidewalk",
            "building",
            "wall",
            "fence",
            "pole",
            "traffic light",
            "traffic sign",
            "vegetation",
            "terrain",
            "sky",
            "person",
            "rider",
            "car",
            "truck",
            "bus",
            "train",
            "motorcycle",
            "bicycle",
        ]

        for cls in classes:
            iou_key = f"IoU.{cls}"
            acc_key = f"Acc.{cls}"
            if iou_key in best_fold[1]:
                report_lines.append(
                    f"  {cls:15}: IoU={best_fold[1][iou_key]:.4f}, Acc={best_fold[1].get(acc_key, 0):.4f}"
                )

        # 打印报告
        report_text = "\n".join(report_lines)
        print(report_text)

        if save:
            # 保存文本报告
            report_path = self.output_dir / f"summary_report_{self.timestamp}.txt"
            with open(report_path, "w") as f:
                f.write(report_text)
            print(f"\nSummary report saved to: {report_path}")

            # 保存详细数据为JSON
            json_path = self.output_dir / f"best_performances_{self.timestamp}.json"
            with open(json_path, "w") as f:
                json.dump(best_performances, f, indent=2)
            print(f"Best performances data saved to: {json_path}")

            # 保存为Excel文件
            excel_path = self.output_dir / f"cv_results_{self.timestamp}.xlsx"
            self.save_to_excel(best_performances, excel_path)

        return best_performances

    def save_to_excel(self, best_performances, excel_path):
        """保存结果到Excel文件"""
        try:
            with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
                # 1. 总体性能表
                summary_data = []
                for fold_name, perf in best_performances.items():
                    summary_data.append({
                        "Fold": fold_name,
                        "Iteration": perf["iter"],
                        "mIoU": perf["mIoU"],
                        "Overall_Acc": perf["aAcc"],
                        "Mean_Class_Acc": perf["mAcc"],
                    })

                summary_df = pd.DataFrame(summary_data)
                summary_df.to_excel(writer, sheet_name="Summary", index=False)

                # 2. 类别IoU表
                classes = [
                    "road",
                    "sidewalk",
                    "building",
                    "wall",
                    "fence",
                    "pole",
                    "traffic light",
                    "traffic sign",
                    "vegetation",
                    "terrain",
                    "sky",
                    "person",
                    "rider",
                    "car",
                    "truck",
                    "bus",
                    "train",
                    "motorcycle",
                    "bicycle",
                ]

                iou_data = []
                acc_data = []
                for fold_name, perf in best_performances.items():
                    fold_iou = {"Fold": fold_name}
                    fold_acc = {"Fold": fold_name}
                    for cls in classes:
                        fold_iou[cls] = perf.get(f"IoU.{cls}", 0)
                        fold_acc[cls] = perf.get(f"Acc.{cls}", 0)
                    iou_data.append(fold_iou)
                    acc_data.append(fold_acc)

                iou_df = pd.DataFrame(iou_data)
                acc_df = pd.DataFrame(acc_data)

                iou_df.to_excel(writer, sheet_name="Class_IoU", index=False)
                acc_df.to_excel(writer, sheet_name="Class_Accuracy", index=False)

                # 3. 统计汇总
                stats_data = {
                    "Metric": [
                        "Mean_mIoU",
                        "Std_mIoU",
                        "Mean_Overall_Acc",
                        "Std_Overall_Acc",
                    ],
                    "Value": [
                        np.mean([perf["mIoU"] for perf in best_performances.values()]),
                        np.std([perf["mIoU"] for perf in best_performances.values()]),
                        np.mean([perf["aAcc"] for perf in best_performances.values()]),
                        np.std([perf["aAcc"] for perf in best_performances.values()]),
                    ],
                }
                stats_df = pd.DataFrame(stats_data)
                stats_df.to_excel(writer, sheet_name="Statistics", index=False)

            print(f"Excel file saved to: {excel_path}")

        except ImportError:
            print("openpyxl not installed. Skipping Excel export.")
            print("Install with: pip install openpyxl")

    def save_all_data(self):
        """保存所有原始数据"""
        # 保存训练日志
        if self.train_logs:
            train_df = pd.DataFrame(self.train_logs)
            train_path = self.output_dir / f"train_logs_{self.timestamp}.csv"
            train_df.to_csv(train_path, index=False)
            print(f"Training logs saved to: {train_path}")

        # 保存验证日志
        if self.val_logs:
            val_df = pd.DataFrame(self.val_logs)
            val_path = self.output_dir / f"val_logs_{self.timestamp}.csv"
            val_df.to_csv(val_path, index=False)
            print(f"Validation logs saved to: {val_path}")


# 使用示例
def main():
    # 初始化可视化器 (可以自定义输出目录)
    visualizer = CVLogVisualizer(output_dir="cv_results")

    # 加载JSON文件 (替换为你的文件路径)
    json_files = [
        "/pasteur/u/yiming/homework4/segmentation/work_dirs/cityscapes_kfold/mask2former_internimage_h_fold_1/20250528_084534.log.json",
        "/pasteur/u/yiming/homework4/segmentation/work_dirs/cityscapes_kfold/mask2former_internimage_h_fold_2/20250528_130945.log.json",
        "/pasteur/u/yiming/homework4/segmentation/work_dirs/cityscapes_kfold/mask2former_internimage_h_fold_3/20250528_173416.log.json",
    ]

    # 如果文件存在就加载
    existing_files = [f for f in json_files if Path(f).exists()]
    if existing_files:
        print(f"Loading {len(existing_files)} fold files...")
        visualizer.load_json_logs(existing_files)

        # 生成可视化并保存
        print("Generating training curves...")
        visualizer.plot_training_curves(save=True)

        print("Generating class performance analysis...")
        visualizer.plot_class_performance(save=True)

        # 生成报告并保存
        print("Generating summary report...")
        best_performances = visualizer.generate_summary_report(save=True)

        # 保存所有原始数据
        print("Saving raw data...")
        visualizer.save_all_data()

        print(f"\nAll results saved in: {visualizer.output_dir}")
        print("Files generated:")
        print("  - training_curves_*.png")
        print("  - class_performance_*.png")
        print("  - class_iou_data_*.csv")
        print("  - summary_report_*.txt")
        print("  - best_performances_*.json")
        print("  - cv_results_*.xlsx")
        print("  - train_logs_*.csv")
        print("  - val_logs_*.csv")

    else:
        print("请将你的JSON文件放在正确的路径，并更新json_files列表")
        print("文件格式应该是每行一个JSON对象的日志文件")
        print("示例用法:")
        print("  visualizer = CVLogVisualizer(output_dir='my_results')")
        print("  visualizer.load_json_logs(['fold1.json', 'fold2.json', 'fold3.json'])")


if __name__ == "__main__":
    main()
