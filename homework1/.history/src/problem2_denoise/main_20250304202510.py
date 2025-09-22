from math import log10, sqrt

import cv2
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
from skimage.util import random_noise


def add_gaussian_noise(img, var):
    """添加高斯噪声"""
    return random_noise(img, mode="gaussian", var=var)


def add_salt_pepper_noise(img, amount):
    """添加椒盐噪声"""
    return random_noise(img, mode="s&p", amount=amount)


def mean_filter(img, kernel_size):
    """均值滤波"""
    return cv2.blur(img, (kernel_size, kernel_size))


def median_filter(img, kernel_size):
    """中值滤波"""
    return cv2.medianBlur((img * 255).astype(np.uint8), kernel_size) / 255.0


def calculate_psnr(original, processed):
    """计算PSNR (Peak Signal-to-Noise Ratio)"""
    mse = np.mean((original - processed) ** 2)
    if mse == 0:  # 如果MSE为零，则图像相同
        return float("inf")
    max_pixel = 1.0
    psnr = 20 * log10(max_pixel / sqrt(mse))
    return psnr


if __name__ == "__main__":
    path = "Hepburn.jpeg"
    img = mpimg.imread(path)

    # 转换为灰度图像（如果不是灰度图像）
    if len(img.shape) == 3:
        img_gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    else:
        img_gray = img

    # 确保图像值在[0,1]范围内
    if img_gray.max() > 1.0:
        img_gray = img_gray / 255.0

    # 添加不同级别的高斯噪声
    gaussian_noise_levels = [0.01, 0.05, 0.1]
    gaussian_noisy_images = [
        add_gaussian_noise(img_gray, var) for var in gaussian_noise_levels
    ]

    # 添加不同级别的椒盐噪声
    sp_noise_levels = [0.01, 0.05, 0.1]
    sp_noisy_images = [
        add_salt_pepper_noise(img_gray, amount) for amount in sp_noise_levels
    ]

    # 应用滤波器和计算PSNR
    kernel_sizes = [3, 5]

    # 结果存储
    results = []

    # 处理高斯噪声图像
    for i, noisy_img in enumerate(gaussian_noisy_images):
        for k_size in kernel_sizes:
            # 均值滤波
            mean_filtered = mean_filter(noisy_img, k_size)
            mean_psnr = calculate_psnr(img_gray, mean_filtered)

            # 中值滤波
            median_filtered = median_filter(noisy_img, k_size)
            median_psnr = calculate_psnr(img_gray, median_filtered)

            results.append(
                {
                    "noise_type": "Gaussian",
                    "noise_level": gaussian_noise_levels[i],
                    "filter_type": "Mean",
                    "kernel_size": k_size,
                    "psnr": mean_psnr,
                    "original": img_gray,
                    "noisy": noisy_img,
                    "filtered": mean_filtered,
                }
            )

            results.append(
                {
                    "noise_type": "Gaussian",
                    "noise_level": gaussian_noise_levels[i],
                    "filter_type": "Median",
                    "kernel_size": k_size,
                    "psnr": median_psnr,
                    "original": img_gray,
                    "noisy": noisy_img,
                    "filtered": median_filtered,
                }
            )

    # 处理椒盐噪声图像
    for i, noisy_img in enumerate(sp_noisy_images):
        for k_size in kernel_sizes:
            # 均值滤波
            mean_filtered = mean_filter(noisy_img, k_size)
            mean_psnr = calculate_psnr(img_gray, mean_filtered)

            # 中值滤波
            median_filtered = median_filter(noisy_img, k_size)
            median_psnr = calculate_psnr(img_gray, median_filtered)

            results.append(
                {
                    "noise_type": "Salt & Pepper",
                    "noise_level": sp_noise_levels[i],
                    "filter_type": "Mean",
                    "kernel_size": k_size,
                    "psnr": mean_psnr,
                    "original": img_gray,
                    "noisy": noisy_img,
                    "filtered": mean_filtered,
                }
            )

            results.append(
                {
                    "noise_type": "Salt & Pepper",
                    "noise_level": sp_noise_levels[i],
                    "filter_type": "Median",
                    "kernel_size": k_size,
                    "psnr": median_psnr,
                    "original": img_gray,
                    "noisy": noisy_img,
                    "filtered": median_filtered,
                }
            )

    # 打印结果
    print("去噪结果分析:")
    print("=" * 80)
    print(
        f"{'噪声类型':<15}{'噪声级别':<10}{'滤波器类型':<10}{'核大小':<10}{'PSNR':<10}"
    )
    print("-" * 80)

    for result in results:
        print(
            f"{result['noise_type']:<15}{result['noise_level']:<10.2f}{result['filter_type']:<10}{result['kernel_size']:<10}{result['psnr']:<10.2f}"
        )

    # 可视化部分结果
    plt.figure(figsize=(15, 10))

    # 原始图像
    plt.subplot(3, 3, 1)
    plt.imshow(img_gray, cmap="gray")
    plt.title("原始图像")
    plt.axis("off")

    # 高斯噪声示例
    plt.subplot(3, 3, 2)
    plt.imshow(gaussian_noisy_images[1], cmap="gray")
    plt.title(f"高斯噪声 (var={gaussian_noise_levels[1]})")
    plt.axis("off")

    # 椒盐噪声示例
    plt.subplot(3, 3, 3)
    plt.imshow(sp_noisy_images[1], cmap="gray")
    plt.title(f"椒盐噪声 (amount={sp_noise_levels[1]})")
    plt.axis("off")

    # 高斯噪声 + 均值滤波
    plt.subplot(3, 3, 4)
    filtered_img = next(
        r["filtered"]
        for r in results
        if r["noise_type"] == "Gaussian"
        and r["noise_level"] == gaussian_noise_levels[1]
        and r["filter_type"] == "Mean"
        and r["kernel_size"] == 3
    )
    plt.imshow(filtered_img, cmap="gray")
    plt.title("高斯噪声 + 均值滤波 (3x3)")
    plt.axis("off")

    # 高斯噪声 + 中值滤波
    plt.subplot(3, 3, 5)
    filtered_img = next(
        r["filtered"]
        for r in results
        if r["noise_type"] == "Gaussian"
        and r["noise_level"] == gaussian_noise_levels[1]
        and r["filter_type"] == "Median"
        and r["kernel_size"] == 3
    )
    plt.imshow(filtered_img, cmap="gray")
    plt.title("高斯噪声 + 中值滤波 (3x3)")
    plt.axis("off")

    # 椒盐噪声 + 均值滤波
    plt.subplot(3, 3, 7)
    filtered_img = next(
        r["filtered"]
        for r in results
        if r["noise_type"] == "Salt & Pepper"
        and r["noise_level"] == sp_noise_levels[1]
        and r["filter_type"] == "Mean"
        and r["kernel_size"] == 3
    )
    plt.imshow(filtered_img, cmap="gray")
    plt.title("椒盐噪声 + 均值滤波 (3x3)")
    plt.axis("off")

    # 椒盐噪声 + 中值滤波
    plt.subplot(3, 3, 8)
    filtered_img = next(
        r["filtered"]
        for r in results
        if r["noise_type"] == "Salt & Pepper"
        and r["noise_level"] == sp_noise_levels[1]
        and r["filter_type"] == "Median"
        and r["kernel_size"] == 3
    )
    plt.imshow(filtered_img, cmap="gray")
    plt.title("椒盐噪声 + 中值滤波 (3x3)")
    plt.axis("off")

    plt.tight_layout()
    plt.savefig("denoising_results.png")
    plt.show()

    # 分析结论
    print("\n滤波器特性分析:")
    print("=" * 80)
    print("均值滤波器:")
    print("  优点: 对高斯噪声有较好的抑制效果，实现简单，计算效率高")
    print("  缺点: 会模糊图像边缘，对椒盐噪声效果较差")
    print("  适用噪声类型: 高斯噪声")

    print("\n中值滤波器:")
    print("  优点: 对椒盐噪声有极好的抑制效果，能较好地保留边缘信息")
    print("  缺点: 对高斯噪声效果一般，计算复杂度较高")
    print("  适用噪声类型: 椒盐噪声")
