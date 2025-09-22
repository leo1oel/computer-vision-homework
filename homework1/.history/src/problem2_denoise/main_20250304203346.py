import math

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np


def add_gaussian_noise(img, mean=0, sigma=0.1):
    """添加高斯噪声"""
    row, col = img.shape
    noise = np.random.normal(mean, sigma, (row, col))
    noisy_img = img + noise
    # 裁剪值到[0,1]范围
    noisy_img = np.clip(noisy_img, 0, 1)
    return noisy_img


def add_salt_pepper_noise(img, prob=0.05):
    """添加椒盐噪声"""
    row, col = img.shape
    noisy_img = np.copy(img)

    # 添加盐噪声（白点）
    salt_points = np.random.random((row, col)) < prob / 2
    noisy_img[salt_points] = 1

    # 添加椒噪声（黑点）
    pepper_points = np.random.random((row, col)) < prob / 2
    noisy_img[pepper_points] = 0

    return noisy_img


def mean_filter(img, kernel_size=3):
    """均值滤波"""
    row, col = img.shape
    pad = kernel_size // 2
    filtered_img = np.zeros((row, col))

    # 对图像进行填充
    padded_img = np.pad(img, pad, mode="reflect")

    for i in range(row):
        for j in range(col):
            # 提取窗口并计算均值
            window = padded_img[i : i + kernel_size, j : j + kernel_size]
            filtered_img[i, j] = np.mean(window)

    return filtered_img


def median_filter(img, kernel_size=3):
    """中值滤波"""
    row, col = img.shape
    pad = kernel_size // 2
    filtered_img = np.zeros((row, col))

    # 对图像进行填充
    padded_img = np.pad(img, pad, mode="reflect")

    for i in range(row):
        for j in range(col):
            # 提取窗口并计算中值
            window = padded_img[i : i + kernel_size, j : j + kernel_size]
            filtered_img[i, j] = np.median(window)

    return filtered_img


def calculate_psnr(original, processed):
    """计算峰值信噪比(PSNR)"""
    mse = np.mean((original - processed) ** 2)
    if mse == 0:
        return float("inf")
    max_pixel = 1.0
    psnr = 20 * math.log10(max_pixel / math.sqrt(mse))
    return psnr


def convert_to_grayscale(img):
    """将RGB图像转换为灰度图像"""
    if len(img.shape) == 3:
        return np.mean(img, axis=2)
    return img


if __name__ == "__main__":
    path = "Hepburn.jpeg"
    img = mpimg.imread(path)

    # 确保图像是灰度图
    img_gray = convert_to_grayscale(img)

    # =========================================================================================================
    # 1. 添加噪声; 2. 使用均值/中值滤波器去噪; 3. 计算PSNR
    # =========================================================================================================

    # 高斯噪声参数
    gaussian_sigmas = [0.05, 0.1, 0.2]

    # 椒盐噪声参数
    sp_probs = [0.05, 0.1, 0.2]

    # 滤波器核大小
    kernel_sizes = [3, 5]

    # 创建结果图
    plt.figure(figsize=(15, 12))
    plt.subplot(3, 3, 1)
    plt.imshow(img_gray, cmap="gray")
    plt.title("原始图像")
    plt.axis("off")

    # 处理高斯噪声
    print("高斯噪声去噪结果:")
    for i, sigma in enumerate(gaussian_sigmas):
        # 添加高斯噪声
        noisy_img = add_gaussian_noise(img_gray, sigma=sigma)

        plt.subplot(3, 3, i + 2)
        plt.imshow(noisy_img, cmap="gray")
        plt.title(f"高斯噪声 (σ={sigma})")
        plt.axis("off")

        print(f"\n噪声级别: σ={sigma}")

        # 应用均值滤波和中值滤波
        for kernel_size in kernel_sizes:
            mean_filtered = mean_filter(noisy_img, kernel_size)
            median_filtered = median_filter(noisy_img, kernel_size)

            # 计算PSNR
            mean_psnr = calculate_psnr(img_gray, mean_filtered)
            median_psnr = calculate_psnr(img_gray, median_filtered)

            print(f"核大小 {kernel_size}x{kernel_size}:")
            print(f"  均值滤波 PSNR: {mean_psnr:.2f} dB")
            print(f"  中值滤波 PSNR: {median_psnr:.2f} dB")

    # 处理椒盐噪声
    print("\n椒盐噪声去噪结果:")
    for i, prob in enumerate(sp_probs):
        # 添加椒盐噪声
        noisy_img = add_salt_pepper_noise(img_gray, prob=prob)

        plt.subplot(3, 3, i + 5)
        plt.imshow(noisy_img, cmap="gray")
        plt.title(f"椒盐噪声 (p={prob})")
        plt.axis("off")

        print(f"\n噪声级别: p={prob}")

        # 应用均值滤波和中值滤波
        for kernel_size in kernel_sizes:
            mean_filtered = mean_filter(noisy_img, kernel_size)
            median_filtered = median_filter(noisy_img, kernel_size)

            # 计算PSNR
            mean_psnr = calculate_psnr(img_gray, mean_filtered)
            median_psnr = calculate_psnr(img_gray, median_filtered)

            print(f"核大小 {kernel_size}x{kernel_size}:")
            print(f"  均值滤波 PSNR: {mean_psnr:.2f} dB")
            print(f"  中值滤波 PSNR: {median_psnr:.2f} dB")

            # 显示滤波结果（仅显示最高噪声级别的结果）
            if prob == sp_probs[-1] and kernel_size == kernel_sizes[-1]:
                plt.subplot(3, 3, 8)
                plt.imshow(mean_filtered, cmap="gray")
                plt.title(f"均值滤波 (k={kernel_size})")
                plt.axis("off")

                plt.subplot(3, 3, 9)
                plt.imshow(median_filtered, cmap="gray")
                plt.title(f"中值滤波 (k={kernel_size})")
                plt.axis("off")

    plt.tight_layout()
    plt.savefig("denoising_results.png")
    plt.show()

    print("\n滤波器特性分析:")
    print("均值滤波:")
    print("  优点: 计算简单，对高斯噪声有较好的抑制效果")
    print("  缺点: 会模糊图像边缘，细节保留不佳")
    print("  适用噪声类型: 高斯噪声")

    print("\n中值滤波:")
    print("  优点: 能很好地保留边缘信息，对椒盐噪声有极佳的抑制效果")
    print("  缺点: 计算复杂度较高，对高斯噪声效果一般")
    print("  适用噪声类型: 椒盐噪声")
