import math

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np


def add_gaussian_noise(img, mean=0, sigma=0.1):
    """Add Gaussian noise to the image"""
    row, col = img.shape
    noise = np.random.normal(mean, sigma, (row, col))
    noisy_img = img + noise
    noisy_img = np.clip(noisy_img, 0, 1)
    return noisy_img


def add_salt_pepper_noise(img, prob=0.05):
    """Add salt and pepper noise to the image"""
    row, col = img.shape
    noisy_img = np.copy(img)

    salt_points = np.random.random((row, col)) < prob / 2
    noisy_img[salt_points] = 1

    pepper_points = np.random.random((row, col)) < prob / 2
    noisy_img[pepper_points] = 0

    return noisy_img


def mean_filter(img, kernel_size=3):
    """Mean filter"""
    row, col = img.shape
    pad = kernel_size // 2
    filtered_img = np.zeros((row, col))

    padded_img = np.pad(img, pad, mode="reflect")

    for i in range(row):
        for j in range(col):
            window = padded_img[i : i + kernel_size, j : j + kernel_size]
            filtered_img[i, j] = np.mean(window)

    return filtered_img


def median_filter(img, kernel_size=3):
    """Median filter"""
    row, col = img.shape
    pad = kernel_size // 2
    filtered_img = np.zeros((row, col))

    padded_img = np.pad(img, pad, mode="reflect")

    for i in range(row):
        for j in range(col):
            window = padded_img[i : i + kernel_size, j : j + kernel_size]
            filtered_img[i, j] = np.median(window)

    return filtered_img


def calculate_psnr(original, processed):
    """Calculate Peak Signal-to-Noise Ratio (PSNR)"""
    mse = np.mean((original - processed) ** 2)
    if mse == 0:
        return float("inf")
    max_pixel = 1.0
    psnr = 20 * math.log10(max_pixel / math.sqrt(mse))
    return psnr


if __name__ == "__main__":
    path = "Hepburn.jpeg"
    img = mpimg.imread(path)

    gaussian_sigmas = [0.05, 0.1, 0.2]

    sp_probs = [0.05, 0.1, 0.2]

    kernel_sizes = [3, 5]

    plt.figure(figsize=(15, 12))
    plt.subplot(3, 3, 1)
    plt.imshow(img, cmap="gray")
    plt.title("Original Image")
    plt.axis("off")

    print("Gaussian Noise Denoising Results:")
    for i, sigma in enumerate(gaussian_sigmas):
        noisy_img = add_gaussian_noise(img, sigma=sigma)
        plt.subplot(3, 3, i + 2)
        plt.imshow(noisy_img, cmap="gray")
        plt.title(f"Gaussian Noise (σ={sigma})")
        plt.axis("off")

        print(f"\nNoise Level: σ={sigma}")

        for kernel_size in kernel_sizes:
            mean_filtered = mean_filter(noisy_img, kernel_size)
            median_filtered = median_filter(noisy_img, kernel_size)

            mean_psnr = calculate_psnr(img, mean_filtered)
            median_psnr = calculate_psnr(img, median_filtered)

            print(f"Kernel Size {kernel_size}x{kernel_size}:")
            print(f"  Mean Filter PSNR: {mean_psnr:.2f} dB")
            print(f"  Median Filter PSNR: {median_psnr:.2f} dB")

    print("\nSalt and Pepper Noise Denoising Results:")
    for i, prob in enumerate(sp_probs):
        noisy_img = add_salt_pepper_noise(img, prob=prob)

        plt.subplot(3, 3, i + 5)
        plt.imshow(noisy_img, cmap="gray")
        plt.title(f"Salt and Pepper Noise (p={prob})")
        plt.axis("off")

        print(f"\nNoise Level: p={prob}")

        for kernel_size in kernel_sizes:
            mean_filtered = mean_filter(noisy_img, kernel_size)
            median_filtered = median_filter(noisy_img, kernel_size)

            mean_psnr = calculate_psnr(img, mean_filtered)
            median_psnr = calculate_psnr(img, median_filtered)

            print(f"Kernel Size {kernel_size}x{kernel_size}:")
            print(f"  Mean Filter PSNR: {mean_psnr:.2f} dB")
            print(f"  Median Filter PSNR: {median_psnr:.2f} dB")

            if prob == sp_probs[-1] and kernel_size == kernel_sizes[-1]:
                plt.subplot(3, 3, 8)
                plt.imshow(mean_filtered, cmap="gray")
                plt.title(f"Mean Filter (k={kernel_size})")
                plt.axis("off")

                plt.subplot(3, 3, 9)
                plt.imshow(median_filtered, cmap="gray")
                plt.title(f"Median Filter (k={kernel_size})")
                plt.axis("off")

    plt.tight_layout()
    plt.savefig("denoising_results.png")
    plt.show()
