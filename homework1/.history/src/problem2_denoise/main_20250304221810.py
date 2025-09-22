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


def convert_to_grayscale(img):
    """Convert RGB image to grayscale if needed"""
    if len(img.shape) == 3:
        return np.mean(img, axis=2)
    return img


if __name__ == "__main__":
    path = "Hepburn.jpeg"
    img = mpimg.imread(path)

    # Ensure image is grayscale and normalized to [0,1]
    img = convert_to_grayscale(img)
    if img.max() > 1.0:
        img = img / 255.0

    # Parameters for noise and filtering
    gaussian_sigmas = [0.05, 0.1, 0.2]
    sp_probs = [0.05, 0.1, 0.2]
    kernel_sizes = [3, 5]

    # Create a comprehensive figure layout
    plt.figure(figsize=(20, 16))

    # Display original image
    plt.subplot(4, 4, 1)
    plt.imshow(img, cmap="gray", vmin=0, vmax=1)
    plt.title("Original Image")
    plt.axis("off")

    # Results storage for analysis
    gaussian_results = {}
    sp_results = {}

    # Process Gaussian noise
    print("Gaussian Noise Denoising Results:")
    for i, sigma in enumerate(gaussian_sigmas):
        # Add noise
        noisy_img = add_gaussian_noise(img, sigma=sigma)

        # Display noisy image
        plt.subplot(4, 4, i + 2)
        plt.imshow(noisy_img, cmap="gray", vmin=0, vmax=1)
        plt.title(f"Gaussian Noise (σ={sigma})")
        plt.axis("off")

        print(f"\nNoise Level: σ={sigma}")
        gaussian_results[sigma] = {}

        # Apply filters with different kernel sizes
        for k, kernel_size in enumerate(kernel_sizes):
            # Apply mean filter
            mean_filtered = mean_filter(noisy_img, kernel_size)
            mean_psnr = calculate_psnr(img, mean_filtered)

            # Apply median filter
            median_filtered = median_filter(noisy_img, kernel_size)
            median_psnr = calculate_psnr(img, median_filtered)

            # Store results
            gaussian_results[sigma][kernel_size] = {
                "mean_psnr": mean_psnr,
                "median_psnr": median_psnr,
                "mean_img": mean_filtered,
                "median_img": median_filtered,
            }

            print(f"Kernel Size {kernel_size}x{kernel_size}:")
            print(f"  Mean Filter PSNR: {mean_psnr:.2f} dB")
            print(f"  Median Filter PSNR: {median_psnr:.2f} dB")

            # Display filtered results for the highest noise level
            if sigma == gaussian_sigmas[-1]:
                # Display mean filter results
                plt.subplot(4, 4, 5 + k * 2)
                plt.imshow(mean_filtered, cmap="gray", vmin=0, vmax=1)
                plt.title(
                    f"Gaussian + Mean (k={kernel_size})\nPSNR: {mean_psnr:.2f} dB"
                )
                plt.axis("off")

                # Display median filter results
                plt.subplot(4, 4, 6 + k * 2)
                plt.imshow(median_filtered, cmap="gray", vmin=0, vmax=1)
                plt.title(
                    f"Gaussian + Median (k={kernel_size})\nPSNR: {median_psnr:.2f} dB"
                )
                plt.axis("off")

    # Process Salt and Pepper noise
    print("\nSalt and Pepper Noise Denoising Results:")
    for i, prob in enumerate(sp_probs):
        # Add noise
        noisy_img = add_salt_pepper_noise(img, prob=prob)

        # Display noisy image
        plt.subplot(4, 4, i + 10)
        plt.imshow(noisy_img, cmap="gray", vmin=0, vmax=1)
        plt.title(f"Salt & Pepper Noise (p={prob})")
        plt.axis("off")

        print(f"\nNoise Level: p={prob}")
        sp_results[prob] = {}

        # Apply filters with different kernel sizes
        for k, kernel_size in enumerate(kernel_sizes):
            # Apply mean filter
            mean_filtered = mean_filter(noisy_img, kernel_size)
            mean_psnr = calculate_psnr(img, mean_filtered)

            # Apply median filter
            median_filtered = median_filter(noisy_img, kernel_size)
            median_psnr = calculate_psnr(img, median_filtered)

            # Store results
            sp_results[prob][kernel_size] = {
                "mean_psnr": mean_psnr,
                "median_psnr": median_psnr,
                "mean_img": mean_filtered,
                "median_img": median_filtered,
            }

            print(f"Kernel Size {kernel_size}x{kernel_size}:")
            print(f"  Mean Filter PSNR: {mean_psnr:.2f} dB")
            print(f"  Median Filter PSNR: {median_psnr:.2f} dB")

            # Display filtered results for the highest noise level
            if prob == sp_probs[-1]:
                # Display mean filter results
                plt.subplot(4, 4, 13 + k * 2)
                plt.imshow(mean_filtered, cmap="gray", vmin=0, vmax=1)
                plt.title(f"S&P + Mean (k={kernel_size})\nPSNR: {mean_psnr:.2f} dB")
                plt.axis("off")

                # Display median filter results
                plt.subplot(4, 4, 14 + k * 2)
                plt.imshow(median_filtered, cmap="gray", vmin=0, vmax=1)
                plt.title(f"S&P + Median (k={kernel_size})\nPSNR: {median_psnr:.2f} dB")
                plt.axis("off")

    plt.tight_layout()
    plt.savefig("denoising_results.png", dpi=300)
    plt.show()

    # Comparative analysis
    print("\n--- FILTER PERFORMANCE ANALYSIS ---")

    # Find best filter for each noise type
    print("\nBest Filter for Gaussian Noise:")
    for sigma in gaussian_sigmas:
        best_psnr = 0
        best_method = ""
        best_kernel = 0

        for kernel_size in kernel_sizes:
            mean_psnr = gaussian_results[sigma][kernel_size]["mean_psnr"]
            median_psnr = gaussian_results[sigma][kernel_size]["median_psnr"]

            if mean_psnr > best_psnr:
                best_psnr = mean_psnr
                best_method = "Mean Filter"
                best_kernel = kernel_size

            if median_psnr > best_psnr:
                best_psnr = median_psnr
                best_method = "Median Filter"
                best_kernel = kernel_size

        print(
            f"  Noise σ={sigma}: {best_method} with {best_kernel}x{best_kernel} kernel (PSNR: {best_psnr:.2f} dB)"
        )

    print("\nBest Filter for Salt & Pepper Noise:")
    for prob in sp_probs:
        best_psnr = 0
        best_method = ""
        best_kernel = 0

        for kernel_size in kernel_sizes:
            mean_psnr = sp_results[prob][kernel_size]["mean_psnr"]
            median_psnr = sp_results[prob][kernel_size]["median_psnr"]

            if mean_psnr > best_psnr:
                best_psnr = mean_psnr
                best_method = "Mean Filter"
                best_kernel = kernel_size

            if median_psnr > best_psnr:
                best_psnr = median_psnr
                best_method = "Median Filter"
                best_kernel = kernel_size

        print(
            f"  Noise p={prob}: {best_method} with {best_kernel}x{best_kernel} kernel (PSNR: {best_psnr:.2f} dB)"
        )

    # Filter characteristics analysis
    print("\nFilter Characteristics Analysis:")
    print("Mean Filter:")
    print("  Pros: Computationally efficient, good for Gaussian noise reduction")
    print("  Cons: Blurs edges and fine details, poor performance with impulse noise")
    print(
        "  Best for: Images with Gaussian/random noise, when edge preservation is less critical"
    )

    print("\nMedian Filter:")
    print(
        "  Pros: Excellent at preserving edges, very effective against salt & pepper noise"
    )
    print(
        "  Cons: Higher computational complexity, less effective against Gaussian noise"
    )
    print(
        "  Best for: Images with impulse/salt & pepper noise, when edge preservation is important"
    )

    print("\nEffect of Kernel Size:")
    print(
        "  Larger kernels (5x5) provide stronger noise reduction but cause more blurring"
    )
    print("  Smaller kernels (3x3) preserve more details but may leave some noise")
