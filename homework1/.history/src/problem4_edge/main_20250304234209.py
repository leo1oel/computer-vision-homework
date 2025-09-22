import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np


def do_canny_edge_detection(img):
    """
    Implement canny edge detection for 2D image.
    :param img: float/int array, given image, shape: (height, width)
    :return detection results, a 2D image numpy array.
    """
    # =========================================================================================================
    if len(img.shape) == 3:
        gray_img = np.mean(img, axis=2)
    else:
        gray_img = img.copy()

    kernel_size = 5
    sigma = 1.0
    gaussian_kernel = create_gaussian_kernel(kernel_size, sigma)
    smoothed_img = convolve2d(gray_img, gaussian_kernel)

    sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
    sobel_y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]])

    gradient_x = convolve2d(smoothed_img, sobel_x)
    gradient_y = convolve2d(smoothed_img, sobel_y)

    gradient_magnitude = np.sqrt(gradient_x**2 + gradient_y**2)
    gradient_direction = np.arctan2(gradient_y, gradient_x)

    gradient_magnitude = gradient_magnitude / np.max(gradient_magnitude) * 255

    suppressed = non_maximum_suppression(gradient_magnitude, gradient_direction)
    print(suppressed)
    high_threshold = np.percentile(suppressed, 70)
    low_threshold = high_threshold * 0.1

    detection_img = hysteresis_thresholding(suppressed, low_threshold, high_threshold)
    plt.figure(figsize=(15, 10))
    plt.subplot(2, 2, 1)
    plt.imshow(gray_img, cmap="gray")
    plt.title("Grayscale Image")

    plt.subplot(2, 2, 2)
    plt.imshow(gradient_magnitude, cmap="gray")
    plt.title("Gradient Magnitude")

    plt.subplot(2, 2, 3)
    plt.imshow(suppressed, cmap="gray")
    plt.title("After Non-Maximum Suppression")

    plt.subplot(2, 2, 4)
    plt.imshow(detection_img, cmap="gray")
    plt.title("Final Edge Detection")

    plt.tight_layout()
    plt.show()
    # =========================================================================================================
    return detection_img


def create_gaussian_kernel(size, sigma):
    """Create a Gaussian kernel"""
    kernel = np.zeros((size, size))
    center = size // 2

    for i in range(size):
        for j in range(size):
            x, y = i - center, j - center
            kernel[i, j] = np.exp(-(x**2 + y**2) / (2 * sigma**2))

    return kernel / np.sum(kernel)


def convolve2d(img, kernel):
    """Convolve 2D image with a kernel"""
    k_height, k_width = kernel.shape
    pad_height = k_height // 2
    pad_width = k_width // 2

    height, width = img.shape
    padded_img = np.zeros((height + 2 * pad_height, width + 2 * pad_width))
    padded_img[pad_height : pad_height + height, pad_width : pad_width + width] = img

    output = np.zeros_like(img)

    for i in range(height):
        for j in range(width):
            output[i, j] = np.sum(
                padded_img[i : i + k_height, j : j + k_width] * kernel
            )

    return output


def non_maximum_suppression(gradient_magnitude, gradient_direction):
    """Non-maximum suppression"""
    height, width = gradient_magnitude.shape
    suppressed = np.zeros_like(gradient_magnitude)

    angle = np.degrees(gradient_direction) % 180

    for i in range(1, height - 1):
        for j in range(1, width - 1):
            if (0 <= angle[i, j] < 22.5) or (157.5 <= angle[i, j] <= 180):
                neighbors = [gradient_magnitude[i, j - 1], gradient_magnitude[i, j + 1]]
            elif 22.5 <= angle[i, j] < 67.5:
                neighbors = [
                    gradient_magnitude[i - 1, j + 1],
                    gradient_magnitude[i + 1, j - 1],
                ]
            elif 67.5 <= angle[i, j] < 112.5:
                neighbors = [gradient_magnitude[i - 1, j], gradient_magnitude[i + 1, j]]
            else:  # 112.5 <= angle[i, j] < 157.5
                neighbors = [
                    gradient_magnitude[i - 1, j - 1],
                    gradient_magnitude[i + 1, j + 1],
                ]

            if gradient_magnitude[i, j] >= max(neighbors):
                suppressed[i, j] = gradient_magnitude[i, j]

    return suppressed


def hysteresis_thresholding(img, low_threshold, high_threshold):
    """Hysteresis thresholding"""
    height, width = img.shape

    strong_edges = img >= high_threshold
    weak_edges = (img >= low_threshold) & (img < high_threshold)
    print(strong_edges)
    print(weak_edges)
    print(f"High threshold: {high_threshold}, Low threshold: {low_threshold}")
    print(f"Number of strong edges: {np.sum(img >= high_threshold)}")
    print(
        f"Number of weak edges: {np.sum((img >= low_threshold) & (img < high_threshold))}"
    )
    result = np.zeros_like(img)
    result[strong_edges] = 1

    dx = [-1, -1, -1, 0, 0, 1, 1, 1]
    dy = [-1, 0, 1, -1, 1, -1, 0, 1]

    edge_found = True
    while edge_found:
        edge_found = False
        for i in range(1, height - 1):
            for j in range(1, width - 1):
                if weak_edges[i, j] and result[i, j] == 0:
                    for k in range(8):
                        ni, nj = i + dx[k], j + dy[k]
                        if result[ni, nj] == 1:
                            result[i, j] = 1
                            edge_found = True
                            break

    return result


if __name__ == "__main__":
    path = "Hepburn.jpeg"
    img = mpimg.imread(path)

    # =========================================================================================================
    # for testing this demo:
    edge_img = do_canny_edge_detection(img)
    # =========================================================================================================

    # plt.figure(figsize=(12, 6))

    # plt.subplot(1, 2, 1)
    # if len(img.shape) == 2 or (len(img.shape) == 3 and img.shape[2] == 1):
    #     plt.imshow(img, cmap="gray")
    # else:
    #     plt.imshow(img)
    # plt.title("Original Image")
    # plt.axis("off")

    # plt.subplot(1, 2, 2)
    # plt.imshow(edge_img, cmap="gray")
    # plt.title("Canny Edge Detection Result")
    # plt.axis("off")

    # plt.tight_layout()
    # plt.savefig("canny_edge_result.png")
    # plt.show()
