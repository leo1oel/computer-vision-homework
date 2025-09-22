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

    suppressed = non_maximum_suppression(gradient_magnitude, gradient_direction)

    high_threshold = np.percentile(suppressed, 90)
    low_threshold = high_threshold * 0.3

    detection_img = hysteresis_thresholding(suppressed, low_threshold, high_threshold)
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
    """实现2D卷积"""
    k_height, k_width = kernel.shape
    pad_height = k_height // 2
    pad_width = k_width // 2

    # 创建填充后的图像
    height, width = img.shape
    padded_img = np.zeros((height + 2 * pad_height, width + 2 * pad_width))
    padded_img[pad_height : pad_height + height, pad_width : pad_width + width] = img

    # 输出图像
    output = np.zeros_like(img)

    # 执行卷积
    for i in range(height):
        for j in range(width):
            output[i, j] = np.sum(
                padded_img[i : i + k_height, j : j + k_width] * kernel
            )

    return output


def non_maximum_suppression(gradient_magnitude, gradient_direction):
    """非极大值抑制"""
    height, width = gradient_magnitude.shape
    suppressed = np.zeros_like(gradient_magnitude)

    # 将角度转换为度数并归一化到0-180
    angle = np.degrees(gradient_direction) % 180

    for i in range(1, height - 1):
        for j in range(1, width - 1):
            # 确定梯度方向上的相邻像素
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

            # 如果当前像素是局部最大值，则保留
            if gradient_magnitude[i, j] >= max(neighbors):
                suppressed[i, j] = gradient_magnitude[i, j]

    return suppressed


def hysteresis_thresholding(img, low_threshold, high_threshold):
    """双阈值处理和边缘跟踪"""
    height, width = img.shape

    # 初始化强边缘和弱边缘
    strong_edges = img >= high_threshold
    weak_edges = (img >= low_threshold) & (img < high_threshold)

    # 初始化结果图像
    result = np.zeros_like(img)
    result[strong_edges] = 1

    # 边缘跟踪
    dx = [-1, -1, -1, 0, 0, 1, 1, 1]
    dy = [-1, 0, 1, -1, 1, -1, 0, 1]

    # 标记与强边缘相连的弱边缘
    for i in range(1, height - 1):
        for j in range(1, width - 1):
            if weak_edges[i, j]:
                # 检查8邻域是否有强边缘
                for k in range(8):
                    ni, nj = i + dx[k], j + dy[k]
                    if result[ni, nj] == 1:
                        result[i, j] = 1
                        break

    return result


if __name__ == "__main__":
    path = "Hepburn.jpeg"
    img = mpimg.imread(path)

    # =========================================================================================================
    # for testing this demo:
    edge_img = do_canny_edge_detection(img)
    # =========================================================================================================

    # 可视化结果
    plt.figure(figsize=(12, 6))

    plt.subplot(1, 2, 1)
    plt.imshow(img)
    plt.title("原始图像")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.imshow(edge_img, cmap="gray")
    plt.title("Canny边缘检测结果")
    plt.axis("off")

    plt.tight_layout()
    plt.savefig("canny_edge_result.png")
    plt.show()
