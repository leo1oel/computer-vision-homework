import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np


def do_canny_edge_detection(img):
    """
    Implement canny edge detection for 2D image.
    :param img: float/int array, given image, shape: (height, width)
    :return detection results, a 2D image numpy array.
    """
    # 1. Convert the image to grayscale if it's not already
    if len(img.shape) == 3:
        grayscale_img = np.mean(img, axis=2).astype(float)
    else:
        grayscale_img = img.copy().astype(float)

    # 2. Apply Gaussian blur to reduce noise
    grayscale_img = gaussian_blur(grayscale_img, kernel_size=5, sigma=1.4)

    # 3. Compute the gradient magnitude and direction using Sobel filters
    gradient_x, gradient_y = sobel_filters(grayscale_img)
    gradient_magnitude = np.sqrt(gradient_x**2 + gradient_y**2)
    gradient_direction = np.arctan2(gradient_y, gradient_x)

    # 4. Apply non-maximum suppression
    suppressed = non_max_suppression(gradient_magnitude, gradient_direction)

    # 5. Apply double thresholding and 6. Edge tracking by hysteresis
    detection_img = hysteresis_thresholding(suppressed, low_ratio=0.05, high_ratio=0.15)

    return detection_img


def gaussian_kernel(size, sigma=1.0):
    """Generate a 2D Gaussian kernel."""
    size = int(size) // 2
    x, y = np.mgrid[-size : size + 1, -size : size + 1]
    normal = 1 / (2.0 * np.pi * sigma**2)
    g = np.exp(-((x**2 + y**2) / (2.0 * sigma**2))) * normal
    return g / g.sum()


def convolve2d(img, kernel):
    """Apply a 2D convolution using NumPy operations for efficiency."""
    # Get kernel dimensions
    k_height, k_width = kernel.shape
    pad_height, pad_width = k_height // 2, k_width // 2

    # Pad the image
    padded_img = np.pad(
        img, ((pad_height, pad_height), (pad_width, pad_width)), mode="reflect"
    )

    # Create output image (explicitly use float dtype)
    output = np.zeros_like(img, dtype=float)

    # Convolve the image
    for i in range(k_height):
        for j in range(k_width):
            output += (
                kernel[i, j] * padded_img[i : i + img.shape[0], j : j + img.shape[1]]
            )

    return output


def gaussian_blur(img, kernel_size=5, sigma=1.0):
    """Apply Gaussian blur to an image."""
    kernel = gaussian_kernel(kernel_size, sigma)
    return convolve2d(img, kernel)


def sobel_filters(img):
    """Apply Sobel filters to get gradients."""
    sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
    sobel_y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]])

    gradient_x = convolve2d(img, sobel_x)
    gradient_y = convolve2d(img, sobel_y)

    return gradient_x, gradient_y


def non_max_suppression(gradient_magnitude, gradient_direction):
    """Apply non-maximum suppression to the gradient."""
    height, width = gradient_magnitude.shape
    suppressed = np.zeros_like(gradient_magnitude)

    # Convert radians to degrees
    angle = np.rad2deg(gradient_direction) % 180

    for i in range(1, height - 1):
        for j in range(1, width - 1):
            # Get neighboring pixels based on the gradient direction
            if (0 <= angle[i, j] < 22.5) or (157.5 <= angle[i, j] <= 180):
                # Horizontal edge
                neighbor1 = gradient_magnitude[i, j - 1]
                neighbor2 = gradient_magnitude[i, j + 1]
            elif 22.5 <= angle[i, j] < 67.5:
                # 45 degree edge
                neighbor1 = gradient_magnitude[i + 1, j - 1]
                neighbor2 = gradient_magnitude[i - 1, j + 1]
            elif 67.5 <= angle[i, j] < 112.5:
                # Vertical edge
                neighbor1 = gradient_magnitude[i - 1, j]
                neighbor2 = gradient_magnitude[i + 1, j]
            else:
                # 135 degree edge
                neighbor1 = gradient_magnitude[i - 1, j - 1]
                neighbor2 = gradient_magnitude[i + 1, j + 1]

            # Keep the edge only if the current pixel is a local maximum
            if (
                gradient_magnitude[i, j] >= neighbor1
                and gradient_magnitude[i, j] >= neighbor2
            ):
                suppressed[i, j] = gradient_magnitude[i, j]

    return suppressed


def hysteresis_thresholding(img, low_ratio=0.05, high_ratio=0.15):
    """Apply hysteresis thresholding to get final edges."""
    # Calculate thresholds
    high_threshold = img.max() * high_ratio
    low_threshold = high_threshold * low_ratio

    # Create initial edge maps
    strong_edges = img >= high_threshold
    weak_edges = (img >= low_threshold) & (img < high_threshold)

    # Final edge map
    edges = np.zeros_like(img, dtype=bool)
    edges[strong_edges] = True

    # 8-connected neighborhood directions
    directions = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]

    # Keep track of pixels to visit (initially all strong edge pixels)
    to_visit = []
    for i, j in zip(*np.where(strong_edges)):
        to_visit.append((i, j))

    # Process all pixels that need to be visited
    while to_visit:
        i, j = to_visit.pop()

        # Check all neighbors
        for di, dj in directions:
            ni, nj = i + di, j + dj
            # Check boundary and if it's a weak edge not yet processed
            if (
                0 <= ni < img.shape[0]
                and 0 <= nj < img.shape[1]
                and weak_edges[ni, nj]
                and not edges[ni, nj]
            ):
                # Mark as an edge
                edges[ni, nj] = True
                # Add to to_visit to check its neighbors
                to_visit.append((ni, nj))

    return edges.astype(float)


if __name__ == "__main__":
    path = "Hepburn.jpeg"
    img = mpimg.imread(path)

    # Run edge detection
    edge_img = do_canny_edge_detection(img)

    # Display the results
    plt.figure(figsize=(12, 6))
    plt.subplot(1, 2, 1)
    plt.imshow(img, cmap="gray")
    plt.title("Original Image")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.imshow(edge_img, cmap="gray")
    plt.title("Canny Edge Detection")
    plt.axis("off")

    plt.tight_layout()
    plt.show()
