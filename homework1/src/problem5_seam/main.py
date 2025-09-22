import cv2
import matplotlib.pyplot as plt
import numpy as np


class SeamCarver(object):
    def __init__(self):
        pass

    def _calc_energy(self, img):
        """Calculate the energy of the image."""
        if len(img.shape) == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float64)
        else:
            gray = img.astype(np.float64)

        sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)

        energy = np.abs(sobel_x) + np.abs(sobel_y)

        return energy

    def _cumulative_energy_map(self, energy):
        """Use dynamic programming to calculate the cumulative energy map."""
        height, width = energy.shape
        cumulative = energy.copy()

        for i in range(1, height):
            for j in range(width):
                if j == 0:
                    cumulative[i, j] += min(
                        cumulative[i - 1, j], cumulative[i - 1, j + 1]
                    )
                elif j == width - 1:
                    cumulative[i, j] += min(
                        cumulative[i - 1, j - 1], cumulative[i - 1, j]
                    )
                else:
                    cumulative[i, j] += min(
                        cumulative[i - 1, j - 1],
                        cumulative[i - 1, j],
                        cumulative[i - 1, j + 1],
                    )

        return cumulative

    def _find_vertical_seam(self, energy):
        """Find the vertical seam with the minimum energy."""
        height, width = energy.shape

        cumulative = self._cumulative_energy_map(energy)

        seam = np.zeros(height, dtype=np.int32)
        seam[-1] = np.argmin(cumulative[-1])

        for i in range(height - 2, -1, -1):
            j = seam[i + 1]

            if j == 0:
                seam[i] = j + np.argmin(cumulative[i, j : j + 2])
            elif j == width - 1:
                seam[i] = j - 1 + np.argmin(cumulative[i, j - 1 : j + 1])
            else:
                seam[i] = j - 1 + np.argmin(cumulative[i, j - 1 : j + 2])

        return seam

    def _find_horizontal_seam(self, energy):
        """Find the horizontal seam with the minimum energy."""
        return self._find_vertical_seam(energy.T)

    def _remove_vertical_seam(self, img, seam):
        """Remove the vertical seam from the image."""
        height, width, channels = img.shape
        output = np.zeros((height, width - 1, channels), dtype=img.dtype)

        for i in range(height):
            j = seam[i]
            output[i, :j] = img[i, :j]
            output[i, j:] = img[i, j + 1 :]

        return output

    def _remove_horizontal_seam(self, img, seam):
        """Remove the horizontal seam from the image."""
        height, width, channels = img.shape
        output = np.zeros((height - 1, width, channels), dtype=img.dtype)

        for j in range(width):
            i = seam[j]
            output[:i, j] = img[:i, j]
            output[i:, j] = img[i + 1 :, j]

        return output

    def reduce_height(self, img, num_pixels):
        """
        Implement the part of reducing the height of the image in the paper.
        :param img: The given image, a float/integer array, shape: (height, width, channel).
        :param num_pixels: The number of pixels to reduce the height.
        :return: The reduced result, a 3D image numpy array, shape: (height, width, channel).
        """
        reduced_img = img.copy()

        for _ in range(num_pixels):
            energy = self._calc_energy(reduced_img)

            seam = self._find_horizontal_seam(energy)

            reduced_img = self._remove_horizontal_seam(reduced_img, seam)

        return reduced_img

    def reduce_width(self, img, num_pixels):
        """
        Implement the part of reducing the width of the image in the paper.
        :param img: The given image, a float/integer array, shape: (height, width, channel).
        :param num_pixels: The number of pixels to reduce the width.
        :return: The reduced result, a 3D image numpy array, shape: (height, width, channel).
        """
        reduced_img = img.copy()

        for _ in range(num_pixels):
            energy = self._calc_energy(reduced_img)

            seam = self._find_vertical_seam(energy)

            reduced_img = self._remove_vertical_seam(reduced_img, seam)

        return reduced_img


if __name__ == "__main__":
    path = "motor.jpg"
    img = cv2.imread(path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    seam_carver = SeamCarver()
    num_pixels = 100

    reduced_height_img = seam_carver.reduce_height(img, num_pixels)
    reduced_width_img = seam_carver.reduce_width(img, num_pixels)

    plt.figure(figsize=(15, 10))

    plt.subplot(1, 3, 1)
    plt.imshow(img)
    plt.title("Original Image")

    plt.subplot(1, 3, 2)
    plt.imshow(reduced_width_img)
    plt.title("Reduce Width by 100 pixels")

    plt.subplot(1, 3, 3)
    plt.imshow(reduced_height_img)
    plt.title("Reduce Height by 100 pixels")

    plt.savefig("result.png")
    plt.tight_layout()
    plt.show()
