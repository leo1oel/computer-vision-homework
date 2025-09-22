import cv2
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter


class SIFT(object):
    def __init__(self, **kwargs):
        """
        Implement Scale-Invariant Feature Transform(SIFT) algorithm
        :param kwargs: other hyperparameters, such as sigma, blur ratio, border, etc.
        """
        # Default parameters
        self.sigma = kwargs.get("sigma", 1.6)
        self.num_octaves = kwargs.get("num_octaves", 4)
        self.num_scales = kwargs.get("num_scales", 5)
        self.contrast_threshold = kwargs.get("contrast_threshold", 0.04)
        self.edge_threshold = kwargs.get("edge_threshold", 10)
        self.border = kwargs.get("border", 5)

    def _create_gaussian_pyramid(self, img):
        """Create Gaussian pyramid of images"""
        gaussian_pyramid = []

        # For each octave
        for octave in range(self.num_octaves):
            octave_images = []

            # Base sigma for this octave
            k = 2 ** (1 / (self.num_scales - 3))

            # For each scale in the octave
            for scale in range(self.num_scales):
                sigma = self.sigma * (k**scale)

                # For the first scale of the first octave, use the original image
                if octave == 0 and scale == 0:
                    smoothed = gaussian_filter(img, sigma)
                # For the first scale of other octaves, use the downsampled image from previous octave
                elif scale == 0:
                    prev_octave_img = gaussian_pyramid[octave - 1][
                        -3
                    ]  # -3 corresponds to 2x scaling
                    smoothed = cv2.resize(prev_octave_img, (0, 0), fx=0.5, fy=0.5)
                # For other scales, apply Gaussian blur
                else:
                    prev_img = octave_images[-1]
                    sigma_diff = np.sqrt(
                        sigma**2 - (self.sigma * (k ** (scale - 1))) ** 2
                    )
                    smoothed = gaussian_filter(prev_img, sigma_diff)

                octave_images.append(smoothed)

            gaussian_pyramid.append(octave_images)

        return gaussian_pyramid

    def _create_dog_pyramid(self, gaussian_pyramid):
        """Create Difference of Gaussian (DoG) pyramid"""
        dog_pyramid = []

        for octave_images in gaussian_pyramid:
            dog_octave = []
            for i in range(1, len(octave_images)):
                dog = octave_images[i] - octave_images[i - 1]
                dog_octave.append(dog)
            dog_pyramid.append(dog_octave)

        return dog_pyramid

    def _find_keypoints(self, dog_pyramid):
        """Find keypoint candidates from DoG pyramid"""
        keypoints = []

        for octave_idx, dog_octave in enumerate(dog_pyramid):
            for scale_idx in range(1, len(dog_octave) - 1):
                # Get current DoG image and its neighbors
                current = dog_octave[scale_idx]
                lower = dog_octave[scale_idx - 1]
                upper = dog_octave[scale_idx + 1]

                # Check each pixel (except border)
                for i in range(self.border, current.shape[0] - self.border):
                    for j in range(self.border, current.shape[1] - self.border):
                        # Create 3x3x3 cube around pixel
                        cube = np.stack(
                            [
                                lower[i - 1 : i + 2, j - 1 : j + 2],
                                current[i - 1 : i + 2, j - 1 : j + 2],
                                upper[i - 1 : i + 2, j - 1 : j + 2],
                            ]
                        )

                        center_val = current[i, j]

                        # Check if it's a local extrema (min or max)
                        if center_val == np.max(cube) or center_val == np.min(cube):
                            # Further refine (simplified)
                            if abs(center_val) > self.contrast_threshold:
                                # Calculate scale and orientation (simplified)
                                scale = (
                                    self.sigma
                                    * (2**octave_idx)
                                    * (2 ** ((scale_idx + 1) / (self.num_scales - 3)))
                                )

                                # Calculate orientation based on gradient
                                dy = current[i + 1, j] - current[i - 1, j]
                                dx = current[i, j + 1] - current[i, j - 1]
                                orientation = np.arctan2(dy, dx) * 180 / np.pi
                                if orientation < 0:
                                    orientation += 360

                                keypoints.append(
                                    {
                                        "x": j * (2**octave_idx),
                                        "y": i * (2**octave_idx),
                                        "octave": octave_idx,
                                        "scale": scale,
                                        "orientation": orientation,
                                    }
                                )

        return keypoints

    def _compute_descriptors(self, img, keypoints):
        """Compute SIFT descriptors for keypoints"""
        descriptors = []

        # For each keypoint
        for kp in keypoints:
            x, y = int(kp["x"]), int(kp["y"])
            scale = kp["scale"]
            orientation = kp["orientation"]

            # Skip keypoints near image borders
            if x < 8 or y < 8 or x >= img.shape[1] - 8 or y >= img.shape[0] - 8:
                continue

            # Simple 128-dimensional descriptor (4x4 grid, 8 orientation bins)
            window_size = int(4 * scale)
            if window_size < 8:
                window_size = 8

            # Extract patch around keypoint
            patch = img[
                y - window_size // 2 : y + window_size // 2,
                x - window_size // 2 : x + window_size // 2,
            ]
            if patch.shape[0] != window_size or patch.shape[1] != window_size:
                continue

            # Resize to 16x16
            patch = cv2.resize(patch, (16, 16))

            # Compute gradients
            gx = cv2.Sobel(patch, cv2.CV_64F, 1, 0, ksize=1)
            gy = cv2.Sobel(patch, cv2.CV_64F, 0, 1, ksize=1)

            mag = np.sqrt(gx**2 + gy**2)
            ang = (np.arctan2(gy, gx) * 180 / np.pi) % 360

            # Adjust orientation relative to keypoint orientation
            ang = (ang - orientation) % 360

            # Create histogram
            descriptor = []
            for i in range(4):
                for j in range(4):
                    hist = np.zeros(8)
                    for ki in range(4):
                        for kj in range(4):
                            bin_idx = int(ang[i * 4 + ki, j * 4 + kj] / 45)
                            hist[bin_idx] += mag[i * 4 + ki, j * 4 + kj]
                    descriptor.extend(hist)

            # Normalize descriptor
            descriptor = np.array(descriptor)
            norm = np.linalg.norm(descriptor)
            if norm > 0:
                descriptor /= norm

            descriptors.append(descriptor)

        return np.array(descriptors)

    def out(self, img):
        """
        Implement Scale-Invariant Feature Transform(SIFT) algorithm
        :param img: float/int array, shape: (height, width, channel)
        :return sift_results (keypoints, descriptors)
        """
        # Convert to grayscale if needed
        if len(img.shape) == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            gray = img.copy()

        # Convert to float and normalize
        gray = gray.astype(np.float32) / 255.0

        # Create Gaussian pyramid
        gaussian_pyramid = self._create_gaussian_pyramid(gray)

        # Create DoG pyramid
        dog_pyramid = self._create_dog_pyramid(gaussian_pyramid)

        # Find keypoints
        keypoints = self._find_keypoints(dog_pyramid)

        # Compute descriptors
        descriptors = self._compute_descriptors(gray, keypoints)

        # Convert to cv2 keypoints format for compatibility
        cv_keypoints = []
        for kp in keypoints:
            cv_kp = cv2.KeyPoint()
            cv_kp.pt = (kp["x"], kp["y"])
            cv_kp.size = kp["scale"] * 2
            cv_kp.angle = kp["orientation"]
            cv_keypoints.append(cv_kp)

        return cv_keypoints, descriptors

    def vis(self, img):
        """
        Visualize the key points of the given image
        :param img: float/int array, shape: (height, width, channel)
        """
        # Get keypoints
        keypoints, _ = self.out(img)

        # Create a copy for visualization
        vis_img = img.copy()

        # Draw keypoints with scale and orientation
        cv2.drawKeypoints(
            img, keypoints, vis_img, flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
        )

        # Display the image
        plt.figure(figsize=(12, 10))
        plt.imshow(cv2.cvtColor(vis_img, cv2.COLOR_BGR2RGB))
        plt.title(f"SIFT Keypoints: {len(keypoints)}")
        plt.axis("off")
        plt.savefig("sift_keypoints.jpg", dpi=300, bbox_inches="tight")
        plt.show()

    def match(self, img1, img2):
        """
        Match keypoints between img1 and img2 and draw lines between the corresponding keypoints
        :param img1: float/int array, shape: (height, width, channel)
        :param img2: float/int array, shape: (height, width, channel)
        """
        # Get keypoints and descriptors
        kp1, des1 = self.out(img1)
        kp2, des2 = self.out(img2)

        # Match descriptors using brute force matcher
        matches = []
        for i, des_i in enumerate(des1):
            best_dist = float("inf")
            best_j = -1
            for j, des_j in enumerate(des2):
                dist = np.linalg.norm(des_i - des_j)
                if dist < best_dist:
                    best_dist = dist
                    best_j = j

            # Apply ratio test (simplified)
            if best_dist < 0.75:
                match = cv2.DMatch()
                match.queryIdx = i
                match.trainIdx = best_j
                match.distance = best_dist
                matches.append(match)

        # Sort matches by distance
        matches = sorted(matches, key=lambda x: x.distance)

        # Take only the top matches
        top_matches = matches[:50]

        # Draw matches
        vis_img = cv2.drawMatches(
            img1,
            kp1,
            img2,
            kp2,
            top_matches,
            None,
            flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
        )

        # Display result
        plt.figure(figsize=(16, 10))
        plt.imshow(cv2.cvtColor(vis_img, cv2.COLOR_BGR2RGB))
        plt.title(f"SIFT Matches: {len(top_matches)}")
        plt.axis("off")
        plt.savefig("sift_matches.jpg", dpi=300, bbox_inches="tight")
        plt.show()


if __name__ == "__main__":
    img_path = "school_gate.jpeg"

    kwargs = {
        "sigma": 1.6,
        "num_octaves": 4,
        "num_scales": 5,
        "contrast_threshold": 0.04,
    }

    # Load the image
    img = cv2.imread(img_path)

    # Create SIFT instance
    sift = SIFT(**kwargs)

    # Visualize keypoints
    sift.vis(img)

    # Test invariance properties
    # 1. Translation
    rows, cols = img.shape[:2]
    M = np.float32([[1, 0, 50], [0, 1, 30]])
    translated = cv2.warpAffine(img, M, (cols, rows))
    sift.match(img, translated)

    # 2. Rotation
    M = cv2.getRotationMatrix2D((cols / 2, rows / 2), 45, 1)
    rotated = cv2.warpAffine(img, M, (cols, rows))
    sift.match(img, rotated)

    # 3. Scale
    scaled = cv2.resize(img, None, fx=1.5, fy=1.5)
    scaled = cv2.resize(scaled, (cols, rows))
    sift.match(img, scaled)
