import cv2
import matplotlib.pyplot as plt
import numpy as np


class SIFT(object):
    def __init__(self, **kwargs):
        """
        Implement Scale-Invariant Feature Transform(SIFT) algorithm
        :param kwargs: other hyperparameters, such as sigma, blur ratio, border, etc.
        """
        pass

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
