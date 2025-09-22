import time
from random import sample

import cv2
import matplotlib.pyplot as plt
import numpy as np

from problem1_sift.main import SIFT


class R_SIFT(SIFT):
    def __init__(self, **kwargs):
        """
        Implement Scale-Invariant Feature Transform(SIFT) algorithm with RANSAC
        :param kwargs: other hyperparameters, such as sigma, blur ratio, border, etc.
        """
        # Default parameters if not provided
        if not kwargs:
            kwargs = {
                "sigma": 1.6,
                "num_intervals": 3,
                "assumed_blur": 0.5,
                "image_border_width": 5,
            }

        super().__init__(**kwargs)

    def _find_matches(self, desc1, desc2, ratio_threshold=0.75):
        """
        Find matches between two sets of descriptors using ratio test

        :param desc1: Descriptors from first image
        :param desc2: Descriptors from second image
        :param ratio_threshold: Threshold for Lowe's ratio test
        :return: List of (index1, index2) tuples for matching descriptors
        """
        matches = []

        # For each descriptor in first image
        for i, desc in enumerate(desc1):
            # Calculate distances to all descriptors in second image
            distances = np.sqrt(np.sum((desc2 - desc) ** 2, axis=1))

            # Check if we have at least 2 matches to apply ratio test
            if len(distances) < 2:
                continue

            # Find indices of two closest matches
            indices = np.argsort(distances)
            closest_dist = distances[indices[0]]
            second_closest_dist = distances[indices[1]]

            # Apply ratio test (Lowe's ratio test)
            if closest_dist < ratio_threshold * second_closest_dist:
                matches.append((i, indices[0]))

        return matches

    def _compute_homography(self, src_points, dst_points):
        """
        Compute homography matrix between two sets of corresponding points

        :param src_points: Points from source image (Nx2)
        :param dst_points: Points from destination image (Nx2)
        :return: 3x3 homography matrix or None if computation fails
        """
        # We need at least 4 point pairs to compute homography
        if len(src_points) < 4:
            return None

        # Build the design matrix for homography calculation
        A = []
        for i in range(len(src_points)):
            x, y = src_points[i]
            u, v = dst_points[i]

            A.append([x, y, 1, 0, 0, 0, -u * x, -u * y, -u])
            A.append([0, 0, 0, x, y, 1, -v * x, -v * y, -v])

        A = np.array(A)

        try:
            # Solve homogeneous system using SVD
            _, _, vh = np.linalg.svd(A)

            # Last row of vh is the solution (eigenvector with smallest eigenvalue)
            h = vh[-1].reshape(3, 3)

            # Normalize homography
            h = h / h[2, 2]

            return h
        except np.linalg.LinAlgError:
            # Handle potential numerical issues
            print("SVD computation failed")
            return None

    def _apply_homography(self, points, H):
        """
        Apply homography transformation to points

        :param points: Array of points (Nx2)
        :param H: 3x3 homography matrix
        :return: Transformed points
        """
        # Convert to homogeneous coordinates
        homogeneous = np.column_stack([points, np.ones(len(points))])

        # Apply transformation
        transformed = np.dot(homogeneous, H.T)

        # Handle potential division by zero
        denominator = transformed[:, 2:3]
        denominator[np.abs(denominator) < 1e-10] = 1e-10  # Add small epsilon

        # Convert back to inhomogeneous coordinates
        transformed = transformed[:, :2] / denominator

        return transformed

    def _compute_inliers(self, src_points, dst_points, H, threshold):
        """
        Find inliers based on homography and distance threshold

        :param src_points: Points from source image
        :param dst_points: Points from destination image
        :param H: Homography matrix
        :param threshold: Distance threshold for inlier classification
        :return: Boolean mask of inliers
        """
        # Transform source points
        transformed = self._apply_homography(src_points, H)

        # Calculate Euclidean distances between transformed points and destination points
        distances = np.sqrt(np.sum((transformed - dst_points) ** 2, axis=1))

        # Points with distance below threshold are inliers
        inliers = distances < threshold

        return inliers

    def _ransac(
        self,
        matches,
        keypoints1,
        keypoints2,
        iterations=1000,
        threshold=5.0,
        inlier_ratio=0.6,
    ):
        """
        Apply RANSAC to find robust homography and inliers

        :param matches: List of (idx1, idx2) matching keypoint indices
        :param keypoints1: Keypoints from first image
        :param keypoints2: Keypoints from second image
        :param iterations: Number of RANSAC iterations
        :param threshold: Distance threshold for inlier classification
        :param inlier_ratio: Minimum ratio of inliers to consider a good model
        :return: Best homography matrix and inlier mask
        """
        # Check if we have enough matches
        if len(matches) < 4:
            print("Not enough matches for RANSAC")
            # Return a default homography (identity) and empty inlier mask
            return np.eye(3), np.zeros(len(matches), dtype=bool)

        # Extract matching points
        src_pts = np.array([keypoints1[idx1].pt for idx1, _ in matches])
        dst_pts = np.array([keypoints2[idx2].pt for _, idx2 in matches])

        num_matches = len(matches)
        best_inliers = np.zeros(num_matches, dtype=bool)  # Initialize with empty mask
        best_H = np.eye(3)  # Initialize with identity matrix

        # Perform RANSAC iterations
        for i in range(iterations):
            try:
                # Randomly select 4 point pairs
                if num_matches > 4:
                    sample_indices = sample(range(num_matches), 4)
                else:
                    sample_indices = list(range(num_matches))

                sample_src = src_pts[sample_indices]
                sample_dst = dst_pts[sample_indices]

                # Compute homography from samples
                H = self._compute_homography(sample_src, sample_dst)
                if H is None:
                    continue

                # Find inliers
                inliers = self._compute_inliers(src_pts, dst_pts, H, threshold)
                num_inliers = np.sum(inliers)

                # Update best model if we found more inliers
                if num_inliers > np.sum(best_inliers):
                    best_inliers = inliers
                    best_H = H

                    # Early termination if we found a very good model
                    if num_inliers > num_matches * inlier_ratio:
                        break
            except Exception as e:
                print(f"Error in RANSAC iteration {i}: {e}")
                continue

        # Refine homography using all inliers
        if np.sum(best_inliers) >= 4:
            try:
                inlier_src = src_pts[best_inliers]
                inlier_dst = dst_pts[best_inliers]
                refined_H = self._compute_homography(inlier_src, inlier_dst)
                if refined_H is not None:
                    best_H = refined_H
            except Exception as e:
                print(f"Error refining homography: {e}")

        return best_H, best_inliers

    def match(self, img1, img2):
        """
        Match keypoints between img1 and img2 and draw lines between the corresponding keypoints with RANSAC,
        you can save the result as an image or just plot it.
        :param img1: float/int array, shape: (height, width, channel)
        :param img2: float/int array, shape: (height, width, channel)
        :return your own stuff (DIY is ok)
        """
        print("Extracting SIFT features...")
        start_time = time.time()

        # Get keypoints and descriptors for both images
        keypoints1, descriptors1 = self.out(img1)
        keypoints2, descriptors2 = self.out(img2)

        print(
            f"Found {len(keypoints1)} keypoints in image 1 and {len(keypoints2)} keypoints in image 2"
        )
        print(f"Feature extraction took {time.time() - start_time:.2f} seconds")

        # Match descriptors
        print("Matching descriptors...")
        start_time = time.time()
        initial_matches = self._find_matches(descriptors1, descriptors2)
        print(f"Found {len(initial_matches)} initial matches")
        print(f"Descriptor matching took {time.time() - start_time:.2f} seconds")

        # Apply RANSAC to find inliers
        print("Applying RANSAC...")
        start_time = time.time()
        homography, inlier_mask = self._ransac(initial_matches, keypoints1, keypoints2)

        # Filter matches by inlier mask
        good_matches = [
            match for i, match in enumerate(initial_matches) if inlier_mask[i]
        ]
        print(f"Found {len(good_matches)} robust matches after RANSAC")
        print(f"RANSAC took {time.time() - start_time:.2f} seconds")

        # Prepare visualization
        h1, w1 = img1.shape[:2]
        h2, w2 = img2.shape[:2]

        # Create a new image to display matches
        display_height = max(h1, h2)
        display_width = w1 + w2
        display_img = np.zeros((display_height, display_width, 3), dtype=np.uint8)

        # Copy both images to the display image
        if len(img1.shape) == 2:
            img1_display = cv2.cvtColor(img1, cv2.COLOR_GRAY2BGR)
        else:
            img1_display = (
                img1[:, :, :3]
                if img1.shape[2] >= 3
                else cv2.cvtColor(img1, cv2.COLOR_GRAY2BGR)
            )

        if len(img2.shape) == 2:
            img2_display = cv2.cvtColor(img2, cv2.COLOR_GRAY2BGR)
        else:
            img2_display = (
                img2[:, :, :3]
                if img2.shape[2] >= 3
                else cv2.cvtColor(img2, cv2.COLOR_GRAY2BGR)
            )

        display_img[:h1, :w1] = img1_display
        display_img[:h2, w1 : w1 + w2] = img2_display

        # Separate colors for initial and robust matches
        initial_color = (0, 0, 255)  # Red
        robust_color = (0, 255, 0)  # Green

        # Draw initial matches in red (excluding those that are also robust matches)
        for i, (idx1, idx2) in enumerate(initial_matches):
            if not inlier_mask[i]:
                pt1 = (int(keypoints1[idx1].pt[0]), int(keypoints1[idx1].pt[1]))
                pt2 = (int(keypoints2[idx2].pt[0] + w1), int(keypoints2[idx2].pt[1]))
                cv2.line(display_img, pt1, pt2, initial_color, 1)

        # Draw robust matches in green
        for idx1, idx2 in good_matches:
            pt1 = (int(keypoints1[idx1].pt[0]), int(keypoints1[idx1].pt[1]))
            pt2 = (int(keypoints2[idx2].pt[0] + w1), int(keypoints2[idx2].pt[1]))
            cv2.line(display_img, pt1, pt2, robust_color, 1)

        # Create text labels
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(
            display_img, "Reference Image", (10, 30), font, 1, (255, 255, 255), 2
        )
        cv2.putText(
            display_img, "Query Image", (w1 + 10, 30), font, 1, (255, 255, 255), 2
        )
        cv2.putText(
            display_img,
            f"Initial matches: {len(initial_matches)}",
            (10, h1 - 30),
            font,
            0.7,
            initial_color,
            2,
        )
        cv2.putText(
            display_img,
            f"Robust matches: {len(good_matches)}",
            (10, h1 - 10),
            font,
            0.7,
            robust_color,
            2,
        )

        # Display result
        plt.figure(figsize=(15, 10))
        plt.imshow(cv2.cvtColor(display_img, cv2.COLOR_BGR2RGB))
        plt.title("SIFT Feature Matching with RANSAC")
        plt.axis("off")
        plt.tight_layout()
        plt.savefig("sift_ransac_matches.png", dpi=300, bbox_inches="tight")
        plt.show()

        return display_img, good_matches


if __name__ == "__main__":
    img1_path = "problem2_match/book_reference.jpeg"
    img2_path = "problem2_match/books.jpeg"

    kwargs = {
        "sigma": 1.6,
        "num_intervals": 3,
        "assumed_blur": 0.5,
        "image_border_width": 5,
    }

    # for testing this demo:
    img1 = cv2.imread(img1_path)
    img2 = cv2.imread(img2_path)
    r_sift = R_SIFT(**kwargs)
    r_sift.match(img1, img2)
