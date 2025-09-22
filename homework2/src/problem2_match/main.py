import cv2
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.distance import cdist

from problem1_sift.main import SIFT


class SimpleDMatch:
    def __init__(self, _queryIdx, _trainIdx, _distance):
        self.queryIdx = _queryIdx
        self.trainIdx = _trainIdx
        self.distance = _distance

    def __lt__(self, other):
        return self.distance < other.distance

    def __repr__(self):
        return f"DMatch(queryIdx={self.queryIdx}, trainIdx={self.trainIdx}, distance={self.distance})"


class CustomBFMatcher:
    def __init__(self, normType=cv2.NORM_L2):
        if normType not in [
            cv2.NORM_L1,
            cv2.NORM_L2,
            cv2.NORM_HAMMING,
            cv2.NORM_HAMMING2,
        ]:
            raise ValueError("Unsupported norm type")
        self.normType = normType

    def knnMatch(self, queryDescriptors, trainDescriptors, k):
        if queryDescriptors is None or trainDescriptors is None:
            print("Warning: Descriptor set is None.")
            return []
        if queryDescriptors.shape[0] == 0 or trainDescriptors.shape[0] == 0:
            print("Warning: Descriptor set is empty.")
            return [[] for _ in range(queryDescriptors.shape[0])]

        num_query = queryDescriptors.shape[0]
        num_train = trainDescriptors.shape[0]

        all_matches = []

        if self.normType == cv2.NORM_L2:
            distances = cdist(queryDescriptors, trainDescriptors, metric="euclidean")
        elif self.normType == cv2.NORM_L1:
            distances = cdist(queryDescriptors, trainDescriptors, metric="cityblock")
        elif self.normType == cv2.NORM_HAMMING or self.normType == cv2.NORM_HAMMING2:
            if queryDescriptors.dtype != np.uint8 or trainDescriptors.dtype != np.uint8:
                raise TypeError("Hamming distance requires uint8 descriptors.")

            distances = (
                cdist(queryDescriptors, trainDescriptors, metric="hamming")
                * queryDescriptors.shape[1]
            )

        else:
            raise NotImplementedError(
                f"Norm type {self.normType} not fully implemented for custom matcher."
            )

        for i in range(num_query):
            dists_i = distances[i, :]

            sorted_train_indices = np.argsort(dists_i)

            k_actual = min(k, num_train)
            best_k_indices = sorted_train_indices[:k_actual]

            matches_for_query_i = []
            for train_idx in best_k_indices:
                match = SimpleDMatch(
                    _queryIdx=i, _trainIdx=train_idx, _distance=dists_i[train_idx]
                )
                matches_for_query_i.append(match)

            all_matches.append(matches_for_query_i)

        return all_matches


class R_SIFT(SIFT):
    def __init__(self, **kwargs):
        """
        Implement Scale-Invariant Feature Transform(SIFT) algorithm with RANSAC
        :param kwargs: other hyperparameters, such as sigma, blur ratio, border, etc.
        """
        super().__init__(**kwargs)

    def _compute_homography(self, src_points, dst_points):
        """
        Compute homography matrix from source to destination points
        :param src_points: array of source points (N, 2)
        :param dst_points: array of destination points (N, 2)
        :return: homography matrix (3, 3)
        """
        if len(src_points) < 4 or len(dst_points) < 4:
            return None

        # Create matrices for solving Ah = b
        A = []
        for i in range(len(src_points)):
            x, y = src_points[i][0], src_points[i][1]
            u, v = dst_points[i][0], dst_points[i][1]

            A.append([x, y, 1, 0, 0, 0, -u * x, -u * y, -u])
            A.append([0, 0, 0, x, y, 1, -v * x, -v * y, -v])

        A = np.asarray(A)

        # Use SVD to solve for homography
        _, _, Vt = np.linalg.svd(A)
        h = Vt[-1]

        # Reshape to 3x3 homography matrix
        H = h.reshape(3, 3)

        # Normalize so that H[2,2] = 1
        H = H / H[2, 2]

        return H

    def _apply_homography(self, H, points):
        """
        Apply homography to points
        :param H: homography matrix (3, 3)
        :param points: points to transform (N, 2)
        :return: transformed points (N, 2)
        """
        # Convert to homogeneous coordinates
        homogeneous_points = np.hstack((points, np.ones((len(points), 1))))

        # Apply homography
        transformed_points = np.dot(H, homogeneous_points.T).T

        # Convert back from homogeneous coordinates
        transformed_points = transformed_points[:, :2] / transformed_points[:, 2:]

        return transformed_points

    def _compute_distance(self, points1, points2):
        """
        Compute Euclidean distance between corresponding points
        :param points1: first set of points (N, 2)
        :param points2: second set of points (N, 2)
        :return: array of distances (N,)
        """
        return np.sqrt(np.sum((points1 - points2) ** 2, axis=1))

    def _ransac(
        self, src_pts, dst_pts, threshold=5.0, max_iterations=1000, confidence=0.99
    ):
        """
        RANSAC algorithm for finding homography matrix
        :param src_pts: source points (N, 2)
        :param dst_pts: destination points (N, 2)
        :param threshold: maximum distance for inliers
        :param max_iterations: maximum number of iterations
        :param confidence: desired confidence level
        :return: homography matrix, mask of inliers
        """
        num_points = len(src_pts)
        best_H = None
        best_inliers = np.zeros(num_points, dtype=bool)
        best_inlier_count = 0

        # Early return if too few points
        if num_points < 4:
            return None, best_inliers

        # Adaptive number of iterations based on inlier ratio
        iterations = max_iterations

        for i in range(iterations):
            # Randomly select 4 point pairs
            indices = np.random.choice(num_points, 4, replace=False)

            # Compute homography from these points
            H = self._compute_homography(src_pts[indices], dst_pts[indices])

            if H is None:
                continue

            # Apply homography to all source points
            transformed_src_pts = self._apply_homography(H, src_pts)

            # Calculate distances between transformed source and destination points
            distances = self._compute_distance(transformed_src_pts, dst_pts)

            # Identify inliers
            inliers = distances < threshold
            inlier_count = np.sum(inliers)

            # If we found a better model, update our best model
            if inlier_count > best_inlier_count:
                best_H = H
                best_inliers = inliers
                best_inlier_count = inlier_count

                # Update number of iterations based on inlier ratio
                inlier_ratio = inlier_count / num_points
                if inlier_ratio > 0:
                    # Number of iterations needed to find a good model with probability 'confidence'
                    # The formula is: log(1-confidence) / log(1-(inlier_ratio^4))
                    new_iterations = np.log(1 - confidence) / np.log(
                        1 - inlier_ratio**4
                    )
                    iterations = min(max_iterations, int(new_iterations))

        # After RANSAC, refine homography using all inliers if we found a good model
        if best_inlier_count >= 4:
            refined_H = self._compute_homography(
                src_pts[best_inliers], dst_pts[best_inliers]
            )
            if refined_H is not None:
                best_H = refined_H

        return best_H, best_inliers

    def match(self, img1, img2, threshold=5.0, max_iterations=1000, confidence=0.99):
        """
        Match keypoints between img1 and img2 and draw lines between the corresponding keypoints with RANSAC,
        you can save the result as an image or just plot it.
        :param img1: float/int array, shape: (height, width, channel)
        :param img2: float/int array, shape: (height, width, channel)
        :param threshold: maximum distance for inliers in RANSAC
        :param max_iterations: maximum number of iterations for RANSAC
        :param confidence: desired confidence level for RANSAC
        :return: matched image, inlier matches
        """
        # Get keypoints and descriptors for both images
        keypoints1, descriptors1 = self.out(img1)
        keypoints2, descriptors2 = self.out(img2)

        print(
            f"Found {len(keypoints1)} keypoints in image 1 and {len(keypoints2)} keypoints in image 2"
        )

        # Create brute-force matcher
        bf = CustomBFMatcher(normType=cv2.NORM_L2)

        # Match descriptors
        matches = bf.knnMatch(descriptors1, descriptors2, k=2)

        # Apply ratio test to find good initial matches
        good_matches = []
        for m, n in matches:
            if m.distance < 0.75 * n.distance:
                good_matches.append(m)

        print(f"Found {len(good_matches)} good matches after ratio test")

        # Extract coordinates of matched keypoints
        src_pts = np.float32([keypoints1[m.queryIdx].pt for m in good_matches]).reshape(
            -1, 2
        )
        dst_pts = np.float32([keypoints2[m.trainIdx].pt for m in good_matches]).reshape(
            -1, 2
        )

        # Apply RANSAC to find inliers
        H, inliers = self._ransac(
            src_pts, dst_pts, threshold, max_iterations, confidence
        )

        # Filter matches using the inliers mask
        inlier_matches = [
            good_matches[i] for i in range(len(good_matches)) if inliers[i]
        ]

        print(f"Found {len(inlier_matches)} inlier matches after RANSAC")

        # Convert SimpleDMatch to cv2.DMatch for drawing
        cv2_good_matches = [
            cv2.DMatch(_queryIdx=m.queryIdx, _trainIdx=m.trainIdx, _distance=m.distance)
            for m in good_matches[:100]  # Limit to 100 for clarity
        ]
        cv2_inlier_matches = [
            cv2.DMatch(_queryIdx=m.queryIdx, _trainIdx=m.trainIdx, _distance=m.distance)
            for m in inlier_matches
        ]

        # Create a visualization of all matches (for comparison)
        all_matches_img = cv2.drawMatches(
            img1,
            keypoints1,
            img2,
            keypoints2,
            cv2_good_matches,  # Use converted matches
            None,
            flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
            matchColor=(0, 255, 0),
        )

        # Create a visualization of inlier matches
        inlier_matches_img = cv2.drawMatches(
            img1,
            keypoints1,
            img2,
            keypoints2,
            cv2_inlier_matches,  # Use converted matches
            None,
            flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
            matchColor=(0, 0, 255),
        )

        # Plot both visualizations
        plt.figure(figsize=(16, 8))

        plt.subplot(1, 2, 1)
        plt.imshow(cv2.cvtColor(all_matches_img, cv2.COLOR_BGR2RGB))
        plt.title(
            f"Initial matches (showing {min(len(good_matches), 100)} of {len(good_matches)})"
        )
        plt.axis("off")

        plt.subplot(1, 2, 2)
        plt.imshow(cv2.cvtColor(inlier_matches_img, cv2.COLOR_BGR2RGB))
        plt.title(
            f"RANSAC inlier matches ({len(inlier_matches)} of {len(good_matches)})"
        )
        plt.axis("off")

        plt.tight_layout()
        plt.savefig("ransac_sift_comparison.png")
        plt.show()

        return inlier_matches_img, inlier_matches, H


if __name__ == "__main__":
    img1_path = "problem2_match/book_reference.jpeg"
    img2_path = "problem2_match/books.jpeg"

    # Load images
    img1 = cv2.imread(img1_path)
    img2 = cv2.imread(img2_path)

    if img1 is None or img2 is None:
        print("Error: Could not read one or both images.")
        print(f"Paths checked: {img1_path}, {img2_path}")
        exit(1)

    # Initialize R_SIFT with default parameters
    r_sift = R_SIFT(sigma=1.6, num_intervals=3, assumed_blur=0.5, image_border_width=5)

    # Match features with RANSAC
    result_img, inlier_matches, homography = r_sift.match(
        img1,
        img2,
        threshold=4.0,  # Distance threshold for inliers (in pixels)
        max_iterations=2000,  # Maximum RANSAC iterations
        confidence=0.99,  # Confidence level
    )

    print(f"Matching complete. Found {len(inlier_matches)} robust matches.")
    print("Homography matrix:")
    print(homography)
