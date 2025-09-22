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

    def _compute_descriptor_distance(self, desc1, desc2):
        """
        Compute Euclidean distance between two SIFT descriptors
        :param desc1: first descriptor
        :param desc2: second descriptor
        :return: distance value
        """
        return np.sqrt(np.sum((desc1 - desc2) ** 2))

    def _match_descriptors(self, descriptors1, descriptors2, k=2):
        """
        Custom implementation of k-nearest neighbors matching for descriptors
        :param descriptors1: descriptors from first image
        :param descriptors2: descriptors from second image
        :param k: number of nearest neighbors to find
        :return: list of DMatch-like objects
        """
        matches = []

        # Create a simple Match class to mimic cv2.DMatch
        class Match:
            def __init__(self, queryIdx, trainIdx, distance):
                self.queryIdx = queryIdx
                self.trainIdx = trainIdx
                self.distance = distance

        # For each descriptor in the first image
        for i, desc1 in enumerate(descriptors1):
            # Compute distances to all descriptors in the second image
            distances = []
            for j, desc2 in enumerate(descriptors2):
                dist = self._compute_descriptor_distance(desc1, desc2)
                distances.append((j, dist))

            # Sort by distance
            distances.sort(key=lambda x: x[1])

            # Take k closest matches
            closest_matches = []
            for j in range(min(k, len(distances))):
                trainIdx, distance = distances[j]
                closest_matches.append(Match(i, trainIdx, distance))

            matches.append(closest_matches)

        return matches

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

        # Use our custom matcher instead of cv2.BFMatcher
        matches = self._match_descriptors(descriptors1, descriptors2, k=2)

        # Apply ratio test to find good initial matches
        good_matches = []
        for m_n in matches:
            if len(m_n) >= 2:  # Make sure we have at least 2 matches for the ratio test
                m, n = m_n[0], m_n[1]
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

        # Create a visualization of all matches (for comparison)
        all_matches_img = self._draw_matches(
            img1,
            keypoints1,
            img2,
            keypoints2,
            good_matches[:100],  # Limit to 100 for clarity
            matchColor=(0, 255, 0),
        )

        # Create a visualization of inlier matches
        inlier_matches_img = self._draw_matches(
            img1, keypoints1, img2, keypoints2, inlier_matches, matchColor=(0, 0, 255)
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

    def _draw_matches(
        self, img1, keypoints1, img2, keypoints2, matches, matchColor=(0, 255, 0)
    ):
        """
        Custom implementation to draw the matches between images
        :param img1: first image
        :param keypoints1: keypoints from first image
        :param img2: second image
        :param keypoints2: keypoints from second image
        :param matches: list of matches
        :param matchColor: color to draw the matches
        :return: image with drawn matches
        """
        # Create a new image by placing img1 and img2 side by side
        h1, w1 = img1.shape[:2]
        h2, w2 = img2.shape[:2]

        # Create the output image
        output_img = np.zeros((max(h1, h2), w1 + w2, 3), dtype=np.uint8)
        output_img[:h1, :w1] = img1
        output_img[:h2, w1 : w1 + w2] = img2

        # Draw lines between matching keypoints
        for match in matches:
            # Get the matching keypoints for each image
            img1_idx = match.queryIdx
            img2_idx = match.trainIdx

            # Get the coordinates
            (x1, y1) = keypoints1[img1_idx].pt
            (x2, y2) = keypoints2[img2_idx].pt

            # Draw a line between the matched keypoints
            cv2.line(
                output_img, (int(x1), int(y1)), (int(x2) + w1, int(y2)), matchColor, 1
            )

            # Draw circles around the keypoints
            cv2.circle(output_img, (int(x1), int(y1)), 4, matchColor, 1)
            cv2.circle(output_img, (int(x2) + w1, int(y2)), 4, matchColor, 1)

        return output_img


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
