import cv2
import matplotlib.pyplot as plt
import numpy as np

from problem1_sift.main import SIFT


class Stitch(SIFT):
    def __init__(self, **kwargs):
        """
        Implement panorama stitching with RANSAC
        :param kwargs: other hyperparameters of SIFT, such as sigma, blur ratio, border, etc.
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

    def stitch_img_lst(
        self, img_lst, threshold=4.0, max_iterations=2000, confidence=0.99
    ):
        """
        Stitch a list of image in order (NOT RANDOM), you can save the result as an image or just plot it.
        :param img_lst: a list of images, the shape of image is (height, width, channel)
        :param threshold: maximum distance for inliers in RANSAC
        :param max_iterations: maximum number of iterations for RANSAC
        :param confidence: desired confidence level for RANSAC
        :return: the stitched panorama image
        """
        if len(img_lst) < 2:
            print("Need at least two images to stitch.")
            return img_lst[0] if img_lst else None

        # Initialize the result with the first image
        result = img_lst[0].copy()

        # Sequentially stitch each image
        for i in range(1, len(img_lst)):
            print(f"Stitching image {i + 1}/{len(img_lst)}...")

            # Get the current image to be stitched
            current_img = img_lst[i]

            # Find keypoints and descriptors
            keypoints1, descriptors1 = self.out(result)
            keypoints2, descriptors2 = self.out(current_img)

            print(
                f"Found {len(keypoints1)} keypoints in result and {len(keypoints2)} keypoints in image {i + 1}"
            )

            # Match descriptors
            bf = cv2.BFMatcher()
            matches = bf.knnMatch(
                descriptors2, descriptors1, k=2
            )  # Note: We're matching current_img to result

            # Apply ratio test
            good_matches = []
            for m, n in matches:
                if m.distance < 0.75 * n.distance:
                    good_matches.append(m)

            print(f"Found {len(good_matches)} good matches after ratio test")

            # Extract coordinates of matched keypoints
            src_pts = np.float32(
                [keypoints2[m.queryIdx].pt for m in good_matches]
            ).reshape(-1, 2)
            dst_pts = np.float32(
                [keypoints1[m.trainIdx].pt for m in good_matches]
            ).reshape(-1, 2)

            # Apply RANSAC to find homography
            H, inliers = self._ransac(
                src_pts, dst_pts, threshold, max_iterations, confidence
            )

            # Filter matches using the inliers mask
            inlier_matches = [
                good_matches[i] for i in range(len(good_matches)) if inliers[i]
            ]

            print(f"Found {len(inlier_matches)} inlier matches after RANSAC")

            # Visualize matches for debugging
            if len(inlier_matches) > 0:
                matches_img = cv2.drawMatches(
                    current_img,
                    keypoints2,
                    result,
                    keypoints1,
                    inlier_matches[:50],
                    None,
                    flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
                )
                plt.figure(figsize=(12, 6))
                plt.imshow(cv2.cvtColor(matches_img, cv2.COLOR_BGR2RGB))
                plt.title(f"RANSAC inlier matches for image {i + 1}")
                plt.axis("off")
                plt.tight_layout()
                plt.savefig(f"matches_{i}.png")
                plt.close()

            # Get dimensions of both images
            h1, w1 = result.shape[:2]
            h2, w2 = current_img.shape[:2]

            # Find the corners of current_img after applying homography
            corners2 = np.array(
                [[0, 0], [0, h2 - 1], [w2 - 1, h2 - 1], [w2 - 1, 0]], dtype=np.float32
            ).reshape(-1, 1, 2)
            corners2_warped = cv2.perspectiveTransform(corners2, H)

            # Find the minimum and maximum coordinates
            min_x = min(0, np.min(corners2_warped[:, 0, 0]))
            max_x = max(w1, np.max(corners2_warped[:, 0, 0]))
            min_y = min(0, np.min(corners2_warped[:, 0, 1]))
            max_y = max(h1, np.max(corners2_warped[:, 0, 1]))

            # Apply offset to homography
            offset_x = -min_x if min_x < 0 else 0
            offset_y = -min_y if min_y < 0 else 0

            translation_matrix = np.array(
                [[1, 0, offset_x], [0, 1, offset_y], [0, 0, 1]]
            )

            H_translated = translation_matrix @ H

            # Calculate the size of the new canvas
            width = int(max_x + offset_x) + 1
            height = int(max_y + offset_y) + 1

            # Warp the current image
            warped_img = cv2.warpPerspective(current_img, H_translated, (width, height))

            # Create a new canvas for the result
            new_result = np.zeros((height, width, 3), dtype=np.uint8)

            # Place the previous result on the new canvas
            new_result[
                int(offset_y) : int(offset_y) + h1, int(offset_x) : int(offset_x) + w1
            ] = result

            # Blend the images - for simplicity, only copy pixels where result is black
            mask = new_result == 0
            new_result[mask] = warped_img[mask]

            # Update the result for the next iteration
            result = new_result

            # Save intermediate result
            cv2.imwrite(f"panorama_step_{i}.png", result)

        # Display the final result
        plt.figure(figsize=(16, 8))
        plt.imshow(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
        plt.title("Panorama Stitching Result")
        plt.axis("off")
        plt.tight_layout()
        plt.savefig("panorama_result.png")
        plt.show()

        return result


if __name__ == "__main__":
    path = "problem4_stitch/building_image"
    img_lst = []

    # Load images
    for i in range(1, 5):
        img_path = f"{path}/building_{i}.png"
        img = cv2.imread(img_path)
        if img is None:
            print(f"Error: Could not read image from {img_path}")
            exit(1)
        img_lst.append(img)

    # Initialize Stitch with default parameters
    stitch = Stitch(sigma=1.6, num_intervals=3, assumed_blur=0.5, image_border_width=5)

    # Stitch the images
    panorama = stitch.stitch_img_lst(img_lst)

    # Save the result
    cv2.imwrite("panorama_result.png", panorama)
    print("Panorama has been saved as 'panorama_result.png'")
