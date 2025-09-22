import os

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

    def find_homography_ransac(self, src_pts, dst_pts, max_iters=1000, threshold=5.0):
        """
        Find homography using RANSAC
        :param src_pts: source points (from the image to be warped)
        :param dst_pts: destination points (from the reference image)
        :param max_iters: maximum number of RANSAC iterations
        :param threshold: inlier threshold
        :return: homography matrix (maps src to dst), mask for inliers
        """
        if len(src_pts) < 4:
            print(f"Not enough points for RANSAC: {len(src_pts)}")
            return None, None

        src_pts = src_pts.reshape(-1, 2)
        dst_pts = dst_pts.reshape(-1, 2)
        num_points = len(src_pts)

        best_inliers = 0
        best_H = None
        best_mask = np.zeros(num_points, dtype=np.uint8)

        for _ in range(max_iters):
            # Randomly select 4 points
            indices = np.random.choice(num_points, 4, replace=False)
            src_sample = src_pts[indices]
            dst_sample = dst_pts[indices]

            try:
                # Calculate homography using these 4 points
                H = cv2.getPerspectiveTransform(
                    src_sample.astype(np.float32), dst_sample.astype(np.float32)
                )

                # Check if H is valid
                if np.isinf(H).any() or np.isnan(H).any():
                    continue

                # Transform all source points
                src_transformed = cv2.perspectiveTransform(
                    src_pts.reshape(-1, 1, 2).astype(np.float32), H
                ).reshape(-1, 2)

                # Calculate distances
                distances = np.sqrt(np.sum((src_transformed - dst_pts) ** 2, axis=1))

                # Create mask for inliers
                mask = (distances < threshold).astype(np.uint8)
                inliers = np.sum(mask)

                # Update if better
                if inliers > best_inliers:
                    best_inliers = inliers
                    best_H = H
                    best_mask = mask

                    # Early termination if good enough
                    if inliers > 0.8 * num_points:
                        break

            except:
                # Skip invalid configurations
                continue

        # If we have a good homography, refine it using all inliers
        if best_inliers >= 4:
            inlier_src_pts = src_pts[best_mask == 1]
            inlier_dst_pts = dst_pts[best_mask == 1]

            try:
                # Refine homography using all inliers
                if len(inlier_src_pts) > 4:
                    refined_H, _ = cv2.findHomography(
                        inlier_src_pts.reshape(-1, 1, 2).astype(np.float32),
                        inlier_dst_pts.reshape(-1, 1, 2).astype(np.float32),
                        0,  # Using all points, no RANSAC
                    )
                    if not (np.isinf(refined_H).any() or np.isnan(refined_H).any()):
                        best_H = refined_H
            except:
                # If refinement fails, keep the best homography from RANSAC
                pass

        return best_H, best_mask.reshape(-1, 1)

    def stitch_img_lst(self, img_lst):
        """
        Stitch a list of image in order (NOT RANDOM),
        you can save the result as an image or just plot it.
        :param img_lst: a list of images, the shape of image is (height, width, channel)
        :return your own stuff (DIY is ok)
        """
        if not img_lst or len(img_lst) < 2:
            print("Need at least two images to stitch")
            return None

        # Start with the first image as the reference
        result = img_lst[0].copy()

        # For each pair of consecutive images
        for i in range(1, len(img_lst)):
            print(f"Stitching image {i + 1}/{len(img_lst)}...")

            # Get the current image
            img = img_lst[i].copy()

            # Extract keypoints and descriptors
            kp1, desc1 = self.out(result)  # Reference image
            kp2, desc2 = self.out(img)  # Image to be warped

            # Match descriptors (from img to result)
            bf = cv2.BFMatcher()
            matches = bf.knnMatch(desc2, desc1, k=2)

            # Apply ratio test
            good_matches = []
            for m, n in matches:
                if m.distance < 0.75 * n.distance:
                    good_matches.append(m)

            # Visualize matches
            match_img = cv2.drawMatches(
                img,
                kp2,
                result,
                kp1,
                good_matches[:50],
                None,
                flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
            )
            plt.figure(figsize=(12, 6))
            plt.imshow(cv2.cvtColor(match_img, cv2.COLOR_BGR2RGB))
            plt.title(f"Feature Matches between images {i + 1} and reference")
            plt.axis("off")
            plt.tight_layout()
            plt.show()

            # Extract matched keypoints
            if len(good_matches) < 4:
                print(
                    f"Not enough matches found between images {i + 1} and reference, skipping"
                )
                continue

            # Points from img (source)
            src_pts = np.float32([kp2[m.queryIdx].pt for m in good_matches]).reshape(
                -1, 1, 2
            )
            # Points from result (destination)
            dst_pts = np.float32([kp1[m.trainIdx].pt for m in good_matches]).reshape(
                -1, 1, 2
            )

            # Find homography using RANSAC (maps img to result)
            H, mask = self.find_homography_ransac(src_pts, dst_pts)

            if H is None:
                print(
                    f"Failed to find homography between images {i + 1} and reference, skipping"
                )
                continue

            # Calculate the panorama dimensions
            h1, w1 = result.shape[:2]  # Reference dimensions
            h2, w2 = img.shape[:2]  # Current image dimensions

            # Get the corners of both images
            corners1 = np.array(
                [[0, 0], [0, h1], [w1, h1], [w1, 0]], dtype=np.float32
            ).reshape(-1, 1, 2)
            corners2 = np.array(
                [[0, 0], [0, h2], [w2, h2], [w2, 0]], dtype=np.float32
            ).reshape(-1, 1, 2)

            # Transform corners of img to result's coordinate system
            corners2_transformed = cv2.perspectiveTransform(corners2, H)

            # Combine all corners to get the full extent
            all_corners = np.concatenate((corners1, corners2_transformed), axis=0)

            # Find min and max coordinates
            x_min, y_min = np.int32(all_corners.min(axis=0).ravel() - 0.5)
            x_max, y_max = np.int32(all_corners.max(axis=0).ravel() + 0.5)

            # Adjust homography for the offset
            translation = np.array([[1, 0, -x_min], [0, 1, -y_min], [0, 0, 1]])
            H_adjusted = translation @ H

            # Create the panorama canvas
            panorama_width = x_max - x_min
            panorama_height = y_max - y_min
            panorama = np.zeros((panorama_height, panorama_width, 3), dtype=np.uint8)

            # Warp the new image onto the panorama
            warped_img = cv2.warpPerspective(
                img, H_adjusted, (panorama_width, panorama_height)
            )

            # Place the reference image on the panorama
            offset_x = -x_min
            offset_y = -y_min
            panorama[offset_y : offset_y + h1, offset_x : offset_x + w1] = result

            # Create a mask for the warped image
            gray_warped = cv2.cvtColor(warped_img, cv2.COLOR_BGR2GRAY)
            _, mask_warped = cv2.threshold(gray_warped, 1, 255, cv2.THRESH_BINARY)

            # Create a mask for the reference image
            mask_ref = np.zeros((panorama_height, panorama_width), dtype=np.uint8)
            mask_ref[offset_y : offset_y + h1, offset_x : offset_x + w1] = 255

            # Find the overlap region
            overlap = cv2.bitwise_and(mask_warped, mask_ref)

            # Create a blending mask for the overlap region
            # This creates a gradual transition in the overlap area
            overlap_float = overlap.astype(np.float32) / 255.0

            # Calculate distance transforms for the overlap area
            # These measure the distance to the boundary of each image
            dt_warped = cv2.distanceTransform(mask_warped, cv2.DIST_L2, 3)
            dt_ref = cv2.distanceTransform(mask_ref, cv2.DIST_L2, 3)

            # Normalize the distance transforms in the overlap region
            dt_sum = np.zeros_like(dt_warped)
            mask_indices = overlap > 0
            dt_sum[mask_indices] = dt_warped[mask_indices] + dt_ref[mask_indices]

            # Avoid division by zero
            dt_sum[dt_sum == 0] = 1.0

            # Create weight maps for blending
            weight_warped = np.zeros_like(dt_warped)
            weight_ref = np.zeros_like(dt_ref)

            weight_warped[mask_indices] = dt_warped[mask_indices] / dt_sum[mask_indices]
            weight_ref[mask_indices] = dt_ref[mask_indices] / dt_sum[mask_indices]

            # Expand dimensions for elementwise multiplication with RGB
            weight_warped = np.repeat(weight_warped[:, :, np.newaxis], 3, axis=2)
            weight_ref = np.repeat(weight_ref[:, :, np.newaxis], 3, axis=2)

            # Create temporary panoramas for each image
            panorama_warped = warped_img.copy()
            panorama_ref = np.zeros_like(warped_img)
            panorama_ref[offset_y : offset_y + h1, offset_x : offset_x + w1] = result

            # Blend in the overlap region
            blend_indices = overlap_float > 0
            if np.any(blend_indices):
                # This creates a weighted average in the overlap region
                panorama = panorama_warped * weight_warped + panorama_ref * weight_ref

                # Use non-overlap regions from each image directly
                non_overlap_warped = (mask_warped > 0) & (overlap == 0)
                non_overlap_ref = (mask_ref > 0) & (overlap == 0)

                panorama[non_overlap_warped] = warped_img[non_overlap_warped]
                panorama[non_overlap_ref] = panorama_ref[non_overlap_ref]
            else:
                # If there's no overlap, simply place the images side by side
                panorama = np.where(
                    np.repeat(mask_ref[:, :, np.newaxis], 3, axis=2) > 0,
                    panorama_ref,
                    panorama_warped,
                )

            # Update the result for the next iteration
            result = panorama

            # Visualize the current panorama
            plt.figure(figsize=(15, 10))
            plt.imshow(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
            plt.title(f"Panorama after stitching image {i + 1}")
            plt.axis("off")
            plt.tight_layout()
            plt.show()

        # Return the final panorama
        return result


if __name__ == "__main__":
    # Path to building images
    path = "problem4_stitch/building_image"
    img_lst = []

    # Load all building images
    for i in range(
        1, 5
    ):  # Assuming there are 4 building images named 1.png, 2.png, etc.
        img_path = os.path.join(path, f"building_{i}.jpg")
        if os.path.exists(img_path):
            img = cv2.imread(img_path)
            if img is not None:
                print(f"Loaded image: {img_path}, shape: {img.shape}")
                img_lst.append(img)
            else:
                print(f"Failed to load image: {img_path}")
        else:
            print(f"Image not found: {img_path}")

    if len(img_lst) < 2:
        print("Not enough images loaded. Need at least 2 images.")
    else:
        print(f"Starting panorama stitching with {len(img_lst)} images...")
        stitch = Stitch()
        panorama = stitch.stitch_img_lst(img_lst)

        # Save the final panorama
        if panorama is not None:
            cv2.imwrite("building_panorama.png", panorama)

            # Display the final result
            plt.figure(figsize=(20, 10))
            plt.imshow(cv2.cvtColor(panorama, cv2.COLOR_BGR2RGB))
            plt.title("Final Building Panorama")
            plt.axis("off")
            plt.tight_layout()
            plt.savefig("building_panorama_display.png", dpi=300, bbox_inches="tight")
            plt.show()

            print("Panorama stitching completed successfully!")
