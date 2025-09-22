import os

import cv2
import matplotlib.pyplot as plt
import numpy as np


def preprocess_building_image(img):
    """
    Preprocess building images to improve feature matching for architectural scenes
    """
    # Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img

    # Apply histogram equalization to enhance contrast
    equalized = cv2.equalizeHist(gray)

    # Apply adaptive thresholding to highlight architectural details
    binary = cv2.adaptiveThreshold(
        equalized, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
    )

    # Blend the equalized and binary images for better feature detection
    processed = cv2.addWeighted(equalized, 0.7, binary, 0.3, 0)

    # Apply sharpening kernel to emphasize edges
    kernel = np.array([[-1, -1, -1], [-1, 9, -1], [-1, -1, -1]])
    sharpened = cv2.filter2D(processed, -1, kernel)

    # Return the processed image
    return (
        cv2.cvtColor(sharpened, cv2.COLOR_GRAY2BGR)
        if len(img.shape) == 3
        else sharpened
    )


def optimize_building_stitching():
    """
    Optimized function for stitching building images with architecture-specific enhancements
    """
    # Path to building images
    path = "building_image"

    # Load and preprocess all building images
    raw_images = []
    processed_images = []

    for i in range(1, 5):  # Assuming 4 building images
        img_path = os.path.join(path, f"{i}.png")
        if os.path.exists(img_path):
            img = cv2.imread(img_path)
            if img is not None:
                raw_images.append(img)
                # Apply preprocessing
                processed = preprocess_building_image(img)
                processed_images.append(processed)

                # Visualize preprocessing effect
                plt.figure(figsize=(12, 6))
                plt.subplot(1, 2, 1)
                plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                plt.title(f"Original Image {i}")
                plt.axis("off")

                plt.subplot(1, 2, 2)
                plt.imshow(cv2.cvtColor(processed, cv2.COLOR_BGR2RGB))
                plt.title(f"Preprocessed Image {i}")
                plt.axis("off")
                plt.tight_layout()
                plt.show()

    # Initialize SIFT with parameters optimized for architectural features
    stitch = Stitch(
        sigma=1.8,  # Slightly increased for architectural details
        num_intervals=4,  # More intervals for better scale invariance
        assumed_blur=0.5,
        image_border_width=8,  # Increased border to avoid edge artifacts
    )

    # Two-phase approach:
    # 1. Use preprocessed images for feature matching and homography estimation
    # 2. Apply the computed transformations to the original images

    # Phase 1: Extract features and compute homographies
    homographies = []
    reference_idx = 0  # Using the first image as reference

    for i in range(1, len(processed_images)):
        print(
            f"Computing homography between building images {reference_idx + 1} and {i + 1}..."
        )

        # Extract keypoints and descriptors
        kp_ref, desc_ref = stitch.out(processed_images[reference_idx])
        kp_img, desc_img = stitch.out(processed_images[i])

        # Match descriptors
        bf = cv2.BFMatcher()
        matches = bf.knnMatch(desc_img, desc_ref, k=2)

        # Apply ratio test with slightly relaxed threshold for building features
        good_matches = []
        for m, n in matches:
            if m.distance < 0.8 * n.distance:  # 0.8 instead of 0.75
                good_matches.append(m)

        # Extract matched points
        if len(good_matches) >= 4:
            src_pts = np.float32([kp_img[m.queryIdx].pt for m in good_matches]).reshape(
                -1, 1, 2
            )
            dst_pts = np.float32([kp_ref[m.trainIdx].pt for m in good_matches]).reshape(
                -1, 1, 2
            )

            # Find homography using RANSAC
            H, mask = stitch.find_homography_ransac(
                src_pts, dst_pts, max_iters=2000, threshold=8.0
            )

            if H is not None:
                homographies.append(H)

                # Show matches
                match_img = cv2.drawMatches(
                    processed_images[i],
                    kp_img,
                    processed_images[reference_idx],
                    kp_ref,
                    [m for idx, m in enumerate(good_matches) if mask[idx]],
                    None,
                    flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
                )

                plt.figure(figsize=(15, 8))
                plt.imshow(cv2.cvtColor(match_img, cv2.COLOR_BGR2RGB))
                plt.title(
                    f"Inlier Matches: Building {i + 1} to Building {reference_idx + 1}"
                )
                plt.axis("off")
                plt.tight_layout()
                plt.show()
            else:
                print(
                    f"Failed to find homography between buildings {reference_idx + 1} and {i + 1}"
                )
                homographies.append(None)
        else:
            print(
                f"Not enough matches between buildings {reference_idx + 1} and {i + 1}"
            )
            homographies.append(None)

    # Phase 2: Apply homographies to create panorama from original images
    if not homographies or all(h is None for h in homographies):
        print("No valid homographies found. Cannot create panorama.")
        return None

    # Create the panorama
    result = raw_images[reference_idx].copy()

    for i, H in enumerate(homographies):
        if H is None:
            continue

        img_idx = i + 1
        img = raw_images[img_idx]

        # Calculate panorama dimensions
        h1, w1 = result.shape[:2]
        h2, w2 = img.shape[:2]

        corners1 = np.array(
            [[0, 0], [0, h1], [w1, h1], [w1, 0]], dtype=np.float32
        ).reshape(-1, 1, 2)
        corners2 = np.array(
            [[0, 0], [0, h2], [w2, h2], [w2, 0]], dtype=np.float32
        ).reshape(-1, 1, 2)

        # Transform corners
        corners2_transformed = cv2.perspectiveTransform(corners2, H)

        # Combine corners
        all_corners = np.concatenate((corners1, corners2_transformed), axis=0)

        # Find min and max coordinates
        x_min, y_min = np.int32(all_corners.min(axis=0).ravel() - 0.5)
        x_max, y_max = np.int32(all_corners.max(axis=0).ravel() + 0.5)

        # Adjust homography
        translation = np.array([[1, 0, -x_min], [0, 1, -y_min], [0, 0, 1]])
        H_adjusted = translation @ H

        # Create panorama canvas
        panorama_width = x_max - x_min
        panorama_height = y_max - y_min
        panorama = np.zeros((panorama_height, panorama_width, 3), dtype=np.uint8)

        # Apply multi-band blending for better transitions
        # Convert to LAB color space for better color blending
        img_lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        result_lab = cv2.cvtColor(result, cv2.COLOR_BGR2LAB)

        # Warp the new image
        warped_img_lab = cv2.warpPerspective(
            img_lab, H_adjusted, (panorama_width, panorama_height)
        )

        # Place the reference image
        offset_x = -x_min
        offset_y = -y_min
        panorama_lab = np.zeros((panorama_height, panorama_width, 3), dtype=np.uint8)
        panorama_lab[offset_y : offset_y + h1, offset_x : offset_x + w1] = result_lab

        # Create masks
        mask_warped = np.zeros((panorama_height, panorama_width), dtype=np.uint8)
        mask_warped[cv2.cvtColor(warped_img_lab, cv2.COLOR_LAB2BGR).sum(axis=2) > 0] = (
            255
        )

        mask_ref = np.zeros((panorama_height, panorama_width), dtype=np.uint8)
        mask_ref[offset_y : offset_y + h1, offset_x : offset_x + w1] = 255

        # Find overlap
        overlap = cv2.bitwise_and(mask_warped, mask_ref)

        # Create distance transforms
        dt_warped = cv2.distanceTransform(mask_warped, cv2.DIST_L2, 5)
        dt_ref = cv2.distanceTransform(mask_ref, cv2.DIST_L2, 5)

        # Create weights for blending
        weights = np.zeros((panorama_height, panorama_width), dtype=np.float32)
        mask_indices = overlap > 0

        if np.any(mask_indices):
            dt_sum = dt_warped[mask_indices] + dt_ref[mask_indices]
            dt_sum[dt_sum == 0] = 1.0

            weights_warped = np.zeros_like(dt_warped)
            weights_ref = np.zeros_like(dt_ref)

            weights_warped[mask_indices] = dt_warped[mask_indices] / dt_sum
            weights_ref[mask_indices] = dt_ref[mask_indices] / dt_sum

            # Apply blending for each LAB channel
            blended_lab = np.zeros_like(warped_img_lab, dtype=np.float32)

            for c in range(3):
                # Get channel images
                warped_channel = warped_img_lab[:, :, c].astype(np.float32)
                ref_channel = panorama_lab[:, :, c].astype(np.float32)

                # Blend in overlap region
                blended_channel = np.zeros(
                    (panorama_height, panorama_width), dtype=np.float32
                )

                # Direct copy for non-overlap regions
                blended_channel[mask_warped > 0] = warped_channel[mask_warped > 0]
                blended_channel[mask_ref > 0] = ref_channel[mask_ref > 0]

                # Weighted blend for overlap
                blended_channel[mask_indices] = (
                    weights_warped[mask_indices] * warped_channel[mask_indices]
                    + weights_ref[mask_indices] * ref_channel[mask_indices]
                )

                blended_lab[:, :, c] = blended_channel

            # Convert back to BGR
            panorama = cv2.cvtColor(blended_lab.astype(np.uint8), cv2.COLOR_LAB2BGR)
        else:
            # If no overlap, simply place images side by side
            panorama[mask_warped > 0] = cv2.cvtColor(warped_img_lab, cv2.COLOR_LAB2BGR)[
                mask_warped > 0
            ]
            panorama[mask_ref > 0] = cv2.cvtColor(panorama_lab, cv2.COLOR_LAB2BGR)[
                mask_ref > 0
            ]

        # Update result for next iteration
        result = panorama

        # Show intermediate result
        plt.figure(figsize=(15, 10))
        plt.imshow(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
        plt.title(f"Panorama after adding Building {img_idx + 1}")
        plt.axis("off")
        plt.tight_layout()
        plt.show()

    # Final post-processing
    final_panorama = result.copy()

    # Apply subtle color correction
    final_panorama = cv2.detailEnhance(final_panorama, sigma_s=10, sigma_r=0.15)

    # Save and display final panorama
    cv2.imwrite("building_panorama_enhanced.png", final_panorama)

    plt.figure(figsize=(20, 10))
    plt.imshow(cv2.cvtColor(final_panorama, cv2.COLOR_BGR2RGB))
    plt.title("Final Building Panorama (Enhanced)")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig("building_panorama_display_enhanced.png", dpi=300, bbox_inches="tight")
    plt.show()

    return final_panorama


if __name__ == "__main__":
    optimize_building_stitching()
