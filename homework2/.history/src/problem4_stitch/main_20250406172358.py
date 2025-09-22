import os  # Added for loading images

import cv2
import matplotlib.pyplot as plt
import numpy as np

from problem1_sift.main import SIFT


# ------------------ Stitch Class Implementation ------------------
class Stitch(SIFT):
    def __init__(self, **kwargs):
        """
        Initialize Stitch class, inheriting SIFT parameters.
        :param kwargs: SIFT hyperparameters (sigma, num_intervals, etc.)
                       and stitching parameters (ransac_reproj_thresh, etc.).
        """
        # Extract SIFT-specific parameters for the superclass constructor
        sift_kwargs = {
            "sigma": kwargs.get("sigma", 1.6),
            "num_intervals": kwargs.get("num_intervals", 3),
            "assumed_blur": kwargs.get("assumed_blur", 0.5),
            "image_border_width": kwargs.get("image_border_width", 5),
        }
        # Call the parent SIFT constructor with only its expected arguments
        super().__init__(**sift_kwargs)

        # Now, set the Stitch-specific parameters using kwargs.get with defaults
        self.ransac_reproj_thresh = kwargs.get("ransac_reproj_thresh", 5.0)
        self.min_match_count = kwargs.get(
            "min_match_count", 10
        )  # Min matches needed after ratio test
        self.lowe_ratio = kwargs.get("lowe_ratio", 0.75)

    # ... rest of the Stitch class methods (_match_features, _estimate_homography, etc.) remain the same ...
    def _match_features(self, desc1, desc2):
        """Matches descriptors using BFMatcher and Lowe's ratio test."""
        bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
        # Ensure descriptors have the correct type and shape
        if desc1 is None or desc2 is None or desc1.shape[0] == 0 or desc2.shape[0] == 0:
            print("Warning: Empty descriptors passed to _match_features.")
            return []
        if desc1.dtype != np.float32:
            desc1 = desc1.astype(np.float32)
        if desc2.dtype != np.float32:
            desc2 = desc2.astype(np.float32)

        # Handle potential empty match list from knnMatch if k is too small or no matches
        try:
            matches = bf.knnMatch(desc1, desc2, k=2)
            # Filter out matches that don't have 2 neighbors
            matches = [m for m in matches if len(m) == 2]
        except cv2.error as e:
            print(f"Warning: cv2.error in knnMatch: {e}. Likely not enough features.")
            matches = []

        # Apply Lowe's ratio test
        good_matches = []
        if matches:  # Check if matches list is not empty after filtering
            for m, n in matches:
                if m.distance < self.lowe_ratio * n.distance:
                    good_matches.append(m)
        else:
            print(
                f"Warning: No valid pairs found for ratio test (raw matches: {len(matches)})"
            )

        return good_matches

    def _estimate_homography(self, kp1, kp2, matches):
        """Estimates homography using RANSAC."""
        if len(matches) < self.min_match_count:
            print(
                f"Not enough matches found ({len(matches)}/{self.min_match_count}) to estimate homography."
            )
            return None, None

        # Extract location of good matches
        # queryIdx corresponds to kp1, trainIdx corresponds to kp2
        src_pts = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
        dst_pts = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)

        # Find homography using RANSAC
        # We want to warp image2 (kp2, dst_pts) to image1's (kp1, src_pts) perspective
        H, mask = cv2.findHomography(
            dst_pts, src_pts, cv2.RANSAC, self.ransac_reproj_thresh
        )

        if H is None or mask is None:  # Added check for mask is None
            print("Homography estimation failed (cv2.findHomography returned None).")
            return None, None

        # mask indicates inliers, count them
        num_inliers = np.sum(mask)
        print(f"Found {num_inliers} inliers out of {len(matches)} matches.")

        # Optional: Check if number of inliers is sufficient
        # Use a potentially smaller threshold for inliers than initial matches
        min_inlier_count = max(
            4, self.min_match_count // 2
        )  # Ensure at least 4 inliers, or half the min matches
        if num_inliers < min_inlier_count:
            print(f"Not enough inliers found ({num_inliers}/{min_inlier_count})")
            return None, None

        return H, mask

    def _warp_and_combine(self, img1, img2, H):
        """Warps img2 using H and combines it with img1."""
        h1, w1 = img1.shape[:2]
        h2, w2 = img2.shape[:2]

        # Define corners of img2
        corners2 = np.float32(
            [[0, 0], [0, h2 - 1], [w2 - 1, h2 - 1], [w2 - 1, 0]]
        ).reshape(-1, 1, 2)

        # Warp corners of img2 to img1's perspective
        try:
            corners2_transformed = cv2.perspectiveTransform(corners2, H)
            if corners2_transformed is None:  # Check if transform failed
                print("Error: perspectiveTransform returned None for img2 corners.")
                return img1
        except cv2.error as e:
            print(f"Error during perspectiveTransform for img2 corners: {e}")
            print(f"Homography Matrix H:\n{H}")
            return img1  # Return original image1 on error

        # Define corners of img1 (already in the target coordinate space initially)
        corners1 = np.float32(
            [[0, 0], [0, h1 - 1], [w1 - 1, h1 - 1], [w1 - 1, 0]]
        ).reshape(-1, 1, 2)

        # Combine corners to find the bounding box of the panorama
        all_corners = np.concatenate((corners1, corners2_transformed), axis=0)

        # Find min/max x and y coordinates
        [x_min, y_min] = np.int32(
            np.floor(all_corners.min(axis=0).ravel())
        )  # Use floor for min
        [x_max, y_max] = np.int32(
            np.ceil(all_corners.max(axis=0).ravel())
        )  # Use ceil for max

        # Calculate the translation amount needed to make all coordinates non-negative
        translation_dist = [-x_min, -y_min]
        # Create the translation matrix
        H_translation = np.array(
            [[1, 0, translation_dist[0]], [0, 1, translation_dist[1]], [0, 0, 1]],
            dtype=np.float32,
        )  # Ensure float type

        # Calculate the final size of the panorama canvas
        output_width = x_max - x_min
        output_height = y_max - y_min

        # Check for excessively large canvas size (can indicate bad homography)
        MAX_CANVAS_DIM = 10000  # Set a reasonable limit (e.g., 10000 pixels)
        if output_width > MAX_CANVAS_DIM or output_height > MAX_CANVAS_DIM:
            print(
                f"Warning: Calculated panorama size is very large ({output_width}x{output_height}). Check homography."
            )
            # Optional: return img1 or try to clamp dimensions
            return img1  # Stop processing this pair if canvas is too big

        # Warp img2 onto the panorama canvas using the combined transform (translation * homography)
        # Ensure H is float32 or float64
        if H.dtype != np.float32 and H.dtype != np.float64:
            H = H.astype(np.float32)
        combined_H = H_translation @ H
        warped_img2 = cv2.warpPerspective(
            img2, combined_H, (output_width, output_height)
        )

        # Warp img1 onto the panorama canvas using only the translation
        warped_img1 = cv2.warpPerspective(
            img1, H_translation, (output_width, output_height)
        )

        # Combine the images: prioritize non-black pixels from warped_img2
        # Create a mask for the non-black region of warped_img1
        mask_img1_gray = cv2.cvtColor(warped_img1, cv2.COLOR_BGR2GRAY)
        _, mask_img1 = cv2.threshold(mask_img1_gray, 0, 255, cv2.THRESH_BINARY)

        # Create a mask for the non-black region of warped_img2
        mask_img2_gray = cv2.cvtColor(warped_img2, cv2.COLOR_BGR2GRAY)
        _, mask_img2 = cv2.threshold(mask_img2_gray, 0, 255, cv2.THRESH_BINARY)

        # Start with warped_img1 as the base
        output_img = warped_img1.copy()

        # Find the overlapping region (where both masks are non-zero)
        # overlap_mask = cv2.bitwise_and(mask_img1, mask_img2)

        # Where img2 is valid (mask_img2 > 0), copy its pixels to the output.
        # This effectively places img2 'on top' of img1 in non-overlapping areas of img2
        # and overwrites img1 in overlapping areas.
        output_img[mask_img2 > 0] = warped_img2[mask_img2 > 0]

        # Optional Blending (more advanced, requires calculating overlap precisely)
        # For simplicity, the overlay method above is often sufficient.

        return output_img

    def _crop_black_borders(self, img):
        """Crops black borders from the stitched image."""
        if img is None or img.size == 0:
            print("Warning: Cannot crop empty image.")
            return img

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        # Use a slightly higher threshold to avoid noise being considered content
        _, thresh = cv2.threshold(gray, 1, 255, cv2.THRESH_BINARY)

        # Find contours - RETR_EXTERNAL gets only the outermost contours
        contours, hierarchy = cv2.findContours(
            thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        if not contours:
            print("Warning: No content found after thresholding for cropping.")
            # Check if the image was all black
            if cv2.countNonZero(gray) == 0:
                print(" Input image for cropping was entirely black.")
                return np.zeros(
                    (1, 1, 3), dtype=img.dtype
                )  # Return minimal black image
            return img  # Return original if contours not found but image not black

        # Find the contour with the largest area
        # Handle cases where contours might be empty or invalid after findContours
        valid_contours = [cnt for cnt in contours if cv2.contourArea(cnt) > 0]
        if not valid_contours:
            print("Warning: No contours with positive area found for cropping.")
            return img

        largest_contour = max(valid_contours, key=cv2.contourArea)

        # Get the bounding box of the largest contour
        x, y, w, h = cv2.boundingRect(largest_contour)

        # Crop the image
        cropped_img = img[y : y + h, x : x + w]
        return cropped_img

    def stitch_img_lst(self, img_lst, crop=True):
        """
        Stitch a list of images in order (e.g., [img1, img2, img3, img4]).
        :param img_lst: A list of images (NumPy arrays, shape HxWxC).
        :param crop: Boolean, whether to crop black borders from the final panorama.
        :return: The final stitched panorama image (NumPy array).
        """
        if not img_lst:
            print("Error: Image list is empty.")
            return None
        if len(img_lst) == 1:
            print("Only one image provided, returning it.")
            # Optionally crop even a single image if requested
            return self._crop_black_borders(img_lst[0]) if crop else img_lst[0]

        print(f"Starting stitching process for {len(img_lst)} images...")

        # Start with the first image as the initial panorama
        # Make a copy to avoid modifying the original list item
        panorama = img_lst[0].copy()

        # Iterate through the rest of the images
        for i in range(1, len(img_lst)):
            img_next = img_lst[i]
            print(
                f"\nStitching image {i + 1} ({img_next.shape}) onto the current panorama ({panorama.shape})..."
            )

            # --- Check image validity ---
            if panorama is None or panorama.size == 0:
                print(
                    f"Error: Current panorama is invalid before processing image {i + 1}. Stopping."
                )
                return None  # Cannot continue if panorama is broken
            if img_next is None or img_next.size == 0:
                print(f"Error: Image {i + 1} is invalid. Skipping.")
                continue  # Skip this image and try the next

            # 1. Detect features and descriptors for current panorama and next image
            print(" Detecting features...")
            kp_pano, desc_pano = self.out(panorama)
            kp_next, desc_next = self.out(img_next)

            # Check for sufficient features
            min_features = (
                self.min_match_count
            )  # Need at least this many features initially
            if kp_pano is None or desc_pano is None or len(kp_pano) < min_features:
                print(
                    f"Error: Not enough features found in the current panorama ({len(kp_pano) if kp_pano else 0}). Stopping."
                )
                return (
                    self._crop_black_borders(panorama) if crop else panorama
                )  # Return panorama stitched so far
            if kp_next is None or desc_next is None or len(kp_next) < min_features:
                print(
                    f"Error: Not enough features found in image {i + 1} ({len(kp_next) if kp_next else 0}). Skipping this image."
                )
                continue  # Skip this image pair

            # 2. Match features
            print(" Matching features...")
            # Match pano features (query) to next_img features (train)
            # Need kp_next for _estimate_homography, so desc_next should be the second arg
            good_matches = self._match_features(desc_pano, desc_next)

            # 3. Estimate Homography (mapping img_next -> panorama)
            print(" Estimating homography...")
            # Pass keypoints in the order corresponding to descriptors: kp_pano (query), kp_next (train)
            H, mask = self._estimate_homography(kp_pano, kp_next, good_matches)

            if H is None:
                print(
                    f"Warning: Homography estimation failed between panorama and image {i + 1}. Skipping this image."
                )
                # Don't stop, just skip this image and try to stitch the next one to the current panorama
                continue

            # 4. Warp and Combine
            print(" Warping and combining...")
            # Pass panorama (img1) and img_next (img2)
            new_panorama = self._warp_and_combine(panorama, img_next, H)

            if (
                new_panorama is None
                or new_panorama.shape[0] <= 1
                or new_panorama.shape[1] <= 1
            ):
                print(
                    f"Warning: Warping/combining failed for image {i + 1}. Skipping this image."
                )
                continue  # Skip if warping failed

            panorama = new_panorama  # Update the panorama only if successful

            print(f" Panorama size after stitching image {i + 1}: {panorama.shape}")

            # Optional: Display intermediate result
            # intermediate_filename = f"panorama_intermediate_{i}.png"
            # cv2.imwrite(intermediate_filename, panorama)
            # print(f" Saved intermediate result: {intermediate_filename}")

        # 5. Crop black borders (optional)
        if crop:
            print("\nCropping final panorama...")
            panorama = self._crop_black_borders(panorama)
            if panorama is not None:
                print(f" Final panorama size after cropping: {panorama.shape}")
            else:
                print(" Cropping resulted in None (error occurred).")

        print("\nStitching complete.")
        return panorama


# ------------------ Stitch Class Implementation ------------------
class Stitch(SIFT):
    def __init__(self, **kwargs):
        """
        Initialize Stitch class, inheriting SIFT parameters.
        :param kwargs: SIFT hyperparameters (sigma, num_intervals, etc.)
                       and optionally RANSAC parameters.
        """
        super().__init__(**kwargs)
        # RANSAC parameters
        self.ransac_reproj_thresh = kwargs.get("ransac_reproj_thresh", 5.0)
        self.min_match_count = kwargs.get(
            "min_match_count", 10
        )  # Min matches needed after ratio test
        self.lowe_ratio = kwargs.get("lowe_ratio", 0.75)

    def _match_features(self, desc1, desc2):
        """Matches descriptors using BFMatcher and Lowe's ratio test."""
        bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
        # Ensure descriptors have the correct type and shape
        if desc1 is None or desc2 is None or desc1.shape[0] == 0 or desc2.shape[0] == 0:
            print("Warning: Empty descriptors passed to _match_features.")
            return []
        if desc1.dtype != np.float32:
            desc1 = desc1.astype(np.float32)
        if desc2.dtype != np.float32:
            desc2 = desc2.astype(np.float32)

        matches = bf.knnMatch(desc1, desc2, k=2)

        # Apply Lowe's ratio test
        good_matches = []
        # Added check for matches structure
        if matches and isinstance(matches[0], list) and len(matches[0]) == 2:
            for m, n in matches:
                if m.distance < self.lowe_ratio * n.distance:
                    good_matches.append(m)
        elif matches and isinstance(
            matches[0], cv2.DMatch
        ):  # Handling crossCheck=True case or k=1
            print(
                "Warning: knnMatch didn't return pairs, using single matches (adjust ratio test if needed)."
            )
            # If crossCheck=True was used, matches are single DMatch objects
            # good_matches = matches # Or apply some other threshold
        else:
            print(
                f"Warning: Unexpected matches structure or no matches found: {matches}"
            )

        return good_matches

    def _estimate_homography(self, kp1, kp2, matches):
        """Estimates homography using RANSAC."""
        if len(matches) < self.min_match_count:
            print(f"Not enough matches found ({len(matches)}/{self.min_match_count})")
            return None, None

        # Extract location of good matches
        # queryIdx corresponds to kp1, trainIdx corresponds to kp2
        src_pts = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
        dst_pts = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)

        # Find homography using RANSAC
        # We want to warp image2 (kp2, dst_pts) to image1's (kp1, src_pts) perspective
        H, mask = cv2.findHomography(
            dst_pts, src_pts, cv2.RANSAC, self.ransac_reproj_thresh
        )

        if H is None:
            print("Homography estimation failed.")
            return None, None

        # mask indicates inliers, count them
        num_inliers = np.sum(mask)
        print(f"Found {num_inliers} inliers out of {len(matches)} matches.")

        # Optional: Check if number of inliers is sufficient
        if num_inliers < self.min_match_count:  # Apply min_match_count to inliers too
            print(f"Not enough inliers found ({num_inliers}/{self.min_match_count})")
            return None, None

        return H, mask

    def _warp_and_combine(self, img1, img2, H):
        """Warps img2 using H and combines it with img1."""
        h1, w1 = img1.shape[:2]
        h2, w2 = img2.shape[:2]

        # Define corners of img2
        corners2 = np.float32(
            [[0, 0], [0, h2 - 1], [w2 - 1, h2 - 1], [w2 - 1, 0]]
        ).reshape(-1, 1, 2)

        # Warp corners of img2 to img1's perspective
        try:
            corners2_transformed = cv2.perspectiveTransform(corners2, H)
        except cv2.error as e:
            print(f"Error during perspectiveTransform: {e}")
            print(f"Homography Matrix H:\n{H}")
            return img1  # Return original image1 on error

        # Define corners of img1 (already in the target coordinate space initially)
        corners1 = np.float32(
            [[0, 0], [0, h1 - 1], [w1 - 1, h1 - 1], [w1 - 1, 0]]
        ).reshape(-1, 1, 2)

        # Combine corners to find the bounding box of the panorama
        all_corners = np.concatenate((corners1, corners2_transformed), axis=0)

        # Find min/max x and y coordinates
        [x_min, y_min] = np.int32(all_corners.min(axis=0).ravel() - 0.5)
        [x_max, y_max] = np.int32(all_corners.max(axis=0).ravel() + 0.5)

        # Calculate the translation amount needed to make all coordinates positive
        translation_dist = [-x_min, -y_min]
        # Create the translation matrix
        H_translation = np.array(
            [[1, 0, translation_dist[0]], [0, 1, translation_dist[1]], [0, 0, 1]]
        )

        # Calculate the final size of the panorama canvas
        output_width = x_max - x_min
        output_height = y_max - y_min

        # Warp img2 onto the panorama canvas using the combined transform (translation * homography)
        warped_img2 = cv2.warpPerspective(
            img2, H_translation @ H, (output_width, output_height)
        )

        # Create the output canvas
        output_img = np.zeros((output_height, output_width, 3), dtype=np.uint8)

        # Place img1 onto the panorama canvas using only the translation
        # Method 1: Direct placement (simpler if img1 is the reference)
        # output_img[translation_dist[1]:translation_dist[1] + h1,
        #            translation_dist[0]:translation_dist[0] + w1] = img1

        # Method 2: Warp img1 using translation (more general)
        warped_img1 = cv2.warpPerspective(
            img1, H_translation, (output_width, output_height)
        )

        # Combine the images
        # Create a mask for the warped img2 where pixels are not black
        mask_img2 = warped_img2 > 0  # Check all channels > 0

        # Copy warped_img1 to the output
        output_img = warped_img1.copy()

        # Where warped_img2 is not black, copy its pixels over warped_img1
        # This handles overlap: img2 pixels overwrite img1 pixels in the overlap region
        output_img[mask_img2] = warped_img2[mask_img2]

        # Alternative combination: Average overlapping regions (more complex)
        # ... requires identifying overlap and blending ...

        return output_img

    def _crop_black_borders(self, img):
        """Crops black borders from the stitched image."""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 1, 255, cv2.THRESH_BINARY)

        contours, _ = cv2.findContours(
            thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        if not contours:
            print("Warning: No content found after thresholding for cropping.")
            return img  # Return original if no contours found

        # Find the contour with the largest area
        largest_contour = max(contours, key=cv2.contourArea)

        # Get the bounding box of the largest contour
        x, y, w, h = cv2.boundingRect(largest_contour)

        # Crop the image
        cropped_img = img[y : y + h, x : x + w]
        return cropped_img

    def stitch_img_lst(self, img_lst, crop=True):
        """
        Stitch a list of images in order (e.g., [img1, img2, img3, img4]).
        :param img_lst: A list of images (NumPy arrays, shape HxWxC).
        :param crop: Boolean, whether to crop black borders from the final panorama.
        :return: The final stitched panorama image (NumPy array).
        """
        if not img_lst:
            print("Error: Image list is empty.")
            return None
        if len(img_lst) == 1:
            print("Only one image provided, returning it.")
            return img_lst[0]

        print(f"Starting stitching process for {len(img_lst)} images...")

        # Start with the first image as the initial panorama
        panorama = img_lst[0]

        # Iterate through the rest of the images
        for i in range(1, len(img_lst)):
            img_next = img_lst[i]
            print(f"\nStitching image {i + 1} onto the current panorama...")

            # 1. Detect features and descriptors for current panorama and next image
            print(" Detecting features...")
            kp_pano, desc_pano = self.out(panorama)
            kp_next, desc_next = self.out(img_next)

            if (
                kp_pano is None
                or desc_pano is None
                or len(kp_pano) == 0
                or kp_next is None
                or desc_next is None
                or len(kp_next) == 0
            ):
                print(
                    f"Error: Could not find features in panorama or image {i + 1}. Stopping."
                )
                # Optionally return current panorama or None
                return panorama  # Return the panorama stitched so far

            # 2. Match features
            print(" Matching features...")
            good_matches = self._match_features(
                desc_pano, desc_next
            )  # Match pano features (query) to next_img features (train)

            # 3. Estimate Homography (mapping img_next -> panorama)
            print(" Estimating homography...")
            H, mask = self._estimate_homography(kp_pano, kp_next, good_matches)

            if H is None:
                print(
                    f"Error: Homography estimation failed between panorama and image {i + 1}. Stopping."
                )
                # Return the panorama stitched so far
                return panorama

            # 4. Warp and Combine
            print(" Warping and combining...")
            panorama = self._warp_and_combine(panorama, img_next, H)
            print(f" Panorama size after stitching image {i + 1}: {panorama.shape}")

            # Optional: Display intermediate result
            # plt.figure(figsize=(10, 7))
            # plt.imshow(cv2.cvtColor(panorama, cv2.COLOR_BGR2RGB))
            # plt.title(f"Panorama after stitching image {i+1}")
            # plt.axis('off')
            # plt.show()

        # 5. Crop black borders (optional)
        if crop:
            print("\nCropping final panorama...")
            panorama = self._crop_black_borders(panorama)
            print(f" Final panorama size after cropping: {panorama.shape}")

        print("\nStitching complete.")
        return panorama


# ------------------ Main Execution Example ------------------
if __name__ == "__main__":
    # Define the path to the building images
    path = "problem4_stitch/building_image"  # Make sure this directory exists and contains the images
    # Use jpg extension as per user's traceback
    img_files = [f"building_{i}.jpg" for i in range(1, 5)]  # 1, 2, 3, 4

    img_lst = []
    print(f"Loading images from: {os.path.abspath(path)}")
    for fname in img_files:
        img_path = os.path.join(path, fname)
        img = cv2.imread(img_path)
        if img is None:
            print(f"Error: Could not load image {img_path}")
            # Exit or handle error appropriately
            exit()
        else:
            print(f" Loaded {fname} with shape {img.shape}")
            img_lst.append(img)

    if len(img_lst) < 2:
        print("Need at least two images to stitch.")
    else:
        # Instantiate the Stitch class
        # You can pass SIFT parameters here if needed, e.g., Stitch(sigma=1.5)
        # Pass stitch-specific parameters as keyword arguments
        stitcher = Stitch(
            ransac_reproj_thresh=5.0,
            min_match_count=10,
            lowe_ratio=0.75,  # Increased ratio slightly
        )

        # Perform stitching
        final_panorama = stitcher.stitch_img_lst(img_lst, crop=True)

        # Display or save the result
        if (
            final_panorama is not None and final_panorama.size > 0
        ):  # Check if panorama is valid
            print("\nDisplaying final panorama...")
            # Save the result
            output_filename = "panorama_stitched.png"
            try:
                cv2.imwrite(output_filename, final_panorama)
                print(f"Final panorama saved as {output_filename}")
            except Exception as e:
                print(f"Error saving panorama: {e}")

            # Display the result using matplotlib
            plt.figure(figsize=(15, 10))  # Adjust figure size as needed
            # Check if image is grayscale before trying to convert color
            if len(final_panorama.shape) == 2:  # Grayscale
                plt.imshow(final_panorama, cmap="gray")
            elif len(final_panorama.shape) == 3:  # Color
                plt.imshow(cv2.cvtColor(final_panorama, cv2.COLOR_BGR2RGB))
            else:  # Unexpected shape
                print(
                    f"Warning: Final panorama has unexpected shape {final_panorama.shape}"
                )
                # Try to display anyway if possible, or skip display
                plt.imshow(final_panorama)

            plt.title("Final Stitched Panorama")
            plt.axis("off")
            plt.tight_layout()
            plt.show()
        else:
            print("Stitching process failed or resulted in an empty image.")
