import os

import cv2
import matplotlib.pyplot as plt
import numpy as np
from sift import SIFT

# class SIFT(object):
#     # We directly use the SIFT from cv2 since it's quicker and better than our own implementation
#     # Since the purpose of this assignment is to stitch images, we just use the SIFT from cv2 to get a better result
#     def __init__(
#         self,
#         sigma=1.6,
#         num_intervals=3,
#         assumed_blur=0.5,
#         image_border_width=5,
#         **kwargs,
#     ):
#         print("Using OpenCV SIFT for demonstration/testing.")
#         # Initialize OpenCV SIFT detector
#         # Note: SIFT might be in contrib module depending on OpenCV version
#         try:
#             # For newer OpenCV versions (check installed packages)
#             # If you have opencv-contrib-python installed
#             # You might need to adjust nfeatures, nOctaveLayers etc. based on your original SIFT parameters
#             self.sift = cv2.SIFT_create(
#                 nfeatures=0,  # unlimited
#                 nOctaveLayers=num_intervals,
#                 contrastThreshold=0.04,  # default
#                 edgeThreshold=10,  # default
#                 sigma=sigma,
#             )
#         except AttributeError:
#             print("cv2.SIFT_create() not found. Trying xfeatures2d.SIFT_create().")
#             print(
#                 "Ensure you have 'opencv-contrib-python' installed ('pip install opencv-contrib-python')"
#             )
#             try:
#                 self.sift = cv2.xfeatures2d.SIFT_create(
#                     nfeatures=0, nOctaveLayers=num_intervals, sigma=sigma
#                 )
#             except AttributeError:
#                 print("ERROR: SIFT implementation not found in OpenCV.")
#                 print(
#                     "Please ensure you have the correct OpenCV version and contrib modules installed."
#                 )
#                 print(
#                     "Alternatively, replace this dummy class with your actual SIFT implementation."
#                 )
#                 sys.exit(1)

#         print(f"SIFT initialized with sigma={sigma}, num_intervals={num_intervals}")

#     def out(self, img):
#         """
#         Uses OpenCV SIFT's detectAndCompute.
#         :param img: float/int array, shape: (height, width, channel)
#         :return keypoints (cv2.KeyPoint list), descriptors (numpy array)
#         """
#         if len(img.shape) == 3 and img.shape[2] == 3:
#             gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
#         else:
#             gray_img = img  # Assume already grayscale if not 3 channels

#         # Ensure uint8 format for OpenCV SIFT
#         if gray_img.dtype != np.uint8:
#             # Normalize if it's float
#             if gray_img.max() <= 1.0 and gray_img.min() >= 0.0:
#                 gray_img = (gray_img * 255).astype(np.uint8)
#             else:
#                 # Basic scaling if values are larger (might need adjustment)
#                 min_val, max_val = gray_img.min(), gray_img.max()
#                 if max_val > min_val:
#                     gray_img = (
#                         (gray_img - min_val) / (max_val - min_val) * 255
#                     ).astype(np.uint8)
#                 else:
#                     gray_img = np.zeros_like(gray_img, dtype=np.uint8)

#         keypoints, descriptors = self.sift.detectAndCompute(gray_img, None)
#         # print(f"Detected {len(keypoints)} keypoints.")
#         if descriptors is None:
#             # print("Warning: No descriptors found.")
#             descriptors = np.array([], dtype=np.float32).reshape(
#                 0, 128
#             )  # Return empty array with correct shape
#         return keypoints, descriptors

#     def vis(self, img):
#         """Dummy vis method"""
#         print("vis() method called (dummy implementation)")
#         keypoints, _ = self.out(img)
#         img_with_keypoints = cv2.drawKeypoints(
#             img, keypoints, None, flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
#         )
#         plt.figure(figsize=(10, 8))
#         plt.imshow(cv2.cvtColor(img_with_keypoints, cv2.COLOR_BGR2RGB))
#         plt.title("OpenCV SIFT Keypoints (Dummy vis)")
#         plt.show()
#         return img_with_keypoints

#     def match(self, img1, img2):
#         """Dummy match method"""
#         print("match() method called (dummy implementation)")
#         keypoints1, descriptors1 = self.out(img1)
#         keypoints2, descriptors2 = self.out(img2)

#         if (
#             descriptors1 is None
#             or descriptors2 is None
#             or descriptors1.shape[0] == 0
#             or descriptors2.shape[0] == 0
#         ):
#             print("Not enough descriptors to match.")
#             # Create an empty image for visualization
#             h1, w1 = img1.shape[:2]
#             h2, w2 = img2.shape[:2]
#             vis = np.zeros((max(h1, h2), w1 + w2, 3), dtype=np.uint8)
#             vis[:h1, :w1] = img1
#             vis[:h2, w1 : w1 + w2] = img2
#             return vis, []

#         bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
#         matches = bf.knnMatch(descriptors1, descriptors2, k=2)

#         good_matches = []
#         if matches:  # Check if matches is not empty
#             # Ensure elements in matches have at least 2 neighbors
#             valid_matches = [m for m in matches if len(m) == 2]
#             for m, n in valid_matches:
#                 if m.distance < 0.75 * n.distance:
#                     good_matches.append(m)

#         print(f"Found {len(good_matches)} good matches.")

#         img_matches = cv2.drawMatches(
#             img1,
#             keypoints1,
#             img2,
#             keypoints2,
#             good_matches,
#             None,
#             flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
#         )
#         plt.figure(figsize=(12, 6))
#         plt.imshow(cv2.cvtColor(img_matches, cv2.COLOR_BGR2RGB))
#         plt.title("OpenCV SIFT Matches (Dummy match)")
#         plt.show()
#         return img_matches, good_matches


# ----- Stitch Class Implementation -----
class Stitch(SIFT):
    def __init__(self, **kwargs):
        """
        Implement panorama stitching with RANSAC
        :param kwargs: other hyperparameters of SIFT, such as sigma, blur ratio, border, etc.
        """
        print("Initializing Stitch class...")
        super().__init__(**kwargs)  # Calls SIFT.__init__
        self.matcher = cv2.BFMatcher(
            cv2.NORM_L2, crossCheck=False
        )  # Use L2 norm for SIFT
        print("Stitch class initialized.")

    def match_features(self, des1, des2, ratio_thresh=0.8):
        """Matches descriptors using KNN and applies ratio test."""
        if des1 is None or des2 is None or des1.shape[0] < 2 or des2.shape[0] < 2:
            # print("Warning: Not enough descriptors for matching.")
            return []

        matches = self.matcher.knnMatch(des1, des2, k=2)

        # Apply ratio test
        good_matches = []
        # Check if matches is not None and elements have length 2
        if matches:
            valid_matches = [m for m in matches if len(m) == 2]
            for m, n in valid_matches:
                if m.distance < ratio_thresh * n.distance:
                    good_matches.append(m)
        return good_matches

    def estimate_homography(self, kp1, kp2, matches, reproj_thresh=4.0):
        """Estimates homography using RANSAC."""
        if len(matches) < 4:
            print(
                "Warning: Not enough matches found to estimate homography (need at least 4)."
            )
            return None, None

        # Extract location of good matches
        # queryIdx corresponds to kp1 (and des1), trainIdx corresponds to kp2 (and des2)
        pts1 = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
        pts2 = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)

        # Find homography using RANSAC
        # H maps points from pts2 (image 2) to pts1 (image 1)
        H, mask = cv2.findHomography(pts2, pts1, cv2.RANSAC, reproj_thresh)

        if H is None:
            print("Warning: Homography estimation failed.")
            return None, None

        # mask indicates inliers
        num_inliers = np.sum(mask)
        print(f"Homography estimated with {num_inliers}/{len(matches)} inliers.")
        if num_inliers < 4:
            print(
                "Warning: Homography found but with very few inliers (< 4). Result might be poor."
            )
            # return None, None # Optionally return None if too few inliers

        return H, mask

    def warp_and_combine(self, img1, img2, H):
        """Warps img2 using H and combines it with img1."""
        h1, w1 = img1.shape[:2]
        h2, w2 = img2.shape[:2]

        # Define corners of img2
        corners2 = np.float32([[0, 0], [0, h2], [w2, h2], [w2, 0]]).reshape(-1, 1, 2)

        # Transform corners of img2 to img1's coordinate system
        if H is None:
            print("Error: Homography matrix is None. Cannot warp.")
            # Handle gracefully: maybe return the first image?
            return img1

        try:
            transformed_corners = cv2.perspectiveTransform(corners2, H)
        except cv2.error as e:
            print(f"Error during perspectiveTransform: {e}")
            print(f"Homography matrix H:\n{H}")
            # Decide how to handle this error, e.g., return img1
            return img1

        # Find the bounding box of the combined image
        # Include corners of img1 (0,0), (w1,0), (0,h1), (w1,h1)
        corners_combined = np.concatenate(
            (
                np.float32([[0, 0], [w1, 0], [0, h1], [w1, h1]]).reshape(-1, 1, 2),
                transformed_corners,
            ),
            axis=0,
        )

        # Find min/max x and y coordinates
        x_min, y_min = np.int32(corners_combined.min(axis=0).ravel())
        x_max, y_max = np.int32(corners_combined.max(axis=0).ravel())

        # Calculate the size of the output canvas
        output_width = x_max - x_min
        output_height = y_max - y_min

        # Create a translation matrix to shift the panorama if coordinates are negative
        # This ensures the top-left corner is at (0,0) in the final canvas
        T = np.identity(3)
        if x_min < 0 or y_min < 0:
            T[0, 2] = -x_min
            T[1, 2] = -y_min

        # Adjust the homography matrix with the translation
        H_adjusted = T @ H

        print(f"Output canvas size: {output_width} x {output_height}")
        # Clamp dimensions to reasonable limits if they explode
        max_dim = 10000  # Example limit
        if (
            output_width > max_dim
            or output_height > max_dim
            or output_width <= 0
            or output_height <= 0
        ):
            print(
                f"Warning: Calculated output size ({output_width}x{output_height}) seems invalid or too large. Clamping or returning img1."
            )
            # Option 1: Clamp (might crop)
            # output_width = min(output_width, max_dim)
            # output_height = min(output_height, max_dim)
            # Option 2: Return img1 as failure indicator
            return img1

        # Warp img2 onto the new canvas size using the adjusted homography
        # Use INTER_LINEAR for smoother results, BORDER_CONSTANT for black padding
        warped_img2 = cv2.warpPerspective(
            img2,
            H_adjusted,
            (output_width, output_height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )

        # Create the output canvas
        output_img = np.zeros((output_height, output_width, 3), dtype=np.uint8)

        # Place img1 onto the canvas using the translation matrix T
        # Calculate the offset for placing img1
        offset_x = int(T[0, 2])
        offset_y = int(T[1, 2])

        # Copy img1 to the correct position
        # Ensure slicing indices are valid
        end_y = offset_y + h1
        end_x = offset_x + w1
        if 0 <= offset_y < output_height and 0 <= offset_x < output_width:
            # Calculate the actual region to copy from img1 and where to place it
            copy_h = min(h1, output_height - offset_y)
            copy_w = min(w1, output_width - offset_x)
            if copy_h > 0 and copy_w > 0:
                output_img[
                    offset_y : offset_y + copy_h, offset_x : offset_x + copy_w
                ] = img1[:copy_h, :copy_w]

        # Combine warped_img2 with the output_img
        # Simple approach: copy warped_img2 pixels where the output is currently black
        # Create a mask for non-black pixels in warped_img2
        mask_warped = cv2.cvtColor(warped_img2, cv2.COLOR_BGR2GRAY) > 0
        output_img[mask_warped] = warped_img2[mask_warped]

        # --- Alternative Blending (More complex, optional) ---
        # 1. Create masks for both images on the canvas.
        # 2. Find overlap region.
        # 3. Use alpha blending or averaging in the overlap.
        # For now, the simple overlay method above is used.
        # ---

        # Trim black borders (optional but recommended)
        gray = cv2.cvtColor(output_img, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 1, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(
            thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if contours:
            x, y, w, h = cv2.boundingRect(contours[0])
            output_img = output_img[y : y + h, x : x + w]

        return output_img

    def stitch_img_lst(self, img_lst):
        """
        Stitch a list of image in order (NOT RANDOM), you can save the result as an image or just plot it.
        :param img_lst: a list of images (numpy arrays), the shape of image is (height, width, channel)
        :return: The final stitched panorama image (numpy array)
        """
        if not img_lst:
            print("Error: Image list is empty.")
            return None
        if len(img_lst) == 1:
            print("Only one image provided, returning it.")
            return img_lst[0]

        # Start with the first image as the initial panorama
        panorama = img_lst[0]
        print(f"Starting panorama with image 0, shape: {panorama.shape}")

        # Iteratively stitch the next image to the current panorama
        for i in range(len(img_lst) - 1):
            img_next = img_lst[i + 1]
            print(
                f"\nProcessing stitch between panorama (result of step {i}) and image {i + 1}"
            )
            print(f" Current panorama shape: {panorama.shape}")
            print(f" Next image shape: {img_next.shape}")

            # 1. Detect keypoints and compute descriptors
            print(" Detecting features...")
            kp1, des1 = self.out(panorama)  # Features from current panorama
            kp2, des2 = self.out(img_next)  # Features from next image

            if kp1 is None or des1 is None or len(kp1) == 0:
                print(
                    f"Error: No SIFT features found in the current panorama (after step {i}). Stopping."
                )
                return panorama  # Return the current result
            if kp2 is None or des2 is None or len(kp2) == 0:
                print(
                    f"Error: No SIFT features found in image {i + 1}. Skipping this image."
                )
                continue  # Skip to the next image if features aren't found

            # 2. Match features
            print(" Matching features...")
            good_matches = self.match_features(des1, des2, ratio_thresh=0.75)
            print(f" Found {len(good_matches)} good matches.")

            # Check if enough matches exist
            min_match_count = 10  # Heuristic threshold, minimum is 4
            if len(good_matches) < min_match_count:
                print(
                    f"Warning: Not enough good matches found ({len(good_matches)} < {min_match_count}) to reliably stitch image {i + 1}. Stopping or skipping."
                )
                # Option 1: Stop stitching
                return panorama
                # Option 2: Skip this image and try the next one (if applicable)
                # continue

            # 3. Estimate Homography
            print(" Estimating homography...")
            # Note: kp1 corresponds to panorama (destination), kp2 corresponds to img_next (source)
            H, mask = self.estimate_homography(
                kp1, kp2, good_matches, reproj_thresh=4.0
            )

            if H is None:
                print(
                    f"Error: Homography estimation failed between panorama and image {i + 1}. Stopping."
                )
                return panorama  # Return the current best result

            # 4. Warp and Combine
            print(" Warping and combining images...")
            # H maps img_next (img2) coordinates to panorama (img1) coordinates
            panorama = self.warp_and_combine(panorama, img_next, H)

            if panorama is None:
                print("Error during warp and combine. Stopping.")
                # This case should ideally be handled inside warp_and_combine,
                # but checking again here for safety.
                return None  # Or the previous panorama state

            print(
                f" Stitching step {i + 1} complete. New panorama shape: {panorama.shape}"
            )

            # --- Added Code: Save intermediate result ---
            intermediate_filename = f"panorama_step_{i + 1}.png"
            cv2.imwrite(intermediate_filename, panorama)
            print(f" Intermediate panorama saved as '{intermediate_filename}'")
            # --- End Added Code ---

            # Optional: Display intermediate result
            plt.figure(figsize=(10, 8))
            plt.imshow(cv2.cvtColor(panorama, cv2.COLOR_BGR2RGB))
            plt.title(f"Panorama after stitching image {i + 1}")
            plt.axis("off")
            plt.show()

        print("\nStitching process finished.")
        return panorama


# ----- Main Execution Block -----
if __name__ == "__main__":
    # Define the path to the building images
    # IMPORTANT: Adjust this path to where your images are actually located!
    path = "building_image"  # Relative path assumption
    # Check if path exists, provide better error message
    if not os.path.isdir(path):
        alt_path = os.path.join("problem4_stitch", "building_image")  # Common structure
        if os.path.isdir(alt_path):
            path = alt_path
        else:
            print(
                f"Error: Image directory not found at '{os.path.abspath(path)}' or '{os.path.abspath(alt_path)}'."
            )
            print(
                "Please ensure the 'building_image' directory exists and contains the images,"
            )
            print("or update the 'path' variable in the script.")
            exit()

    # Use jpg extension as per traceback in the prompt
    # Ensure filenames match exactly (case-sensitive on some systems)
    img_files = [
        f"building_{i}.jpg" for i in range(1, 5)
    ]  # building_1.jpg, ..., building_4.jpg

    img_lst = []
    print(f"Loading images from: {os.path.abspath(path)}")
    for fname in img_files:
        img_path = os.path.join(path, fname)
        print(f" Attempting to load: {img_path}")
        img = cv2.imread(img_path)
        if img is None:
            print(f"Error: Could not load image {img_path}")
            print(" Check file existence, path, permissions, and file integrity.")
            # Try png as fallback if jpg fails
            png_fname = fname.replace(".jpg", ".png")
            png_path = os.path.join(path, png_fname)
            print(f" Attempting to load fallback: {png_path}")
            img = cv2.imread(png_path)
            if img is None:
                print(f"Error: Could not load {png_path} either.")
                exit()  # Exit if essential image is missing
            else:
                print(f" Loaded {png_fname} with shape {img.shape}")
                img_lst.append(img)
        else:
            print(f" Loaded {fname} with shape {img.shape}")
            img_lst.append(img)

    if not img_lst or len(img_lst) != 4:
        print(
            f"Error: Expected 4 images, but loaded {len(img_lst)}. Please check the image files and path."
        )
        exit()

    # Initialize the Stitch class (can pass SIFT parameters)
    stitcher = Stitch(
        sigma=1.6, num_intervals=3, assumed_blur=0.5, image_border_width=5
    )  # Example parameters

    # Perform stitching
    print("\nStarting image stitching...")
    final_panorama = stitcher.stitch_img_lst(img_lst)

    # Display or save the final result
    if final_panorama is not None:
        print("\nStitching successful!")
        # Save the result
        output_filename = (
            "building_panorama.png"  # Use PNG for potentially better quality
        )
        cv2.imwrite(output_filename, final_panorama)
        print(f"Final panorama saved as '{output_filename}'")

        # Display the result
        plt.figure(figsize=(15, 10))  # Adjust figure size as needed
        plt.imshow(cv2.cvtColor(final_panorama, cv2.COLOR_BGR2RGB))
        plt.title("Final Stitched Panorama (1-2-3-4)")
        plt.axis("off")  # Hide axes
        plt.tight_layout()
        plt.show()
    else:
        print("\nStitching failed.")
