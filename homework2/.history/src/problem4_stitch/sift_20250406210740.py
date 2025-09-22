import time

import cv2
import numpy as np


class Timer:
    """Simple timer class for performance measurement"""

    def __init__(self):
        self.start_time = time.time()
        self.status = 0

    def __call__(self):
        if self.status == 0:
            self.start_time = time.time()
            self.status = 1
        else:
            self.status = 0
            return time.time() - self.start_time


class SIFT:
    def __init__(
        self,
        num_octaves=5,
        num_scales_per_octave=7,
        base_sigma=1.6,
        match_threshold=0.9,
    ):
        """Initialize the SIFT detector"""
        self.timer = Timer()
        self.num_octaves = num_octaves
        self.num_scales = num_scales_per_octave
        self.base_sigma = base_sigma
        self.k = 2 ** (1 / self.num_scales)
        self.sigmas = [self.base_sigma * (self.k**i) for i in range(self.num_scales)]
        self.match_threshold = match_threshold

    def _gaussian_blur(self, img, sigma):
        """Apply Gaussian blur"""
        return cv2.GaussianBlur(img, (0, 0), sigmaX=sigma, sigmaY=sigma)

    def _build_scale_space(self, base_img):
        """Build the scale-space pyramid structure"""
        pyramid = []
        current_img = base_img

        for octave in range(self.num_octaves):
            # Store Difference of Gaussian images for the current octave
            octave_images = []
            blurred_images = []

            # Generate blurred images for the current octave
            for sigma in self.sigmas:
                blurred_images.append(self._gaussian_blur(current_img, sigma))

            # Calculate and store DoG images
            for i in range(self.num_scales - 1):
                octave_images.append(blurred_images[i] - blurred_images[i + 1])

            # Add to the pyramid
            pyramid.append(np.array(octave_images))

            # Prepare the base image for the next octave
            next_base_idx = self.num_scales - 3
            current_img = cv2.resize(
                blurred_images[next_base_idx],
                (current_img.shape[1] // 2, current_img.shape[0] // 2),
                interpolation=cv2.INTER_NEAREST,
            )

        return pyramid

    def _is_extremum(self, neighbors, threshold):
        """Check if the center point is a local extremum"""
        center = neighbors[1, 1, 1]
        if abs(center) < threshold:
            return False
        return (center > 0 and center >= np.max(neighbors)) or (
            center < 0 and center <= np.min(neighbors)
        )

    def _filter_edge_response(self, patch):
        """Check if the keypoint is an edge response"""
        # Calculate Hessian matrix components
        center = patch[1, 1]
        Dxx = patch[1, 2] + patch[1, 0] - 2 * center
        Dyy = patch[2, 1] + patch[0, 1] - 2 * center
        Dxy = patch[0, 0] - patch[0, 1] - patch[1, 0] + patch[1, 1]

        # Calculate the trace and determinant of the Hessian
        trace = Dxx + Dyy
        det = Dxx * Dyy - Dxy * Dxy

        # Avoid division by zero
        if abs(det) < 1e-7:
            return False

        # Edge response check
        edge_threshold = 10.0
        ratio = trace * trace / det
        if abs(ratio) > edge_threshold or abs(trace / det) > edge_threshold:
            return False

        return True

    def _orientation_histogram(self, angles, magnitudes, bins=36, offset=0):
        """Calculate the gradient orientation histogram"""
        hist = np.zeros(bins)
        bin_width = 360 / bins

        # Accumulate histogram
        for angle, magnitude in zip(angles, magnitudes):
            bin_idx = int(((angle + offset) % 360) / bin_width)
            hist[bin_idx] += magnitude

        # Smooth the histogram
        smoothed = np.zeros(bins)
        for i in range(bins):
            smoothed[i] = (
                6 * hist[i]
                + 4 * (hist[(i - 1) % bins] + hist[(i + 1) % bins])
                + hist[(i - 2) % bins]
                + hist[(i + 2) % bins]
            ) / 16

        return smoothed

    def _extract_keypoint_orientations(self, x, y, img, octave_idx, scale_idx):
        """Extract keypoint orientations"""
        bins = 36
        scale = self.sigmas[scale_idx]
        radius = int(round(3 * scale))

        # Calculate gradients
        dx = (
            img[x - radius + 1 : x + radius + 2, y - radius : y + radius + 1]
            - img[x - radius - 1 : x + radius, y - radius : y + radius + 1]
        )
        dy = (
            img[x - radius : x + radius + 1, y - radius + 1 : y + radius + 2]
            - img[x - radius : x + radius + 1, y - radius - 1 : y + radius]
        )
        angles = np.degrees(np.arctan2(dy, dx)) % 360

        # Apply Gaussian weighting
        g_range = np.arange(-radius, radius + 1)
        gaussian = np.exp(-(g_range**2) / (2 * scale**2))
        gaussian /= np.sum(gaussian)
        gaussian_weights = np.outer(gaussian, gaussian)

        magnitudes = np.sqrt(dx * dx + dy * dy) * gaussian_weights

        # Calculate histogram and find peaks
        histogram = self._orientation_histogram(
            angles.flatten(), magnitudes.flatten(), bins
        )
        max_val = np.max(histogram)
        peak_ratio = 0.8
        keypoints = []

        # Find all major orientations
        for i in range(bins):
            if (
                histogram[i] > histogram[i - 1]
                and histogram[i] > histogram[(i + 1) % bins]
                and histogram[i] >= peak_ratio * max_val
            ):
                orientation = i * 360 / bins
                keypoint = (
                    x * (2**octave_idx),
                    y * (2**octave_idx),
                    scale * (2**octave_idx),
                    orientation,
                )
                keypoints.append(keypoint)

        return keypoints

    def _compute_descriptor(self, x, y, img, scale_idx, orientation):
        """Compute the SIFT descriptor"""
        # Trigonometric functions of the orientation angle
        cos_angle = np.cos(np.deg2rad(orientation))
        sin_angle = np.sin(np.deg2rad(orientation))

        # Set up the descriptor window
        scale = self.sigmas[scale_idx]
        radius = int(round(6 * scale))
        dx = np.zeros((2 * radius + 1, 2 * radius + 1))
        dy = np.zeros((2 * radius + 1, 2 * radius + 1))

        # Gaussian weights
        g_range = np.arange(-radius, radius + 1)
        gaussian = np.exp(-(g_range**2) / (4 * radius**2))
        gaussian /= np.sum(gaussian)
        gaussian_weights = np.outer(gaussian, gaussian)

        # Calculate gradients at rotated coordinates
        for i in range(-radius, radius + 1):
            for j in range(-radius, radius + 1):
                # Rotate coordinates
                x_rot = i * cos_angle + j * sin_angle + x
                y_rot = i * sin_angle - j * cos_angle + y

                x_rot = int(round(x_rot))
                y_rot = int(round(y_rot))

                # Skip points outside the boundary
                if (
                    x_rot <= 0
                    or x_rot >= img.shape[0] - 1
                    or y_rot <= 0
                    or y_rot >= img.shape[1] - 1
                ):
                    continue

                # Calculate gradients
                dx[i + radius, j + radius] = (
                    img[x_rot + 1, y_rot] - img[x_rot - 1, y_rot]
                ) / 2
                dy[i + radius, j + radius] = (
                    img[x_rot, y_rot + 1] - img[x_rot, y_rot - 1]
                ) / 2

        # Calculate gradient orientation and magnitude
        angles = np.degrees(np.arctan2(dy, dx)) % 360
        magnitudes = np.sqrt(dx * dx + dy * dy) * gaussian_weights

        # Divide the descriptor region into 4x4 blocks
        splits = [0, radius // 2, radius, radius * 3 // 2, 2 * radius + 1]
        descriptor = []

        # Calculate 8-orientation histogram for each block
        for i in range(4):
            for j in range(4):
                block_angles = angles[
                    splits[i] : splits[i + 1], splits[j] : splits[j + 1]
                ].flatten()
                block_magnitudes = magnitudes[
                    splits[i] : splits[i + 1], splits[j] : splits[j + 1]
                ].flatten()
                hist = self._orientation_histogram(
                    block_angles, block_magnitudes, 8, -orientation
                )
                descriptor.append(hist)

        # Concatenate histograms from all blocks
        descriptor = np.concatenate(descriptor)

        # Normalize and threshold to improve robustness
        norm = np.linalg.norm(descriptor)
        if norm > 0:
            descriptor /= norm

        # Clamp large values to reduce the effect of illumination changes
        descriptor[descriptor > 0.2] = 0.2

        # Re-normalize
        descriptor /= np.linalg.norm(descriptor)

        return descriptor

    def out(self, img):
        """Execute the SIFT algorithm, returning keypoints and descriptors"""
        img = img.astype(np.float32)
        pyramid = self._build_scale_space(img)

        keypoints = []
        descriptors = []

        # Find keypoints in the scale space
        for octave_idx, octave in enumerate(pyramid):
            H, W = octave[0].shape

            for scale_idx in range(1, self.num_scales - 2):
                # Border protection
                border = int(4 * self.sigmas[scale_idx] + 1)

                # Search each pixel
                for x in range(border, H - border):
                    for y in range(border, W - border):
                        # Check if it's a feature point
                        if self._is_extremum(
                            octave[
                                scale_idx - 1 : scale_idx + 2,
                                x - 1 : x + 2,
                                y - 1 : y + 2,
                            ],
                            1,
                        ) and self._filter_edge_response(
                            octave[scale_idx, x - 1 : x + 2, y - 1 : y + 2]
                        ):
                            # Extract orientations for this point
                            new_keypoints = self._extract_keypoint_orientations(
                                x, y, octave[scale_idx], octave_idx, scale_idx
                            )

                            # Add the found keypoints
                            keypoints.extend(new_keypoints)

                            # Compute descriptor for each orientation
                            for kp in new_keypoints:
                                descriptors.append(
                                    self._compute_descriptor(
                                        x, y, octave[scale_idx], scale_idx, kp[3]
                                    )
                                )

        return keypoints, descriptors

    def vis(self, img):
        """Visualize keypoints in the image"""
        # Convert to grayscale
        if len(img.shape) == 3 and img.shape[2] == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            vis_img = img.copy()  # Keep the color image for visualization
        else:
            gray = img.copy()
            vis_img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

        gray = gray.astype(np.float32)
        vis_img = vis_img.astype(np.uint8)

        # Get keypoints
        keypoints, _ = self.out(gray)
        print(f"Detected {len(keypoints)} SIFT keypoints")

        # Create an overlay layer for drawing keypoints to control transparency
        overlay = vis_img.copy()

        # Get scales of all keypoints for normalization
        scales = [kp[2] for kp in keypoints]
        if scales:
            min_scale, max_scale = min(scales), max(scales)
            scale_range = max_scale - min_scale if max_scale > min_scale else 1
        else:
            min_scale, scale_range = 0, 1

        # Draw each keypoint
        for kp in keypoints:
            y, x, scale, orientation = kp
            x, y = int(x), int(y)
            radius = int(max(2, scale))

            # Calculate color based on scale size (HSV: small=blue, large=red)
            normalized_scale = (
                (scale - min_scale) / scale_range if scale_range > 0 else 0.5
            )
            hue = int(240 - normalized_scale * 240)  # From blue (240) to red (0)
            hsv_color = np.uint8([[[hue, 255, 255]]])
            rgb_color = cv2.cvtColor(hsv_color, cv2.COLOR_HSV2BGR)[0][0]
            color = tuple(map(int, rgb_color))

            # Draw circle representing scale
            cv2.circle(overlay, (x, y), radius, color, 2)

            # Draw orientation line in white
            if orientation is not None:
                end_x = int(x + radius * np.cos(np.deg2rad(orientation)))
                end_y = int(y + radius * np.sin(np.deg2rad(orientation)))
                cv2.line(overlay, (x, y), (end_x, end_y), (255, 255, 255), 2)

            # Draw center point
            cv2.circle(overlay, (x, y), 2, (0, 0, 0), -1)
            cv2.circle(overlay, (x, y), 1, (255, 255, 255), -1)

        # Blend the overlay with the original image
        alpha = 0.7  # Transparency
        cv2.addWeighted(overlay, alpha, vis_img, 1 - alpha, 0, vis_img)

        # Information text and legend are no longer added
        return vis_img

    def match(self, img1, img2):
        """Match keypoints between two images"""
        # Save original images for visualization
        original_img1 = img1.copy()
        original_img2 = img2.copy()

        # Convert to grayscale
        if len(img1.shape) == 3 and img1.shape[2] == 3:
            gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
        else:
            gray1 = img1.copy()

        if len(img2.shape) == 3 and img2.shape[2] == 3:
            gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
        else:
            gray2 = img2.copy()

        # Convert to float type
        gray1 = gray1.astype(np.float32)
        gray2 = gray2.astype(np.float32)

        # Time and detect keypoints
        self.timer()
        keypoints1, descriptors1 = self.out(gray1)
        keypoints2, descriptors2 = self.out(gray2)
        print(f"Image 1: Detected {len(keypoints1)} keypoints")
        print(f"Image 2: Detected {len(keypoints2)} keypoints")
        print("Keypoint detection time:", self.timer())

        # Check if enough keypoints were found
        if not keypoints1 or not keypoints2:
            print("Not enough keypoints found in one or both images")
            return None

        # Convert descriptors to numpy arrays
        descriptors1 = np.array(descriptors1)
        descriptors2 = np.array(descriptors2)

        # Match descriptors
        matches = []
        match_distances = []  # Store distances of matches

        for i, desc1 in enumerate(descriptors1):
            # Calculate distances from the current descriptor to all others
            distances = np.linalg.norm(descriptors2 - desc1, axis=1)

            # Need at least two nearest neighbors for the ratio test
            if len(distances) < 2:
                continue

            # Find indices of the two smallest distances
            sorted_idx = np.argsort(distances)
            best_idx, second_best_idx = sorted_idx[0], sorted_idx[1]

            # Get distance values
            best_dist = distances[best_idx]
            second_best_dist = distances[second_best_idx]

            # Lowe's ratio test
            if second_best_dist == 0:  # Avoid division by zero
                continue
            if best_dist < self.match_threshold * second_best_dist:
                matches.append((i, best_idx))
                match_distances.append(best_dist)  # Record the match distance

        print(f"Found {len(matches)} matches after ratio test")

        # If no matches are found, return None
        if not matches:
            print("No matches found")
            return None

        # Sort matches by distance (helps visualize the best matches)
        matches_with_dist = [(m, d) for m, d in zip(matches, match_distances)]
        matches_with_dist.sort(key=lambda x: x[1])  # Sort by distance
        sorted_matches = [m for m, _ in matches_with_dist]

        # Get min and max distances for color mapping
        min_dist = min(match_distances)
        max_dist = max(match_distances)
        dist_range = max_dist - min_dist if max_dist > min_dist else 1

        # Visualize matches
        h1, w1 = original_img1.shape[:2]
        h2, w2 = original_img2.shape[:2]

        # Set the size of the output image, considering padding
        padding = 50  # Padding between the two images
        vis_height = max(h1, h2)
        vis_width = w1 + w2 + padding

        # Ensure images are in BGR format
        if len(original_img1.shape) == 2 or original_img1.shape[2] == 1:
            vis_img1 = cv2.cvtColor(original_img1.astype(np.uint8), cv2.COLOR_GRAY2BGR)
        else:
            vis_img1 = original_img1.astype(np.uint8)

        if len(original_img2.shape) == 2 or original_img2.shape[2] == 1:
            vis_img2 = cv2.cvtColor(original_img2.astype(np.uint8), cv2.COLOR_GRAY2BGR)
        else:
            vis_img2 = original_img2.astype(np.uint8)

        # Create visualization image (with gray background)
        vis_match_img = (
            np.ones((vis_height, vis_width, 3), dtype=np.uint8) * 220
        )  # Light gray
        vis_match_img[:h1, :w1] = vis_img1
        vis_match_img[:h2, w1 + padding : w1 + padding + w2] = vis_img2

        # Draw a vertical marker line in the space between the images
        cv2.line(
            vis_match_img,
            (w1 + padding // 2, 0),
            (w1 + padding // 2, vis_height),
            (180, 180, 180),
            2,
        )

        # Limit the number of matches displayed and prioritize the best ones
        max_matches = 50
        if len(sorted_matches) > max_matches:
            display_matches = sorted_matches[
                :max_matches
            ]  # Take the best max_matches matches
            print(
                f"Visualizing top {max_matches} matches (of {len(sorted_matches)} total)"
            )
        else:
            display_matches = sorted_matches
            print(f"Visualizing all {len(sorted_matches)} matches")

        # Create an overlay layer to apply transparency
        overlay = vis_match_img.copy()

        # Draw matches
        for idx, (idx1, idx2) in enumerate(display_matches):
            kp1 = keypoints1[idx1]
            kp2 = keypoints2[idx2]

            # Extract coordinates
            pt1 = (int(kp1[1]), int(kp1[0]))
            pt2 = (int(kp2[1]) + w1 + padding, int(kp2[0]))

            # Calculate color corresponding to match distance (good=green, poor=red)
            match_dist = match_distances[matches.index((idx1, idx2))]
            norm_dist = (match_dist - min_dist) / dist_range

            # Use HSV color space (120=green -> 0=red)
            hue = int(120 * (1 - norm_dist))
            hsv_color = np.uint8([[[hue, 255, 255]]])
            rgb_color = cv2.cvtColor(hsv_color, cv2.COLOR_HSV2BGR)[0][0]
            color = tuple(map(int, rgb_color))

            # Set line width, thicker for better matches
            line_width = max(1, int(3 * (1 - norm_dist) + 1))

            # Draw connecting line (using gradient)
            draw_line_with_gradient(overlay, pt1, pt2, color, line_width)

            # Draw circles at keypoints
            center_color = (0, 0, 0)  # Black border
            cv2.circle(overlay, pt1, 5, center_color, 2)
            cv2.circle(overlay, pt1, 4, color, -1)
            cv2.circle(overlay, pt2, 5, center_color, 2)
            cv2.circle(overlay, pt2, 4, color, -1)

        # Blend the overlay with the original image
        alpha = 0.8  # Transparency
        cv2.addWeighted(overlay, alpha, vis_match_img, 1 - alpha, 0, vis_match_img)

        # Text and legend are no longer added
        return vis_match_img


def draw_line_with_gradient(img, pt1, pt2, color, thickness=1):
    """Draw a line with gradient color"""
    # Calculate the length and direction of the line
    dx, dy = pt2[0] - pt1[0], pt2[1] - pt1[1]
    distance = np.sqrt(dx * dx + dy * dy)

    if distance < 1:  # Prevent division by zero
        cv2.line(img, pt1, pt2, color, thickness)
        return

    # Divide the line into multiple segments
    num_segments = max(int(distance / 5), 10)
    r, g, b = color

    for i in range(num_segments):
        start_ratio = i / num_segments
        end_ratio = (i + 1) / num_segments

        # Gradient point coordinates
        x1 = int(pt1[0] + dx * start_ratio)
        y1 = int(pt1[1] + dy * start_ratio)
        x2 = int(pt1[0] + dx * end_ratio)
        y2 = int(pt1[1] + dy * end_ratio)

        # Adjust alpha based on position
        alpha = 0.6 + 0.4 * np.sin(
            np.pi * start_ratio
        )  # Middle segments are more opaque
        segment_color = (int(b * alpha), int(g * alpha), int(r * alpha))

        cv2.line(img, (x1, y1), (x2, y2), segment_color, thickness)


if __name__ == "__main__":
    # Ensure the image path is correct relative to this script
    img_path = "school_gate.jpeg"

    try:
        img = cv2.imread(img_path)
        if img is None:
            raise FileNotFoundError(f"Image not found at path {img_path}")
    except Exception as e:
        print(f"Error loading image: {e}")
        exit()

    # Use a reasonable match threshold
    sift = SIFT(match_threshold=0.75)

    print("Processing original image...")
    vis_features_orig = sift.vis(img)
    if vis_features_orig is not None:
        cv2.imwrite("sift_features_orig.jpg", vis_features_orig)
        print("Original feature visualization saved to sift_features_orig.jpg")
    else:
        print("Original image feature visualization failed")

    # Create a transformed image for matching
    rows, cols = img.shape[:2]
    center = (cols // 2, rows // 2)
    scale = 0.9  # Slightly scale down
    angle = 15  # Rotate
    M = cv2.getRotationMatrix2D(center, angle, scale)
    # Add some translation
    M[0, 2] += cols * 0.05
    M[1, 2] += rows * 0.05
    transformed_img = cv2.warpAffine(
        img, M, (cols, rows), borderMode=cv2.BORDER_REPLICATE
    )
    cv2.imwrite("sift_transformed_img.jpg", transformed_img)
    print("Transformed image saved to sift_transformed_img.jpg")

    print("Processing transformed image...")
    vis_features_transformed = sift.vis(transformed_img)
    if vis_features_transformed is not None:
        cv2.imwrite("sift_features_transformed.jpg", vis_features_transformed)
        print(
            "Transformed feature visualization saved to sift_features_transformed.jpg"
        )
    else:
        print("Transformed image feature visualization failed")

    print("Matching original and transformed images...")
    match_img = sift.match(img, transformed_img)
    if match_img is not None:
        cv2.imwrite("sift_matches.jpg", match_img)
        print("Match visualization saved to sift_matches.jpg")
    else:
        print("Matching failed or no output image generated")

    print("SIFT demonstration completed")
