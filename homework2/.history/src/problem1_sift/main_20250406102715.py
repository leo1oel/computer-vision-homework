import cv2
import matplotlib.pyplot as plt
import numpy as np


class SIFT:
    """
    Scale-Invariant Feature Transform (SIFT) implementation

    This class implements the SIFT algorithm for detecting and describing
    local features in images, which is invariant to translation, rotation,
    and scale changes.
    """

    def __init__(
        self,
        sigma=1.6,
        num_intervals=3,
        assumed_blur=0.5,
        image_border_width=5,
        contrast_threshold=0.04,
        eigenvalue_ratio=10,
    ):
        """
        Initialize SIFT detector with parameters

        Args:
            sigma: Base sigma for Gaussian blur
            num_intervals: Number of intervals per octave
            assumed_blur: Assumed initial blur in the input image
            image_border_width: Width of border to ignore for keypoint detection
            contrast_threshold: Threshold for contrast filtering
            eigenvalue_ratio: Threshold for edge filtering
        """
        self.sigma = sigma
        self.num_intervals = num_intervals
        self.assumed_blur = assumed_blur
        self.image_border_width = image_border_width
        self.contrast_threshold = contrast_threshold
        self.eigenvalue_ratio = eigenvalue_ratio
        self.float_tolerance = 1e-7
        self.max_matches = 50
        self.max_keypoints = 100

    def out(self, img):
        """
        Extract keypoints and descriptors from an image

        Args:
            img: Input image (color or grayscale)

        Returns:
            tuple: (keypoints, descriptors)
        """
        # Convert image to grayscale if needed
        gray_img = self._convert_to_grayscale(img)

        # Build image pyramid
        base_image = self._generate_base_image(gray_img)
        num_octaves = self._compute_number_of_octaves(base_image.shape)
        gaussian_kernels = self._generate_gaussian_kernels()
        gaussian_images = self._generate_gaussian_images(
            base_image, num_octaves, gaussian_kernels
        )
        dog_images = self._generate_dog_images(gaussian_images)

        # Detect keypoints
        keypoints = self._detect_keypoints(gaussian_images, dog_images)

        # Generate descriptors
        descriptors = self._generate_descriptors(keypoints, gaussian_images)

        return keypoints, descriptors

    def vis(self, img):
        """
        Visualize SIFT keypoints with their scales and orientations

        Args:
            img: Input image
            max_keypoints: Maximum number of keypoints to display

        Returns:
            Image with visualized keypoints
        """
        # Get keypoints
        keypoints, _ = self.out(img)

        # Limit number of keypoints for clearer visualization
        if len(keypoints) > self.max_keypoints:
            keypoints = sorted(keypoints, key=lambda x: x.response, reverse=True)[
                : self.max_keypoints
            ]

        # Create visualization image
        vis_img = self._prepare_visualization_image(img)

        # Draw keypoints
        for keypoint in keypoints:
            self._draw_keypoint(vis_img, keypoint)

        # Display and save result
        self._show_and_save_image(
            vis_img,
            "SIFT Keypoints",
            f"{len(keypoints)} keypoints",
            "sift_keypoints.png",
        )

        return vis_img

    def match(self, img1, img2):
        """
        Match keypoints between two images and visualize the matches

        Args:
            img1: First image
            img2: Second image
            max_matches: Maximum number of matches to display

        Returns:
            tuple: (matched image, good matches)
        """
        # Extract features
        keypoints1, descriptors1 = self.out(img1)
        keypoints2, descriptors2 = self.out(img2)

        # Match features
        matches, good_matches = self._match_features(descriptors1, descriptors2)

        # Limit number of matches for clarity
        if len(good_matches) > self.max_matches:
            good_matches = sorted(good_matches, key=lambda x: x.distance)[
                : self.max_matches
            ]

        # Draw matches
        img_matches = cv2.drawMatches(
            img1,
            keypoints1,
            img2,
            keypoints2,
            good_matches,
            None,
            flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
        )

        # Display and save result
        self._show_and_save_image(
            img_matches,
            "SIFT Matches",
            f"{len(good_matches)} matches",
            "sift_matches.png",
        )

        return img_matches, good_matches

    def verify_invariance(self, img, transformation_type="translation", params=None):
        """
        Verify SIFT invariance by applying a transformation and matching keypoints

        Args:
            img: Input image
            transformation_type: Type of transformation ('translation', 'rotation', or 'scale')
            params: Parameters for the transformation

        Returns:
            tuple: (transformed image, matched image)
        """
        # Set default parameters if not provided
        if params is None:
            params = self._get_default_transform_params(transformation_type)

        # Apply transformation
        transformed_img, transform_desc = self._apply_transformation(
            img, transformation_type, params
        )

        # Match keypoints
        img_matches, good_matches = self.match(img, transformed_img)

        # Add specific title
        plt.figure(figsize=(12, 8))
        plt.imshow(cv2.cvtColor(img_matches, cv2.COLOR_BGR2RGB))
        plt.title(f"SIFT Invariance to {transform_desc} ({len(good_matches)} matches)")
        plt.axis("off")
        plt.tight_layout()
        plt.savefig(f"sift_{transformation_type}_invariance.png")
        plt.show()

        return transformed_img, img_matches

    # ======== PRIVATE METHODS ========

    # ----- Image Preprocessing -----

    def _convert_to_grayscale(self, img):
        """Convert image to grayscale and float32 format"""
        if len(img.shape) == 3:
            gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            gray_img = img.copy()
        return gray_img.astype("float32")

    def _generate_base_image(self, image):
        """Generate base image by upsampling and blurring"""
        # Upsample the image by 2
        image = cv2.resize(image, None, fx=2, fy=2, interpolation=cv2.INTER_LINEAR)

        # Calculate sigma difference for blurring
        sigma_diff = np.sqrt(
            max((self.sigma**2) - ((2 * self.assumed_blur) ** 2), 0.01)
        )

        # Apply Gaussian blur
        return cv2.GaussianBlur(image, (0, 0), sigmaX=sigma_diff, sigmaY=sigma_diff)

    # ----- Scale Space Construction -----

    def _compute_number_of_octaves(self, image_shape):
        """Compute number of octaves in image pyramid"""
        return int(round(np.log(min(image_shape)) / np.log(2) - 1))

    def _generate_gaussian_kernels(self):
        """Generate list of gaussian kernels at which to blur the input image"""
        num_images_per_octave = self.num_intervals + 3
        k = 2 ** (1.0 / self.num_intervals)

        # Create array of sigma values
        gaussian_kernels = np.zeros(num_images_per_octave)
        gaussian_kernels[0] = self.sigma

        # Calculate sigma values for different intervals
        for image_index in range(1, num_images_per_octave):
            sigma_previous = (k ** (image_index - 1)) * self.sigma
            sigma_total = k * sigma_previous
            gaussian_kernels[image_index] = np.sqrt(sigma_total**2 - sigma_previous**2)

        return gaussian_kernels

    def _generate_gaussian_images(self, base_image, num_octaves, gaussian_kernels):
        """Generate scale-space pyramid of Gaussian images"""
        gaussian_images = []
        image = base_image.copy()

        for octave_index in range(num_octaves):
            gaussian_images_in_octave = [
                image
            ]  # First image in octave already has the correct blur

            # Create Gaussian images for one octave
            for gaussian_kernel in gaussian_kernels[1:]:
                image = cv2.GaussianBlur(
                    image, (0, 0), sigmaX=gaussian_kernel, sigmaY=gaussian_kernel
                )
                gaussian_images_in_octave.append(image)

            gaussian_images.append(gaussian_images_in_octave)

            # Downsample for next octave
            octave_base = gaussian_images_in_octave[-3]
            image = cv2.resize(
                octave_base,
                (octave_base.shape[1] // 2, octave_base.shape[0] // 2),
                interpolation=cv2.INTER_NEAREST,
            )

        return np.array(gaussian_images, dtype=object)

    def _generate_dog_images(self, gaussian_images):
        """Generate Difference-of-Gaussians image pyramid"""
        dog_images = []

        for gaussian_images_in_octave in gaussian_images:
            dog_images_in_octave = []

            # Compute DoG images for one octave by subtracting adjacent Gaussian images
            for i in range(len(gaussian_images_in_octave) - 1):
                dog_images_in_octave.append(
                    cv2.subtract(
                        gaussian_images_in_octave[i + 1], gaussian_images_in_octave[i]
                    )
                )

            dog_images.append(dog_images_in_octave)

        return np.array(dog_images, dtype=object)

    # ----- Keypoint Detection -----

    def _detect_keypoints(self, gaussian_images, dog_images):
        """Detect keypoints in the Difference-of-Gaussian pyramid"""
        # Find scale-space extrema
        keypoints = self._find_scale_space_extrema(gaussian_images, dog_images)

        # Remove duplicate keypoints
        keypoints = self._remove_duplicate_keypoints(keypoints)

        # Convert keypoints to input image size
        keypoints = self._convert_keypoints_to_input_image_size(keypoints)

        return keypoints

    def _find_scale_space_extrema(self, gaussian_images, dog_images):
        """Find pixel positions of all scale-space extrema in the image pyramid"""
        threshold = np.floor(0.5 * self.contrast_threshold / self.num_intervals * 255)
        keypoints = []

        # For each octave
        for octave_index, dog_images_in_octave in enumerate(dog_images):
            # For each image triplet in the octave
            for image_index in range(1, len(dog_images_in_octave) - 1):
                # Get the three adjacent DoG images
                prev_img = dog_images_in_octave[image_index - 1]
                curr_img = dog_images_in_octave[image_index]
                next_img = dog_images_in_octave[image_index + 1]

                # For each pixel (excluding borders)
                for i in range(
                    self.image_border_width, curr_img.shape[0] - self.image_border_width
                ):
                    for j in range(
                        self.image_border_width,
                        curr_img.shape[1] - self.image_border_width,
                    ):
                        # Check if pixel is an extremum
                        if self._is_pixel_extremum(
                            prev_img[i - 1 : i + 2, j - 1 : j + 2],
                            curr_img[i - 1 : i + 2, j - 1 : j + 2],
                            next_img[i - 1 : i + 2, j - 1 : j + 2],
                            threshold,
                        ):
                            # Refine the keypoint location
                            refined_keypoint = self._refine_keypoint_location(
                                i, j, image_index, octave_index, dog_images_in_octave
                            )

                            if refined_keypoint:
                                keypoint, localized_img_idx = refined_keypoint

                                # Compute orientations for the keypoint
                                keypoints_with_orientations = (
                                    self._compute_keypoint_orientations(
                                        keypoint,
                                        octave_index,
                                        gaussian_images[octave_index][
                                            localized_img_idx
                                        ],
                                    )
                                )

                                # Add all keypoints with their orientations
                                keypoints.extend(keypoints_with_orientations)

        return keypoints

    def _is_pixel_extremum(
        self, prev_subimage, curr_subimage, next_subimage, threshold
    ):
        """Check if pixel is a local maximum or minimum in 3D space"""
        center_pixel = curr_subimage[1, 1]

        if abs(center_pixel) <= threshold:
            return False

        if center_pixel > 0:
            # Check if maximum
            return (
                np.all(center_pixel >= prev_subimage)
                and np.all(center_pixel >= next_subimage)
                and np.all(center_pixel >= curr_subimage[0, :])
                and np.all(center_pixel >= curr_subimage[2, :])
                and center_pixel >= curr_subimage[1, 0]
                and center_pixel >= curr_subimage[1, 2]
            )
        else:
            # Check if minimum
            return (
                np.all(center_pixel <= prev_subimage)
                and np.all(center_pixel <= next_subimage)
                and np.all(center_pixel <= curr_subimage[0, :])
                and np.all(center_pixel <= curr_subimage[2, :])
                and center_pixel <= curr_subimage[1, 0]
                and center_pixel <= curr_subimage[1, 2]
            )

    def _compute_gradient(self, pixel_cube):
        """Compute gradient at center pixel of 3x3x3 cube"""
        dx = 0.5 * (pixel_cube[1, 1, 2] - pixel_cube[1, 1, 0])
        dy = 0.5 * (pixel_cube[1, 2, 1] - pixel_cube[1, 0, 1])
        ds = 0.5 * (pixel_cube[2, 1, 1] - pixel_cube[0, 1, 1])
        return np.array([dx, dy, ds])

    def _compute_hessian(self, pixel_cube):
        """Compute Hessian matrix at center pixel of 3x3x3 cube"""
        center = pixel_cube[1, 1, 1]

        # Second derivatives
        dxx = pixel_cube[1, 1, 2] - 2 * center + pixel_cube[1, 1, 0]
        dyy = pixel_cube[1, 2, 1] - 2 * center + pixel_cube[1, 0, 1]
        dss = pixel_cube[2, 1, 1] - 2 * center + pixel_cube[0, 1, 1]

        # Mixed derivatives
        dxy = 0.25 * (
            pixel_cube[1, 2, 2]
            - pixel_cube[1, 2, 0]
            - pixel_cube[1, 0, 2]
            + pixel_cube[1, 0, 0]
        )
        dxs = 0.25 * (
            pixel_cube[2, 1, 2]
            - pixel_cube[2, 1, 0]
            - pixel_cube[0, 1, 2]
            + pixel_cube[0, 1, 0]
        )
        dys = 0.25 * (
            pixel_cube[2, 2, 1]
            - pixel_cube[2, 0, 1]
            - pixel_cube[0, 2, 1]
            + pixel_cube[0, 0, 1]
        )

        return np.array([[dxx, dxy, dxs], [dxy, dyy, dys], [dxs, dys, dss]])

    def _refine_keypoint_location(
        self, i, j, image_index, octave_index, dog_images_in_octave, num_attempts=5
    ):
        """Refine keypoint location using quadratic fit"""
        image_shape = dog_images_in_octave[0].shape

        for attempt in range(num_attempts):
            # Get the three adjacent DoG images
            prev_img = dog_images_in_octave[max(0, image_index - 1)]
            curr_img = dog_images_in_octave[image_index]
            next_img = dog_images_in_octave[
                min(len(dog_images_in_octave) - 1, image_index + 1)
            ]

            # Extract 3x3x3 pixel cube around the keypoint
            try:
                pixel_cube = (
                    np.stack(
                        [
                            prev_img[i - 1 : i + 2, j - 1 : j + 2],
                            curr_img[i - 1 : i + 2, j - 1 : j + 2],
                            next_img[i - 1 : i + 2, j - 1 : j + 2],
                        ]
                    ).astype("float32")
                    / 255.0
                )
            except ValueError:
                # Cube extraction failed (at image boundary)
                return None

            # Compute gradient and Hessian
            gradient = self._compute_gradient(pixel_cube)
            hessian = self._compute_hessian(pixel_cube)

            # Solve for extremum update
            try:
                extremum_update = -np.linalg.lstsq(hessian, gradient, rcond=None)[0]
            except np.linalg.LinAlgError:
                return None

            # If the update is small, we've converged
            if np.all(np.abs(extremum_update) < 0.5):
                break

            # Update pixel coordinates
            j += int(round(extremum_update[0]))
            i += int(round(extremum_update[1]))
            image_index += int(round(extremum_update[2]))

            # Check if updated coordinates are within image bounds
            if (
                i < self.image_border_width
                or i >= image_shape[0] - self.image_border_width
                or j < self.image_border_width
                or j >= image_shape[1] - self.image_border_width
                or image_index < 1
                or image_index >= len(dog_images_in_octave) - 1
            ):
                return None

        # If we haven't converged after max attempts, skip this keypoint
        if attempt >= num_attempts - 1:
            return None

        # Calculate function value at updated extremum
        function_value = pixel_cube[1, 1, 1] + 0.5 * np.dot(gradient, extremum_update)

        # Check contrast threshold
        if abs(function_value) * self.num_intervals < self.contrast_threshold:
            return None

        # Check edge response
        xy_hessian = hessian[:2, :2]
        xy_hessian_trace = np.trace(xy_hessian)
        xy_hessian_det = np.linalg.det(xy_hessian)

        # Filter out edge responses
        if (
            xy_hessian_det <= 0
            or (xy_hessian_trace**2) * self.eigenvalue_ratio
            >= ((self.eigenvalue_ratio + 1) ** 2) * xy_hessian_det
        ):
            return None

        # Create keypoint
        keypoint = cv2.KeyPoint()

        # Set keypoint properties
        keypoint.pt = (
            (j + extremum_update[0]) * (2**octave_index),
            (i + extremum_update[1]) * (2**octave_index),
        )
        keypoint.octave = (
            octave_index
            + image_index * (2**8)
            + int(round((extremum_update[2] + 0.5) * 255)) * (2**16)
        )
        keypoint.size = (
            self.sigma
            * (2 ** ((image_index + extremum_update[2]) / float(self.num_intervals)))
            * (2 ** (octave_index + 1))
        )
        keypoint.response = abs(function_value)

        return keypoint, image_index

    def _compute_keypoint_orientations(
        self,
        keypoint,
        octave_index,
        gaussian_image,
        radius_factor=3,
        num_bins=36,
        peak_ratio=0.8,
        scale_factor=1.5,
    ):
        """Compute orientations for a keypoint based on local gradients"""
        keypoints_with_orientations = []
        image_shape = gaussian_image.shape

        # Scale factors
        scale = scale_factor * keypoint.size / float(2 ** (octave_index + 1))
        radius = int(round(radius_factor * scale))
        sigma = scale * 0.5  # Gaussian weight sigma

        # Initialize histograms
        histogram = np.zeros(num_bins)

        # For each pixel in the circular region around keypoint
        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                # Skip pixels outside the circle
                if dx * dx + dy * dy > radius * radius:
                    continue

                # Get pixel coordinates in the gaussian image
                y = int(round(keypoint.pt[1] / float(2**octave_index))) + dy
                x = int(round(keypoint.pt[0] / float(2**octave_index))) + dx

                # Skip pixels outside the image
                if y < 1 or y >= image_shape[0] - 1 or x < 1 or x >= image_shape[1] - 1:
                    continue

                # Compute gradient
                dx_gradient = gaussian_image[y, x + 1] - gaussian_image[y, x - 1]
                dy_gradient = gaussian_image[y - 1, x] - gaussian_image[y + 1, x]

                # Compute magnitude and orientation
                gradient_magnitude = np.sqrt(
                    dx_gradient * dx_gradient + dy_gradient * dy_gradient
                )
                gradient_orientation = (
                    np.rad2deg(np.arctan2(dy_gradient, dx_gradient)) % 360
                )

                # Weight by distance from keypoint and magnitude
                weight = (
                    np.exp(-(dx * dx + dy * dy) / (2 * sigma * sigma))
                    * gradient_magnitude
                )

                # Add to histogram
                bin_idx = int(gradient_orientation * num_bins / 360.0) % num_bins
                histogram[bin_idx] += weight

        # Smooth histogram
        smooth_histogram = np.zeros_like(histogram)
        for bin_idx in range(num_bins):
            smooth_histogram[bin_idx] = (
                (
                    histogram[(bin_idx - 2) % num_bins]
                    + histogram[(bin_idx + 2) % num_bins]
                )
                / 16
                + (
                    histogram[(bin_idx - 1) % num_bins]
                    + histogram[(bin_idx + 1) % num_bins]
                )
                / 4
                + histogram[bin_idx] * 6 / 8
            )

        # Find peaks in the histogram
        orientation_max = np.max(smooth_histogram)
        peaks = np.where(
            (smooth_histogram > np.roll(smooth_histogram, 1))
            & (smooth_histogram > np.roll(smooth_histogram, -1))
        )[0]

        # Create keypoint for each significant peak
        for peak_idx in peaks:
            peak_value = smooth_histogram[peak_idx]

            # Only use peaks above peak_ratio
            if peak_value >= peak_ratio * orientation_max:
                # Quadratic interpolation for accurate peak position
                bin_left = smooth_histogram[(peak_idx - 1) % num_bins]
                bin_right = smooth_histogram[(peak_idx + 1) % num_bins]

                # Interpolate peak position
                if bin_left == bin_right:
                    interp_peak_idx = peak_idx
                else:
                    interp_peak_idx = (
                        peak_idx
                        + 0.5
                        * (bin_left - bin_right)
                        / (bin_left - 2 * peak_value + bin_right)
                    ) % num_bins

                # Convert to degrees
                orientation = 360.0 - interp_peak_idx * 360.0 / num_bins
                if abs(orientation - 360.0) < self.float_tolerance:
                    orientation = 0

                # Create new keypoint with this orientation
                oriented_keypoint = cv2.KeyPoint(
                    keypoint.pt[0],
                    keypoint.pt[1],
                    keypoint.size,
                    orientation,
                    keypoint.response,
                    keypoint.octave,
                )
                keypoints_with_orientations.append(oriented_keypoint)

        return keypoints_with_orientations

    def _remove_duplicate_keypoints(self, keypoints):
        """Sort keypoints and remove duplicates"""
        if len(keypoints) < 2:
            return keypoints

        # Sort keypoints
        keypoints = sorted(
            keypoints,
            key=lambda x: (x.pt[0], x.pt[1], -x.size, x.angle, -x.response, x.octave),
        )

        # Remove duplicates
        unique_keypoints = []
        prev_kp = keypoints[0]
        unique_keypoints.append(prev_kp)

        for curr_kp in keypoints[1:]:
            # If keypoint is different from previous one, add it
            if (
                prev_kp.pt[0] != curr_kp.pt[0]
                or prev_kp.pt[1] != curr_kp.pt[1]
                or prev_kp.size != curr_kp.size
                or prev_kp.angle != curr_kp.angle
            ):
                unique_keypoints.append(curr_kp)
                prev_kp = curr_kp

        return unique_keypoints

    def _convert_keypoints_to_input_image_size(self, keypoints):
        """Convert keypoints to input image size (half the size of base image)"""
        return [self._adjust_keypoint_scale(keypoint) for keypoint in keypoints]

    def _adjust_keypoint_scale(self, keypoint):
        """Adjust keypoint properties for the input image size"""
        # Create a new keypoint
        adjusted_keypoint = cv2.KeyPoint(
            keypoint.pt[0] * 0.5,
            keypoint.pt[1] * 0.5,
            keypoint.size * 0.5,
            keypoint.angle,
            keypoint.response,
            (keypoint.octave & ~255) | ((keypoint.octave - 1) & 255),
        )
        return adjusted_keypoint

    # ----- Descriptor Generation -----

    def _generate_descriptors(
        self,
        keypoints,
        gaussian_images,
        window_width=4,
        num_bins=8,
        scale_multiplier=3,
        max_value=0.2,
    ):
        """Generate descriptors for each keypoint"""
        descriptors = []

        for keypoint in keypoints:
            # Get octave, layer and scale
            octave, layer, scale = self._unpack_octave(keypoint)

            # Get gaussian image at the appropriate scale
            gaussian_image = gaussian_images[octave + 1][layer]
            rows, cols = gaussian_image.shape

            # Get the rotated grid coordinates
            angle_rad = np.deg2rad(360.0 - keypoint.angle)
            cos_angle = np.cos(angle_rad)
            sin_angle = np.sin(angle_rad)

            # Radius of the region used to compute the descriptor
            weight_sigma = window_width * 0.5
            exp_factor = -1.0 / (2 * weight_sigma * weight_sigma)

            # Point in the gaussian image
            point = np.round(scale * np.array(keypoint.pt)).astype("int")

            # Histogram parameters
            hist_width = scale_multiplier * 0.5 * scale * keypoint.size
            half_width = int(
                min(
                    np.round(hist_width * np.sqrt(2) * (window_width + 1) * 0.5),
                    np.sqrt(rows * rows + cols * cols),
                )
            )
            bins_per_rad = num_bins / (2 * np.pi)

            # Initialize histograms
            histogram = np.zeros((window_width, window_width, num_bins))

            # For each pixel in the patch
            for row in range(-half_width, half_width + 1):
                for col in range(-half_width, half_width + 1):
                    # Get rotated coordinates
                    rot_row = row * cos_angle - col * sin_angle
                    rot_col = row * sin_angle + col * cos_angle

                    # Get normalized coordinates in terms of histogram bins
                    row_bin = rot_row / hist_width + window_width // 2 - 0.5
                    col_bin = rot_col / hist_width + window_width // 2 - 0.5

                    # Skip if bin coordinates are outside histogram
                    if (
                        row_bin < -1
                        or row_bin >= window_width
                        or col_bin < -1
                        or col_bin >= window_width
                    ):
                        continue

                    # Get pixel coordinates in the gaussian image
                    img_row = point[1] + row
                    img_col = point[0] + col

                    # Skip if outside the image
                    if (
                        img_row < 1
                        or img_row >= rows - 1
                        or img_col < 1
                        or img_col >= cols - 1
                    ):
                        continue

                    # Compute gradient
                    dx = (
                        gaussian_image[img_row, img_col + 1]
                        - gaussian_image[img_row, img_col - 1]
                    )
                    dy = (
                        gaussian_image[img_row - 1, img_col]
                        - gaussian_image[img_row + 1, img_col]
                    )

                    # Compute magnitude and orientation
                    gradient_magnitude = np.sqrt(dx * dx + dy * dy)
                    gradient_orientation = np.arctan2(dy, dx) % (2 * np.pi)

                    # Weight by distance and magnitude
                    weight = (
                        np.exp((rot_row * rot_row + rot_col * rot_col) * exp_factor)
                        * gradient_magnitude
                    )

                    # Trilinear interpolation
                    row_bin_floor, col_bin_floor = np.floor([row_bin, col_bin]).astype(
                        int
                    )
                    orientation_bin = gradient_orientation * bins_per_rad
                    orientation_bin_floor = int(np.floor(orientation_bin)) % num_bins
                    orientation_bin_ceil = (orientation_bin_floor + 1) % num_bins

                    # Calculate interpolation weights
                    row_frac = row_bin - row_bin_floor
                    col_frac = col_bin - col_bin_floor
                    orientation_frac = orientation_bin - orientation_bin_floor

                    # For adjacent bins in row, col, and orientation
                    for r_bin in range(row_bin_floor, row_bin_floor + 2):
                        row_weight = weight * (
                            1 - row_frac if r_bin == row_bin_floor else row_frac
                        )
                        if r_bin < 0 or r_bin >= window_width:
                            continue

                        for c_bin in range(col_bin_floor, col_bin_floor + 2):
                            col_weight = row_weight * (
                                1 - col_frac if c_bin == col_bin_floor else col_frac
                            )
                            if c_bin < 0 or c_bin >= window_width:
                                continue

                            # Add weighted gradient to the appropriate histogram bins
                            histogram[r_bin, c_bin, orientation_bin_floor] += (
                                col_weight * (1 - orientation_frac)
                            )
                            histogram[r_bin, c_bin, orientation_bin_ceil] += (
                                col_weight * orientation_frac
                            )

            # Flatten and normalize descriptor
            descriptor_vector = histogram.flatten()

            # Normalize for illumination invariance
            norm = np.linalg.norm(descriptor_vector)
            if norm > 0:
                descriptor_vector /= norm

            # Threshold to reduce influence of large gradients
            descriptor_vector = np.minimum(descriptor_vector, max_value)

            # Renormalize
            norm = np.linalg.norm(descriptor_vector)
            if norm > 0:
                descriptor_vector /= norm

            # Convert to uint8
            descriptor_vector = np.round(np.clip(descriptor_vector * 255, 0, 255))

            descriptors.append(descriptor_vector)

        return np.array(descriptors, dtype="float32")

    def _unpack_octave(self, keypoint):
        """Extract octave, layer, and scale from keypoint.octave"""
        octave = keypoint.octave & 255
        layer = (keypoint.octave >> 8) & 255

        # Handle negative octaves
        if octave >= 128:
            octave = octave | -128

        scale = 1 / float(1 << octave) if octave >= 0 else float(1 << -octave)
        return octave, layer, scale

    # ----- Visualization Helpers -----

    def _prepare_visualization_image(self, img):
        """Prepare image for visualization"""
        if len(img.shape) == 3:
            vis_img = img.copy()
        else:
            vis_img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        return vis_img

    def _draw_keypoint(self, img, keypoint):
        """Draw a single keypoint with its scale and orientation"""
        x, y = int(keypoint.pt[0]), int(keypoint.pt[1])
        size = int(keypoint.size)
        angle = keypoint.angle

        # Draw circle for keypoint location
        cv2.circle(img, (x, y), 2, (0, 255, 255), -1)

        # Draw line indicating orientation
        end_x = int(x + size * np.cos(np.deg2rad(angle)))
        end_y = int(y + size * np.sin(np.deg2rad(angle)))
        cv2.line(img, (x, y), (end_x, end_y), (0, 255, 255), 1)

        # Draw circle indicating scale
        cv2.circle(img, (x, y), size, (0, 255, 255), 1)

    def _show_and_save_image(self, img, title_prefix, subtitle, filename):
        """Display and save visualization image"""
        plt.figure(figsize=(10, 8))
        plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        plt.title(f"{title_prefix} with Scale and Orientation (showing {subtitle})")
        plt.axis("off")
        plt.tight_layout()
        plt.savefig(filename)
        plt.show()

    # ----- Feature Matching -----

    def _match_features(self, descriptors1, descriptors2, ratio_threshold=0.75):
        """Match feature descriptors using a ratio test"""
        # Create brute-force matcher
        bf = cv2.BFMatcher()

        # Match descriptors (k=2 for ratio test)
        matches = bf.knnMatch(descriptors1, descriptors2, k=2)

        # Apply ratio test
        good_matches = []
        for m, n in matches:
            if m.distance < ratio_threshold * n.distance:
                good_matches.append(m)

        return matches, good_matches

    # ----- Transformation Helpers -----

    def _get_default_transform_params(self, transformation_type):
        """Get default parameters for each transformation type"""
        if transformation_type == "translation":
            return (50, 50)  # (x, y) translation
        elif transformation_type == "rotation":
            return 45  # degrees
        elif transformation_type == "scale":
            return 1.5  # scale factor
        else:
            raise ValueError(
                "Transformation must be 'translation', 'rotation', or 'scale'"
            )

    def _apply_transformation(self, img, transformation_type, params):
        """Apply transformation to the image"""
        if transformation_type == "translation":
            tx, ty = params
            rows, cols = img.shape[:2]
            M = np.float32([[1, 0, tx], [0, 1, ty]])
            transformed_img = cv2.warpAffine(img, M, (cols, rows))
            transform_desc = f"Translation ({tx}, {ty})"

        elif transformation_type == "rotation":
            angle = params
            rows, cols = img.shape[:2]
            M = cv2.getRotationMatrix2D((cols / 2, rows / 2), angle, 1)
            transformed_img = cv2.warpAffine(img, M, (cols, rows))
            transform_desc = f"Rotation {angle}°"

        elif transformation_type == "scale":
            scale = params
            transformed_img = cv2.resize(
                img, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR
            )

            # Make same size as original
            if scale > 1:
                # Crop
                h, w = img.shape[:2]
                h_new, w_new = transformed_img.shape[:2]
                start_h = (h_new - h) // 2
                start_w = (w_new - w) // 2
                transformed_img = transformed_img[
                    start_h : start_h + h, start_w : start_w + w
                ]
            else:
                # Pad
                h, w = img.shape[:2]
                h_new, w_new = transformed_img.shape[:2]
                pad_h = (h - h_new) // 2
                pad_w = (w - w_new) // 2
                transformed_img = cv2.copyMakeBorder(
                    transformed_img,
                    pad_h,
                    pad_h,
                    pad_w,
                    pad_w,
                    cv2.BORDER_CONSTANT,
                    value=0,
                )

            transform_desc = f"Scale {scale}x"
        else:
            raise ValueError(
                "Transformation must be 'translation', 'rotation', or 'scale'"
            )

        return transformed_img, transform_desc


def demonstrate_sift_features(image_path="school_gate.jpeg"):
    """
    Demonstrate SIFT features and their invariance properties

    Args:
        image_path: Path to the input image
    """
    # Load image
    img = load_image(image_path)
    if img is None:
        return

    # Initialize SIFT detector
    sift = SIFT(sigma=1.6, num_intervals=3, assumed_blur=0.5, image_border_width=5)

    print("===== SIFT Feature Demonstration =====")

    # 1. Visualize keypoints
    print("\n1. Visualizing SIFT keypoints...")
    visualize_keypoints(sift, img)

    # 2. Demonstrate invariance properties
    demonstrate_invariance(sift, img)

    print("\nSIFT demonstration completed successfully!")


def load_image(image_path):
    """Load image from file"""
    try:
        img = cv2.imread(image_path)
        if img is None:
            print(f"Error: Could not read image from {image_path}")
            return None
        print(f"Successfully loaded image: {image_path}")
        print(f"Image dimensions: {img.shape[1]}x{img.shape[0]}")
        return img
    except Exception as e:
        print(f"Error loading image: {e}")
        return None


def visualize_keypoints(sift, img):
    """Visualize SIFT keypoints"""
    keypoints, _ = sift.out(img)
    print(f"Detected {len(keypoints)} keypoints")

    # Visualize keypoints
    sift.vis(img)


def demonstrate_invariance(sift, img):
    """Demonstrate SIFT invariance to translation, rotation and scale"""
    # Translation invariance
    print("\n2. Testing translation invariance...")
    # translation_params = (50, 30)  # 50px right, 30px down
    # sift.verify_invariance(img, "translation", translation_params)

    # Rotation invariance
    print("\n3. Testing rotation invariance...")
    rotation_params = 10  # 10 degrees
    sift.verify_invariance(img, "rotation", rotation_params)

    # Scale invariance
    print("\n4. Testing scale invariance...")
    # scale_params = 1.5  # 1.5x scale
    # sift.verify_invariance(img, "scale", scale_params)


def match_images(sift, img1, img2, title="SIFT Matches"):
    """Match features between two images"""
    img_matches, good_matches = sift.match(img1, img2)
    print(f"Found {len(good_matches)} good matches between images")
    return img_matches, good_matches


if __name__ == "__main__":
    demonstrate_sift_features()
