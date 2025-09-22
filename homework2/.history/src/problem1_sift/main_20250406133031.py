from functools import cmp_to_key

import cv2
import matplotlib.pyplot as plt
import numpy as np


class SIFT(object):
    def __init__(
        self, sigma=1.6, num_intervals=3, assumed_blur=0.5, image_border_width=5
    ):
        """
        Implement Scale-Invariant Feature Transform(SIFT) algorithm
        :param sigma: float, the sigma value for the Gaussian blur
        :param num_intervals: int, number of intervals per octave
        :param assumed_blur: float, assumed blur in the input image
        :param image_border_width: int, width of the border to ignore
        """
        self.sigma = sigma
        self.num_intervals = num_intervals
        self.assumed_blur = assumed_blur
        self.image_border_width = image_border_width
        self.float_tolerance = 1e-7

    # Core functionality methods remain the same
    def out(self, img):
        """
        Implement Scale-Invariant Feature Transform(SIFT) algorithm
        :param img: float/int array, shape: (height, width, channel)
        :return sift_results (keypoints, descriptors)
        """
        # Convert to grayscale if it's a color image
        if len(img.shape) == 3:
            gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            gray_img = img.copy()

        # Convert to float32
        gray_img = gray_img.astype("float32")

        # Compute base image
        base_image = self._generate_base_image(gray_img, self.sigma, self.assumed_blur)

        # Compute the number of octaves
        num_octaves = self._compute_number_of_octaves(base_image.shape)

        # Generate Gaussian kernels
        gaussian_kernels = self._generate_gaussian_kernels(
            self.sigma, self.num_intervals
        )

        # Generate Gaussian images
        gaussian_images = self._generate_gaussian_images(
            base_image, num_octaves, gaussian_kernels
        )

        # Generate DoG images
        dog_images = self._generate_dog_images(gaussian_images)

        # Find keypoints
        keypoints = self._find_scale_space_extrema(
            gaussian_images,
            dog_images,
            self.num_intervals,
            self.sigma,
            self.image_border_width,
        )

        # Remove duplicate keypoints
        keypoints = self._remove_duplicate_keypoints(keypoints)

        # Convert keypoints to input image size
        keypoints = self._convert_keypoints_to_input_image_size(keypoints)

        # Generate descriptors
        descriptors = self._generate_descriptors(keypoints, gaussian_images)

        return keypoints, descriptors

    def vis(self, img):
        """
        Visualize the key points of the given image, you can save the result as an image or just plot it.
        :param img: float/int array, shape: (height, width, channel)
        :return your own stuff (DIY is ok)
        """
        # Get keypoints
        keypoints, _ = self.out(img)

        # Select a subset of keypoints to make visualization clearer
        max_keypoints = 100  # Limit number of keypoints to display
        if len(keypoints) > max_keypoints:
            # Select keypoints with highest response
            keypoints = sorted(keypoints, key=lambda x: x.response, reverse=True)[
                :max_keypoints
            ]

        # Create a copy of the image
        if len(img.shape) == 3:
            img_with_keypoints = img.copy()
        else:
            img_with_keypoints = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

        # Draw keypoints with their scales and orientations
        for keypoint in keypoints:
            x, y = int(keypoint.pt[0]), int(keypoint.pt[1])
            size = int(keypoint.size)
            angle = keypoint.angle

            # Draw circle for keypoint location
            cv2.circle(img_with_keypoints, (x, y), 2, (0, 255, 255), -1)

            # Draw line indicating orientation
            end_x = int(x + size * np.cos(np.deg2rad(angle)))
            end_y = int(y + size * np.sin(np.deg2rad(angle)))
            cv2.line(img_with_keypoints, (x, y), (end_x, end_y), (0, 255, 255), 1)

            # Draw circle indicating scale
            cv2.circle(img_with_keypoints, (x, y), size, (0, 255, 255), 1)

        # Plot
        plt.figure(figsize=(10, 8))
        plt.imshow(cv2.cvtColor(img_with_keypoints, cv2.COLOR_BGR2RGB))
        plt.title(
            f"SIFT Keypoints with Scale and Orientation (showing {len(keypoints)} keypoints)"
        )
        plt.axis("off")
        plt.tight_layout()
        plt.savefig("sift_keypoints.png")
        plt.show()

        return img_with_keypoints

    def match(self, img1, img2):
        """
        Match keypoints between img1 and img2 and draw lines between the corresponding keypoints;
        you can save the result as an image or just plot it.
        :param img1: float/int array, shape: (height, width, channel)
        :param img2: float/int array, shape: (height, width, channel)
        :return your own stuff (DIY is ok)
        """
        # Get keypoints and descriptors for both images
        keypoints1, descriptors1 = self.out(img1)
        keypoints2, descriptors2 = self.out(img2)

        # Create brute-force matcher
        bf = cv2.BFMatcher()

        # Match descriptors
        matches = bf.knnMatch(descriptors1, descriptors2, k=2)

        # Apply ratio test
        good_matches = []
        for m, n in matches:
            if m.distance < 0.75 * n.distance:
                good_matches.append(m)

        # Limit number of matches for clarity
        max_matches = 50
        if len(good_matches) > max_matches:
            good_matches = sorted(good_matches, key=lambda x: x.distance)[:max_matches]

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

        # Plot
        plt.figure(figsize=(12, 8))
        plt.imshow(cv2.cvtColor(img_matches, cv2.COLOR_BGR2RGB))
        plt.title(f"SIFT Matches (showing {len(good_matches)} matches)")
        plt.axis("off")
        plt.tight_layout()
        plt.savefig("sift_matches.png")
        plt.show()

        return img_matches, good_matches

    def verify_invariance(self, img, transform_type="translation", params=None):
        """
        Verify the invariance of SIFT by applying transformation and matching keypoints
        :param img: float/int array, shape: (height, width, channel)
        :param transform_type: str, type of transformation to apply
        :param params: parameters for the transformation
        :return transformed image and visualization of matches
        """
        # Default transformation parameters if not provided
        if params is None:
            transform_params = {
                "translation": (50, 50),  # (dx, dy) offset
                "rotation": 10,  # degrees
                "scale": 1.5,  # scale factor
            }
            params = transform_params.get(transform_type)

        # Apply the selected transformation
        height, width = img.shape[:2]

        if transform_type == "translation":
            # Apply translation transform
            dx, dy = params
            transform_matrix = np.float32([[1, 0, dx], [0, 1, dy]])
            transformed = cv2.warpAffine(img, transform_matrix, (width, height))
            transform_description = f"Translation ({dx}, {dy})"

        elif transform_type == "rotation":
            # Apply rotation transform
            angle = params
            center = (width // 2, height // 2)
            transform_matrix = cv2.getRotationMatrix2D(center, angle, 1)
            transformed = cv2.warpAffine(img, transform_matrix, (width, height))
            transform_description = f"Rotation {angle}°"

        elif transform_type == "scale":
            # Apply scaling transform
            scale = params
            transformed = cv2.resize(
                img, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR
            )

            # Adjust image size to match original
            if scale > 1:
                # Need to crop
                h_new, w_new = transformed.shape[:2]
                start_h = (h_new - height) // 2
                start_w = (w_new - width) // 2
                transformed = transformed[
                    start_h : start_h + height, start_w : start_w + width
                ]
            else:
                # Need to pad
                h_new, w_new = transformed.shape[:2]
                pad_h = (height - h_new) // 2
                pad_w = (width - w_new) // 2
                transformed = cv2.copyMakeBorder(
                    transformed,
                    pad_h,
                    pad_h,
                    pad_w,
                    pad_w,
                    cv2.BORDER_CONSTANT,
                    value=0,
                )
            transform_description = f"Scale {scale}x"

        else:
            raise ValueError(
                "Transformation must be 'translation', 'rotation', or 'scale'"
            )

        # Match original and transformed images
        img_matches, good_matches = self.match(img, transformed)

        # Create visualization with specific title
        plt.figure(figsize=(12, 8))
        plt.imshow(cv2.cvtColor(img_matches, cv2.COLOR_BGR2RGB))
        plt.title(
            f"SIFT Invariance to {transform_description} ({len(good_matches)} matches)"
        )
        plt.axis("off")
        plt.tight_layout()
        plt.savefig(f"sift_{transform_type}_invariance.png")
        plt.show()

        return transformed, img_matches

    # Refactored helper methods
    def _create_base_image(self, image, sigma, initial_blur):
        """
        Create the initial base image by upsampling and blurring
        """
        # Upscale the image by 2x
        upscaled = cv2.resize(image, None, fx=2, fy=2, interpolation=cv2.INTER_LINEAR)

        # Calculate required blur amount (sigma difference)
        effective_sigma = np.sqrt(max((sigma**2) - ((2 * initial_blur) ** 2), 0.01))

        # Apply Gaussian blur and return
        return cv2.GaussianBlur(
            upscaled, (0, 0), sigmaX=effective_sigma, sigmaY=effective_sigma
        )

    def _generate_base_image(self, image, sigma, assumed_blur):
        """Compatibility wrapper for _create_base_image"""
        return self._create_base_image(image, sigma, assumed_blur)

    def _estimate_octaves(self, image_shape):
        """
        Estimate the number of octaves based on image dimensions
        """
        return int(np.round(np.log(min(image_shape)) / np.log(2) - 1))

    def _compute_number_of_octaves(self, image_shape):
        """Compatibility wrapper for _estimate_octaves"""
        return self._estimate_octaves(image_shape)

    def _prepare_gaussian_kernels(self, base_sigma, intervals):
        """
        Calculate sigma values for Gaussian blurring at different scales
        """
        # Total images per octave (intervals + 3 images)
        total_images = intervals + 3

        # Scale factor between consecutive intervals
        k = 2 ** (1.0 / intervals)

        # Initialize sigma values array
        kernels = np.zeros(total_images)
        kernels[0] = base_sigma

        # Calculate sigma differences for each interval
        for idx in range(1, total_images):
            sigma_prev = kernels[0] * (k ** (idx - 1))
            sigma_total = k * sigma_prev
            # Calculate the incremental sigma needed
            kernels[idx] = np.sqrt(sigma_total**2 - sigma_prev**2)

        return kernels

    def _generate_gaussian_kernels(self, sigma, num_intervals):
        """Compatibility wrapper for _prepare_gaussian_kernels"""
        return self._prepare_gaussian_kernels(sigma, num_intervals)

    def _build_gaussian_pyramid(self, base_image, num_octaves, gaussian_kernels):
        """
        Build the Gaussian pyramid by applying blur and downsampling
        """
        # Initialize pyramid array
        pyramid = []
        current_image = base_image

        # For each octave
        for octave in range(num_octaves):
            # Initialize images for this octave
            octave_images = [current_image]  # First image is from previous octave

            # Apply Gaussian blur with increasing sigma
            for kernel in gaussian_kernels[1:]:
                # Apply blur
                blurred = cv2.GaussianBlur(
                    current_image, (0, 0), sigmaX=kernel, sigmaY=kernel
                )
                octave_images.append(blurred)

            # Add octave to pyramid
            pyramid.append(octave_images)

            # Prepare base image for next octave (downsample)
            current_image = cv2.resize(
                octave_images[-3],  # Use image at index len-3
                (octave_images[-3].shape[1] // 2, octave_images[-3].shape[0] // 2),
                interpolation=cv2.INTER_NEAREST,
            )

        return np.array(pyramid, dtype=object)

    def _generate_gaussian_images(self, image, num_octaves, gaussian_kernels):
        """Compatibility wrapper for _build_gaussian_pyramid"""
        return self._build_gaussian_pyramid(image, num_octaves, gaussian_kernels)

    def _compute_difference_of_gaussians(self, gaussian_pyramid):
        """
        Compute Difference of Gaussians (DoG) from the Gaussian pyramid
        """
        # Initialize DoG pyramid
        dog_pyramid = []

        # For each octave in the Gaussian pyramid
        for octave_images in gaussian_pyramid:
            # Compute differences between adjacent Gaussian images
            octave_diffs = []
            for i in range(len(octave_images) - 1):
                # Subtract adjacent images
                diff = cv2.subtract(octave_images[i + 1], octave_images[i])
                octave_diffs.append(diff)

            # Add differences for this octave to pyramid
            dog_pyramid.append(octave_diffs)

        return np.array(dog_pyramid, dtype=object)

    def _generate_dog_images(self, gaussian_images):
        """Compatibility wrapper for _compute_difference_of_gaussians"""
        return self._compute_difference_of_gaussians(gaussian_images)

    def _is_extremum(self, prev_layer, current_layer, next_layer, threshold):
        """
        Check if center pixel is extremum (maximum or minimum) compared to its 26 neighbors
        """
        # Get center pixel value
        center_val = current_layer[1, 1]

        # Skip low contrast points
        if abs(center_val) <= threshold:
            return False

        # Check if maximum
        if center_val > 0:
            # Compare with all neighbors in 3x3x3 cube
            return (
                np.all(center_val >= prev_layer)
                and np.all(center_val >= next_layer)
                and np.all(center_val >= current_layer[0, :])
                and np.all(center_val >= current_layer[2, :])
                and center_val >= current_layer[1, 0]
                and center_val >= current_layer[1, 2]
            )

        # Check if minimum
        else:
            # Compare with all neighbors in 3x3x3 cube
            return (
                np.all(center_val <= prev_layer)
                and np.all(center_val <= next_layer)
                and np.all(center_val <= current_layer[0, :])
                and np.all(center_val <= current_layer[2, :])
                and center_val <= current_layer[1, 0]
                and center_val <= current_layer[1, 2]
            )

    def _is_pixel_an_extremum(
        self, prev_subimage, current_subimage, next_subimage, threshold
    ):
        """Compatibility wrapper for _is_extremum"""
        return self._is_extremum(
            prev_subimage, current_subimage, next_subimage, threshold
        )

    def _calculate_gradient(self, pixel_cube):
        """
        Calculate the gradient at center pixel of 3x3x3 cube
        """
        # Calculate partial derivatives
        dx = 0.5 * (pixel_cube[1, 1, 2] - pixel_cube[1, 1, 0])
        dy = 0.5 * (pixel_cube[1, 2, 1] - pixel_cube[1, 0, 1])
        ds = 0.5 * (pixel_cube[2, 1, 1] - pixel_cube[0, 1, 1])

        return np.array([dx, dy, ds])

    def _compute_gradient_at_center_pixel(self, pixel_array):
        """Compatibility wrapper for _calculate_gradient"""
        return self._calculate_gradient(pixel_array)

    def _calculate_hessian(self, pixel_cube):
        """
        Calculate the Hessian matrix at center pixel of 3x3x3 cube
        """
        # Get center value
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

        # Construct Hessian matrix
        return np.array([[dxx, dxy, dxs], [dxy, dyy, dys], [dxs, dys, dss]])

    def _compute_hessian_at_center_pixel(self, pixel_array):
        """Compatibility wrapper for _calculate_hessian"""
        return self._calculate_hessian(pixel_array)

    def _refine_extremum_location(
        self,
        i,
        j,
        image_idx,
        octave_idx,
        num_intervals,
        dog_images,
        sigma,
        contrast_threshold,
        border_width,
        max_attempts=5,
        eigval_ratio=10,
    ):
        """
        Refine the location of an extremum using quadratic interpolation
        """
        # Initialize flags
        outside_img = False
        img_shape = dog_images[0].shape

        # Attempt to refine the extremum location
        for attempt in range(max_attempts):
            # Get adjacent DoG images
            prev_img, curr_img, next_img = dog_images[image_idx - 1 : image_idx + 2]

            # Extract 3x3x3 region around point
            cube = (
                np.stack(
                    [
                        prev_img[i - 1 : i + 2, j - 1 : j + 2],
                        curr_img[i - 1 : i + 2, j - 1 : j + 2],
                        next_img[i - 1 : i + 2, j - 1 : j + 2],
                    ]
                ).astype("float32")
                / 255.0
            )

            # Calculate gradient and Hessian
            grad = self._calculate_gradient(cube)
            hess = self._calculate_hessian(cube)

            # Solve for refinement offset
            try:
                offset = -np.linalg.lstsq(hess, grad, rcond=None)[0]
            except np.linalg.LinAlgError:
                return None

            # If offset is small, we've converged
            if all(abs(o) < 0.5 for o in offset):
                break

            # Update coordinates with integer offsets
            j += int(round(offset[0]))
            i += int(round(offset[1]))
            image_idx += int(round(offset[2]))

            # Check if updated position is within bounds
            if (
                i < border_width
                or i >= img_shape[0] - border_width
                or j < border_width
                or j >= img_shape[1] - border_width
                or image_idx < 1
                or image_idx > len(dog_images) - 2
            ):
                outside_img = True
                break

        # Return None if outside image or didn't converge
        if outside_img or attempt >= max_attempts - 1:
            return None

        # Calculate function value at refined extremum
        extremum_value = cube[1, 1, 1] + 0.5 * np.dot(grad, offset)

        # Check contrast threshold
        if abs(extremum_value) * num_intervals < contrast_threshold:
            return None

        # Check edge response using Hessian
        hessian_xy = hess[:2, :2]
        trace = np.trace(hessian_xy)
        det = np.linalg.det(hessian_xy)

        # Reject edges (based on ratio of eigenvalues)
        if det <= 0 or (trace**2) * eigval_ratio >= ((eigval_ratio + 1) ** 2) * det:
            return None

        # Create keypoint
        kp = cv2.KeyPoint()
        kp.pt = ((j + offset[0]) * (2**octave_idx), (i + offset[1]) * (2**octave_idx))
        kp.octave = (
            octave_idx
            + image_idx * (2**8)
            + int(round((offset[2] + 0.5) * 255)) * (2**16)
        )
        kp.size = (
            sigma
            * (2 ** ((image_idx + offset[2]) / num_intervals))
            * (2 ** (octave_idx + 1))
        )
        kp.response = abs(extremum_value)

        return kp, image_idx

    def _localize_extremum_via_quadratic_fit(
        self,
        i,
        j,
        image_index,
        octave_index,
        num_intervals,
        dog_images_in_octave,
        sigma,
        contrast_threshold,
        image_border_width,
        eigenvalue_ratio=10,
        num_attempts_until_convergence=5,
    ):
        """Compatibility wrapper for _refine_extremum_location"""
        return self._refine_extremum_location(
            i,
            j,
            image_index,
            octave_index,
            num_intervals,
            dog_images_in_octave,
            sigma,
            contrast_threshold,
            image_border_width,
            num_attempts_until_convergence,
            eigenvalue_ratio,
        )

    def _calculate_keypoint_orientations(
        self,
        keypoint,
        octave_idx,
        gaussian_image,
        radius_factor=4,
        num_bins=36,
        peak_ratio=0.8,
        scale_factor=1.5,
    ):
        """
        Calculate the orientations for a keypoint based on gradient histogram
        """
        # Get image shape
        img_height, img_width = gaussian_image.shape

        # Calculate scale parameters
        scale = scale_factor * keypoint.size / (2 ** (octave_idx + 1))
        radius = int(round(radius_factor * scale))
        weight_factor = -0.5 / (scale**2)

        # Initialize histograms
        raw_histogram = np.zeros(num_bins)
        smooth_histogram = np.zeros(num_bins)

        # Get keypoint location at this octave
        kp_y = int(round(keypoint.pt[1] / (2**octave_idx)))
        kp_x = int(round(keypoint.pt[0] / (2**octave_idx)))

        # For each pixel in circular region
        for dy in range(-radius, radius + 1):
            y = kp_y + dy

            if 0 < y < img_height - 1:
                for dx in range(-radius, radius + 1):
                    x = kp_x + dx

                    if 0 < x < img_width - 1:
                        # Calculate gradient - FIXED: proper gradient direction
                        dx_val = (
                            gaussian_image[y, min(x + 1, img_width - 1)]
                            - gaussian_image[y, max(x - 1, 0)]
                        )
                        # FIXED: Gradient direction now matches reference implementation
                        dy_val = (
                            gaussian_image[min(y + 1, img_height - 1), x]
                            - gaussian_image[max(y - 1, 0), x]
                        )

                        # Compute magnitude and orientation
                        magnitude = np.sqrt(dx_val**2 + dy_val**2)
                        orientation = (
                            np.rad2deg(np.arctan2(dy_val, dx_val)) % 360
                        )  # Keep between 0-360

                        # Apply gaussian weighting
                        weight = np.exp(weight_factor * (dx**2 + dy**2))

                        # Add to histogram - properly distribute values
                        bin_idx = int(round(orientation * num_bins / 360.0)) % num_bins
                        raw_histogram[bin_idx] += weight * magnitude

        # Smooth histogram - implementing a better smoothing approach that better matches the paper
        for bin_idx in range(num_bins):
            smooth_histogram[bin_idx] = (
                6 * raw_histogram[bin_idx]
                + 4
                * (
                    raw_histogram[(bin_idx - 1) % num_bins]
                    + raw_histogram[(bin_idx + 1) % num_bins]
                )
                + raw_histogram[(bin_idx - 2) % num_bins]
                + raw_histogram[(bin_idx + 2) % num_bins]
            ) / 16.0

        # Find histogram peaks
        max_val = np.max(smooth_histogram)
        oriented_keypoints = []

        # Detect peaks in the histogram (local maxima)
        for bin_idx in range(num_bins):
            # Get nearby bins, handling wrap-around
            prev_bin = (bin_idx - 1) % num_bins
            next_bin = (bin_idx + 1) % num_bins

            # Check if it's a local maximum
            if (
                smooth_histogram[bin_idx] > smooth_histogram[prev_bin]
                and smooth_histogram[bin_idx] > smooth_histogram[next_bin]
                and smooth_histogram[bin_idx] >= peak_ratio * max_val
            ):
                # Implement parabolic interpolation for more precise peak location
                left_val = smooth_histogram[prev_bin]
                center_val = smooth_histogram[bin_idx]
                right_val = smooth_histogram[next_bin]

                # Interpolate peak location using parabolic fit (similar to reference implementation)
                bin_offset = (
                    0.5
                    * (left_val - right_val)
                    / (left_val - 2 * center_val + right_val)
                )

                # Calculate interpolated orientation
                orientation = (bin_idx + bin_offset) * 360.0 / num_bins
                if abs(orientation - 360.0) < self.float_tolerance:
                    orientation = 0

                # Create new keypoint with orientation
                new_keypoint = cv2.KeyPoint(
                    keypoint.pt[0],
                    keypoint.pt[1],
                    keypoint.size,
                    orientation,
                    keypoint.response,
                    keypoint.octave,
                )
                oriented_keypoints.append(new_keypoint)

        return oriented_keypoints

    def _generate_descriptors(
        self,
        keypoints,
        gaussian_images,
        window_width=4,
        num_bins=8,
        scale_multiplier=3,
        descriptor_max_value=0.2,
    ):
        """
        Generate feature descriptors for keypoints - FIXED
        """
        descriptors = []

        for keypoint in keypoints:
            # Extract octave, layer and scale
            octave, layer, scale = self._extract_keypoint_info(keypoint)

            # Get corresponding Gaussian image
            gaussian_image = gaussian_images[octave + 1][layer]
            num_rows, num_cols = gaussian_image.shape

            # Get keypoint angle for rotation invariance - in radians
            angle_radians = np.deg2rad(360.0 - keypoint.angle)
            cos_angle = np.cos(angle_radians)
            sin_angle = np.sin(angle_radians)

            # Scale for sampling window
            radius = scale_multiplier * 0.5 * scale * keypoint.size

            # Half width of the window
            hist_width = int(round(radius * np.sqrt(2) * (window_width + 1) * 0.5))
            hist_width = min(hist_width, int(min(num_rows, num_cols) * 0.5))

            # Get point coordinates
            row, col = int(round(keypoint.pt[1])), int(round(keypoint.pt[0]))

            # Function to compute gradient for a valid pixel
            def compute_gradient(row, col):
                # Check boundary conditions
                if row <= 0 or row >= num_rows - 1 or col <= 0 or col >= num_cols - 1:
                    return 0, 0, 0

                # Compute x and y gradients - FIXED DIRECTION
                dx = (
                    gaussian_image[row, min(col + 1, num_cols - 1)]
                    - gaussian_image[row, max(col - 1, 0)]
                )
                dy = (
                    gaussian_image[min(row + 1, num_rows - 1), col]
                    - gaussian_image[max(row - 1, 0), col]
                )

                # Compute gradient magnitude and orientation
                gradient_magnitude = np.sqrt(dx * dx + dy * dy)
                gradient_orientation = np.rad2deg(np.arctan2(dy, dx)) % 360

                return gradient_magnitude, gradient_orientation, 1

            # Initialize descriptor array
            descriptor_vector = np.zeros(
                (window_width * window_width * num_bins), dtype=np.float32
            )
            descriptor_idx = 0

            # Iterate through subregions
            for i in range(window_width):
                for j in range(window_width):
                    hist = np.zeros(num_bins, dtype=np.float32)

                    # Sample within this subregion
                    for m_row in range(-hist_width, hist_width + 1):
                        for m_col in range(-hist_width, hist_width + 1):
                            # Compute rotated position (relative to keypoint)
                            rot_row = m_col * sin_angle + m_row * cos_angle
                            rot_col = m_col * cos_angle - m_row * sin_angle

                            # Position in the descriptor space
                            row_bin = (rot_row / radius) + window_width / 2 - 0.5
                            col_bin = (rot_col / radius) + window_width / 2 - 0.5

                            # Check if the bin is in the current subregion
                            if (
                                row_bin >= i
                                and row_bin < i + 1
                                and col_bin >= j
                                and col_bin < j + 1
                            ):
                                # Compute actual image coordinates
                                img_row = int(round(row + m_row))
                                img_col = int(round(col + m_col))

                                magnitude, orientation, valid = compute_gradient(
                                    img_row, img_col
                                )

                                if valid:
                                    # Rotate the orientation relative to keypoint
                                    orientation = (orientation - keypoint.angle) % 360

                                    # Weighting by distance from center
                                    weight = np.exp(
                                        -(rot_row**2 + rot_col**2)
                                        / (2 * (0.5 * window_width * radius) ** 2)
                                    )

                                    # Compute orientation bin with interpolation
                                    ori_bin = orientation * num_bins / 360.0
                                    ori_bin_floor = int(np.floor(ori_bin))
                                    ori_fraction = ori_bin - ori_bin_floor

                                    # Add weighted votes to the histogram bins with interpolation
                                    for bin_idx, bin_weight in [
                                        (ori_bin_floor % num_bins, 1 - ori_fraction),
                                        ((ori_bin_floor + 1) % num_bins, ori_fraction),
                                    ]:
                                        hist[bin_idx] += magnitude * weight * bin_weight

                    # Add histogram to descriptor
                    descriptor_vector[descriptor_idx : descriptor_idx + num_bins] = hist
                    descriptor_idx += num_bins

            # Normalize descriptor - FIXED: two-step normalization process
            # First normalization
            norm = max(np.linalg.norm(descriptor_vector), self.float_tolerance)
            descriptor_vector /= norm

            # Threshold to reduce influence of high gradient magnitudes
            descriptor_vector[descriptor_vector > descriptor_max_value] = (
                descriptor_max_value
            )

            # Second normalization (after thresholding)
            norm = max(np.linalg.norm(descriptor_vector), self.float_tolerance)
            descriptor_vector /= norm

            # Convert to uint8 format (as in the original SIFT paper)
            descriptor_vector = np.clip(descriptor_vector * 255, 0, 255).astype(
                np.uint8
            )

            descriptors.append(descriptor_vector)

        return np.array(descriptors)

    def verify_invariance(self, img, transform_type="translation", params=None):
        """
        Verify the invariance of SIFT by applying transformation and matching keypoints
        FIXED: Improved rotation handling
        """
        # Default transformation parameters if not provided
        if params is None:
            transform_params = {
                "translation": (50, 50),  # (dx, dy) offset
                "rotation": 45,  # degrees
                "scale": 1.5,  # scale factor
            }
            params = transform_params.get(transform_type)

        # Apply the selected transformation
        height, width = img.shape[:2]

        if transform_type == "translation":
            # Apply translation transform
            dx, dy = params
            transform_matrix = np.float32([[1, 0, dx], [0, 1, dy]])
            transformed = cv2.warpAffine(img, transform_matrix, (width, height))
            transform_description = f"Translation ({dx}, {dy})"

        elif transform_type == "rotation":
            # IMPROVED: Apply rotation transform with proper padding
            angle = params
            center = (width // 2, height // 2)

            # Create a larger canvas to avoid clipping after rotation
            diagonal = int(np.sqrt(width**2 + height**2))
            padding_x = (diagonal - width) // 2
            padding_y = (diagonal - height) // 2

            # Create padded image
            padded = cv2.copyMakeBorder(
                img,
                padding_y,
                padding_y,
                padding_x,
                padding_x,
                cv2.BORDER_CONSTANT,
                value=0,
            )

            # Rotate the padded image
            padded_center = (padded.shape[1] // 2, padded.shape[0] // 2)
            rot_matrix = cv2.getRotationMatrix2D(padded_center, angle, 1.0)
            rotated_padded = cv2.warpAffine(
                padded, rot_matrix, (padded.shape[1], padded.shape[0])
            )

            # Crop back to original size
            start_y = padded.shape[0] // 2 - height // 2
            start_x = padded.shape[1] // 2 - width // 2
            transformed = rotated_padded[
                start_y : start_y + height, start_x : start_x + width
            ]
            transform_description = f"Rotation {angle}°"

        elif transform_type == "scale":
            # Apply scaling transform
            scale = params
            transformed = cv2.resize(
                img, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR
            )

            # Adjust image size to match original
            if scale > 1:
                # Need to crop
                h_new, w_new = transformed.shape[:2]
                start_h = (h_new - height) // 2
                start_w = (w_new - width) // 2
                transformed = transformed[
                    start_h : start_h + height, start_w : start_w + width
                ]
            else:
                # Need to pad
                h_new, w_new = transformed.shape[:2]
                pad_h = (height - h_new) // 2
                pad_w = (width - w_new) // 2
                transformed = cv2.copyMakeBorder(
                    transformed,
                    pad_h,
                    pad_h,
                    pad_w,
                    pad_w,
                    cv2.BORDER_CONSTANT,
                    value=0,
                )
            transform_description = f"Scale {scale}x"

        else:
            raise ValueError(
                "Transformation must be 'translation', 'rotation', or 'scale'"
            )

        # Match original and transformed images
        kp1, des1 = self.out(img)
        kp2, des2 = self.out(transformed)

        # Improved matching with ratio test (Lowe's ratio test)
        bf = cv2.BFMatcher()
        matches = bf.knnMatch(des1, des2, k=2)

        # Apply ratio test
        good_matches = []
        for m, n in matches:
            if m.distance < 0.75 * n.distance:
                good_matches.append(m)

        # Draw matches
        img_matches = cv2.drawMatches(
            img,
            kp1,
            transformed,
            kp2,
            good_matches,
            None,
            flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
        )

        # Create visualization with specific title
        plt.figure(figsize=(12, 8))
        plt.imshow(cv2.cvtColor(img_matches, cv2.COLOR_BGR2RGB))
        plt.title(
            f"SIFT Invariance to {transform_description} ({len(good_matches)} matches)"
        )
        plt.axis("off")
        plt.tight_layout()
        plt.savefig(f"sift_{transform_type}_invariance.png")
        plt.show()

        # Return match percentage for analysis
        match_percentage = len(good_matches) / min(len(kp1), len(kp2)) * 100
        print(f"Match percentage: {match_percentage:.2f}%")

        return transformed, img_matches, match_percentage

    def _compute_keypoints_with_orientations(
        self,
        keypoint,
        octave_index,
        gaussian_image,
        radius_factor=4,
        num_bins=48,
        peak_ratio=0.8,
        scale_factor=1.5,
    ):
        """Compatibility wrapper for _calculate_keypoint_orientations"""
        return self._calculate_keypoint_orientations(
            keypoint,
            octave_index,
            gaussian_image,
            radius_factor,
            num_bins,
            peak_ratio,
            scale_factor,
        )

    def _compare_keypoints(self, keypoint1, keypoint2):
        """
        Compare keypoints for sorting
        """
        # Compare x coordinates
        if keypoint1.pt[0] != keypoint2.pt[0]:
            return keypoint1.pt[0] - keypoint2.pt[0]

        # Compare y coordinates
        if keypoint1.pt[1] != keypoint2.pt[1]:
            return keypoint1.pt[1] - keypoint2.pt[1]

        # Compare size (larger first)
        if keypoint1.size != keypoint2.size:
            return keypoint2.size - keypoint1.size

        # Compare angle
        if keypoint1.angle != keypoint2.angle:
            return keypoint1.angle - keypoint2.angle

        # Compare response (larger first)
        if keypoint1.response != keypoint2.response:
            return keypoint2.response - keypoint1.response

        # Compare octave (larger first)
        if keypoint1.octave != keypoint2.octave:
            return keypoint2.octave - keypoint1.octave

        # Equal
        return 0

    def _remove_duplicate_keypoints(self, keypoints):
        """
        Sort keypoints and remove duplicates
        """
        # Handle empty or single keypoint case
        if len(keypoints) < 2:
            return keypoints

        # Sort keypoints
        sorted_kps = sorted(keypoints, key=cmp_to_key(self._compare_keypoints))

        # Initialize with first keypoint
        unique_kps = [sorted_kps[0]]

        # Filter duplicates
        for kp in sorted_kps[1:]:
            last_unique = unique_kps[-1]

            # Compare keypoint properties
            if (
                last_unique.pt[0] != kp.pt[0]
                or last_unique.pt[1] != kp.pt[1]
                or last_unique.size != kp.size
                or last_unique.angle != kp.angle
            ):
                # Not a duplicate, add to list
                unique_kps.append(kp)

        return unique_kps

    def _convert_keypoints_to_input_image_size(self, keypoints):
        """
        Convert keypoint coordinates back to input image size
        """
        converted = []

        for kp in keypoints:
            # Scale down coordinates and size
            kp.pt = (kp.pt[0] * 0.5, kp.pt[1] * 0.5)
            kp.size *= 0.5

            # Adjust octave information
            kp.octave = (kp.octave & ~255) | ((kp.octave - 1) & 255)

            converted.append(kp)

        return converted

    def _extract_keypoint_info(self, keypoint):
        """
        Extract octave, layer and scale from keypoint
        """
        # Extract octave and layer information
        octave = keypoint.octave & 255
        layer = (keypoint.octave >> 8) & 255

        # Handle negative octaves
        if octave >= 128:
            octave = octave | -128

        # Calculate scale
        scale = 1.0 / (1 << octave) if octave >= 0 else float(1 << -octave)

        return octave, layer, scale

    def _unpack_octave(self, keypoint):
        """Compatibility wrapper for _extract_keypoint_info"""
        return self._extract_keypoint_info(keypoint)

    def _find_scale_space_extrema(
        self,
        gaussian_images,
        dog_images,
        num_intervals,
        sigma,
        image_border_width,
        contrast_threshold=0.04,
    ):
        """
        Find keypoints by detecting extrema in scale-space
        """
        # Calculate contrast threshold in image value range
        threshold = np.floor(0.5 * contrast_threshold / num_intervals * 255)
        keypoints = []

        # For each octave
        for octave_idx, dog_octave in enumerate(dog_images):
            # For each scale level (excluding first and last)
            for img_idx in range(1, len(dog_octave) - 1):
                # Get images for adjacent scales
                prev_img = dog_octave[img_idx - 1]
                curr_img = dog_octave[img_idx]
                next_img = dog_octave[img_idx + 1]

                # Scan each pixel (excluding borders)
                for i in range(
                    image_border_width, curr_img.shape[0] - image_border_width
                ):
                    for j in range(
                        image_border_width, curr_img.shape[1] - image_border_width
                    ):
                        # Check if pixel is an extremum
                        if self._is_extremum(
                            prev_img[i - 1 : i + 2, j - 1 : j + 2],
                            curr_img[i - 1 : i + 2, j - 1 : j + 2],
                            next_img[i - 1 : i + 2, j - 1 : j + 2],
                            threshold,
                        ):
                            # Refine extremum location
                            refined = self._refine_extremum_location(
                                i,
                                j,
                                img_idx,
                                octave_idx,
                                num_intervals,
                                dog_octave,
                                sigma,
                                contrast_threshold,
                                image_border_width,
                            )

                            if refined is not None:
                                # Unpack refined keypoint and image index
                                keypoint, refined_img_idx = refined

                                # Compute orientations
                                keypoints_with_orientations = (
                                    self._calculate_keypoint_orientations(
                                        keypoint,
                                        octave_idx,
                                        gaussian_images[octave_idx][refined_img_idx],
                                    )
                                )

                                # Add all orientations
                                keypoints.extend(keypoints_with_orientations)

        return keypoints

    def _generate_descriptors(
        self,
        keypoints,
        gaussian_images,
        window_width=4,
        num_bins=8,
        scale_multiplier=3,
        descriptor_max_value=0.2,
    ):
        """
        Generate feature descriptors for keypoints
        """
        descriptors = []

        for keypoint in keypoints:
            # Extract octave, layer and scale
            octave, layer, scale = self._extract_keypoint_info(keypoint)

            # Get corresponding Gaussian image
            gaussian_image = gaussian_images[octave + 1][layer]
            num_rows, num_cols = gaussian_image.shape

            # Convert keypoint to image coordinates
            point = np.round(scale * np.array(keypoint.pt)).astype(int)

            # Setup descriptor parameters
            angle_per_bin = 360.0 / num_bins
            orientation_rad = np.deg2rad(360.0 - keypoint.angle)
            cos_angle = np.cos(orientation_rad)
            sin_angle = np.sin(orientation_rad)

            # Window size and weight factor
            weight_factor = -0.5 / ((0.5 * window_width) ** 2)

            # Lists to store sampled values
            row_bin_list = []
            col_bin_list = []
            magnitude_list = []
            orientation_bin_list = []

            # Create histogram tensor
            hist_tensor = np.zeros((window_width + 2, window_width + 2, num_bins))

            # Set sampling window size
            hist_width = scale_multiplier * 0.5 * scale * keypoint.size
            half_width = int(round(hist_width * np.sqrt(2) * (window_width + 1) * 0.5))
            half_width = min(half_width, int(np.sqrt(num_rows**2 + num_cols**2)))

            # Sample pixels in window
            for row in range(-half_width, half_width + 1):
                for col in range(-half_width, half_width + 1):
                    # Rotate coordinates
                    row_rot = col * sin_angle + row * cos_angle
                    col_rot = col * cos_angle - row * sin_angle

                    # Map to descriptor bins
                    row_bin = row_rot / hist_width + 0.5 * window_width - 0.5
                    col_bin = col_rot / hist_width + 0.5 * window_width - 0.5

                    # Check if bin is within bounds
                    if -1 < row_bin < window_width and -1 < col_bin < window_width:
                        # Get pixel coordinates
                        img_row = int(round(point[1] + row))
                        img_col = int(round(point[0] + col))

                        # Check if pixel is within image
                        if 0 < img_row < num_rows - 1 and 0 < img_col < num_cols - 1:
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
                            gradient_orientation = np.rad2deg(np.arctan2(dy, dx)) % 360

                            # Apply gaussian weight
                            weight = np.exp(
                                weight_factor
                                * (
                                    (row_rot / hist_width) ** 2
                                    + (col_rot / hist_width) ** 2
                                )
                            )

                            # Add to sample lists
                            row_bin_list.append(row_bin)
                            col_bin_list.append(col_bin)
                            magnitude_list.append(weight * gradient_magnitude)
                            orientation_bin_list.append(
                                (gradient_orientation - keypoint.angle)
                                * num_bins
                                / 360.0
                            )

            # Build histogram using trilinear interpolation
            for row_bin, col_bin, magnitude, orientation_bin in zip(
                row_bin_list, col_bin_list, magnitude_list, orientation_bin_list
            ):
                # Get bin indices
                row_bin_floor, col_bin_floor, orientation_bin_floor = np.floor(
                    [row_bin, col_bin, orientation_bin]
                ).astype(int)

                # Handle orientation bin wrapping
                orientation_bin_floor %= num_bins

                # Calculate interpolation weights
                row_frac = row_bin - row_bin_floor
                col_frac = col_bin - col_bin_floor
                orientation_frac = orientation_bin - orientation_bin_floor

                # For each combination of bins
                for r_idx in range(2):
                    row_idx = row_bin_floor + r_idx
                    row_weight = magnitude * (1 - row_frac if r_idx == 0 else row_frac)

                    for c_idx in range(2):
                        col_idx = col_bin_floor + c_idx
                        cell_weight = row_weight * (
                            1 - col_frac if c_idx == 0 else col_frac
                        )

                        for o_idx in range(2):
                            orientation_idx = (orientation_bin_floor + o_idx) % num_bins
                            bin_weight = cell_weight * (
                                1 - orientation_frac if o_idx == 0 else orientation_frac
                            )

                            # Update histogram bin
                            hist_tensor[row_idx + 1, col_idx + 1, orientation_idx] += (
                                bin_weight
                            )

            # Extract descriptor vector (excludes padding)
            descriptor_vector = hist_tensor[1:-1, 1:-1, :].flatten()

            # Apply threshold to reduce impact of large gradients
            threshold = np.linalg.norm(descriptor_vector) * descriptor_max_value
            descriptor_vector[descriptor_vector > threshold] = threshold

            # Normalize descriptor
            norm = max(np.linalg.norm(descriptor_vector), self.float_tolerance)
            descriptor_vector /= norm

            # Convert to uint8 range
            descriptor_vector = np.round(512 * descriptor_vector)
            descriptor_vector = np.clip(descriptor_vector, 0, 255)

            descriptors.append(descriptor_vector)

        return np.array(descriptors, dtype="float32")


if __name__ == "__main__":
    img_path = "school_gate.jpeg"
    img = cv2.imread(img_path)

    # Initialize SIFT
    sift = SIFT(sigma=1.6, num_intervals=3, assumed_blur=0.5, image_border_width=5)

    # Visualize keypoints
    print("Visualizing SIFT keypoints...")
    sift.vis(img)

    # Demonstrate translation invariance
    print("Testing translation invariance...")
    # sift.verify_invariance(img, "translation", params=(50, 30))

    # Demonstrate rotation invariance
    print("Testing rotation invariance...")
    sift.verify_invariance(img, "rotation", params=45)

    # Demonstrate scale invariance
    print("Testing scale invariance...")
    # sift.verify_invariance(img, "scale", params=1.5)

    print("SIFT demo completed! Check the saved images.")
