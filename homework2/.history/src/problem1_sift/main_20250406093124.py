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
            cv2.circle(img_with_keypoints, (x, y), 2, (0, 255, 0), -1)

            # Draw line indicating orientation
            end_x = int(x + size * np.cos(np.deg2rad(angle)))
            end_y = int(y + size * np.sin(np.deg2rad(angle)))
            cv2.line(img_with_keypoints, (x, y), (end_x, end_y), (0, 255, 0), 1)

            # Draw circle indicating scale
            cv2.circle(img_with_keypoints, (x, y), size, (0, 255, 0), 1)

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

    def verify_invariance(self, img, transformation_type="translation", params=None):
        """
        Verify the invariance of SIFT by applying transformation and matching keypoints
        :param img: float/int array, shape: (height, width, channel)
        :param transformation_type: str, type of transformation to apply ('translation', 'rotation', 'scale')
        :param params: parameters for the transformation
        :return transformed image and visualization of matches
        """
        if params is None:
            # Default parameters
            if transformation_type == "translation":
                params = (50, 50)  # x, y translation
            elif transformation_type == "rotation":
                params = 45  # degrees
            elif transformation_type == "scale":
                params = 1.5  # scale factor

        # Apply transformation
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
            # Crop or pad to make same size as original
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

        # Match keypoints between original and transformed image
        img_matches, good_matches = self.match(img, transformed_img)

        # Add title specific to transformation
        plt.figure(figsize=(12, 8))
        plt.imshow(cv2.cvtColor(img_matches, cv2.COLOR_BGR2RGB))
        plt.title(f"SIFT Invariance to {transform_desc} ({len(good_matches)} matches)")
        plt.axis("off")
        plt.tight_layout()
        plt.savefig(f"sift_{transformation_type}_invariance.png")
        plt.show()

        return transformed_img, img_matches

    # Helper methods for SIFT implementation
    def _generate_base_image(self, image, sigma, assumed_blur):
        """
        Generate base image from input image by upsampling by 2 in both directions and blurring
        """
        # Upsample the image by 2
        image = cv2.resize(image, (0, 0), fx=2, fy=2, interpolation=cv2.INTER_LINEAR)

        # Calculate sigma difference for blurring
        sigma_diff = np.sqrt(max((sigma**2) - ((2 * assumed_blur) ** 2), 0.01))

        # Apply Gaussian blur
        return cv2.GaussianBlur(image, (0, 0), sigmaX=sigma_diff, sigmaY=sigma_diff)

    def _compute_number_of_octaves(self, image_shape):
        """
        Compute number of octaves in image pyramid as function of base image shape
        """
        return int(round(np.log(min(image_shape)) / np.log(2) - 1))

    def _generate_gaussian_kernels(self, sigma, num_intervals):
        """
        Generate list of gaussian kernels at which to blur the input image
        """
        num_images_per_octave = num_intervals + 3
        k = 2 ** (1.0 / num_intervals)

        # Create array of sigma values
        gaussian_kernels = np.zeros(num_images_per_octave)
        gaussian_kernels[0] = sigma

        # Calculate sigma values for different intervals
        for image_index in range(1, num_images_per_octave):
            sigma_previous = (k ** (image_index - 1)) * sigma
            sigma_total = k * sigma_previous
            gaussian_kernels[image_index] = np.sqrt(sigma_total**2 - sigma_previous**2)

        return gaussian_kernels

    def _generate_gaussian_images(self, image, num_octaves, gaussian_kernels):
        """
        Generate scale-space pyramid of Gaussian images
        """
        gaussian_images = []

        for octave_index in range(num_octaves):
            gaussian_images_in_octave = []
            gaussian_images_in_octave.append(
                image
            )  # First image in octave already has the correct blur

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
                (int(octave_base.shape[1] / 2), int(octave_base.shape[0] / 2)),
                interpolation=cv2.INTER_NEAREST,
            )

        return np.array(gaussian_images, dtype=object)

    def _generate_dog_images(self, gaussian_images):
        """
        Generate Difference-of-Gaussians image pyramid
        """
        dog_images = []

        for gaussian_images_in_octave in gaussian_images:
            dog_images_in_octave = []

            # Compute DoG images for one octave
            for i in range(len(gaussian_images_in_octave) - 1):
                dog_images_in_octave.append(
                    cv2.subtract(
                        gaussian_images_in_octave[i + 1], gaussian_images_in_octave[i]
                    )
                )

            dog_images.append(dog_images_in_octave)

        return np.array(dog_images, dtype=object)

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
        Find pixel positions of all scale-space extrema in the image pyramid
        """
        threshold = np.floor(0.5 * contrast_threshold / num_intervals * 255)
        keypoints = []

        # For each octave
        for octave_index, dog_images_in_octave in enumerate(dog_images):
            # For each image in the octave (excluding first and last)
            for image_index in range(1, len(dog_images_in_octave) - 1):
                # Get current image and neighbors
                current_image = dog_images_in_octave[image_index]
                prev_image = dog_images_in_octave[image_index - 1]
                next_image = dog_images_in_octave[image_index + 1]

                # For each pixel (excluding borders)
                for i in range(
                    image_border_width, current_image.shape[0] - image_border_width
                ):
                    for j in range(
                        image_border_width, current_image.shape[1] - image_border_width
                    ):
                        # Check if pixel is extremum
                        if self._is_pixel_an_extremum(
                            prev_image[i - 1 : i + 2, j - 1 : j + 2],
                            current_image[i - 1 : i + 2, j - 1 : j + 2],
                            next_image[i - 1 : i + 2, j - 1 : j + 2],
                            threshold,
                        ):
                            # Refine extremum
                            localization_result = (
                                self._localize_extremum_via_quadratic_fit(
                                    i,
                                    j,
                                    image_index,
                                    octave_index,
                                    num_intervals,
                                    dog_images_in_octave,
                                    sigma,
                                    contrast_threshold,
                                    image_border_width,
                                )
                            )

                            if localization_result is not None:
                                keypoint, localized_image_index = localization_result
                                # Compute orientations
                                keypoints_with_orientations = (
                                    self._compute_keypoints_with_orientations(
                                        keypoint,
                                        octave_index,
                                        gaussian_images[octave_index][
                                            localized_image_index
                                        ],
                                    )
                                )

                                # Add all keypoints with different orientations
                                for (
                                    keypoint_with_orientation
                                ) in keypoints_with_orientations:
                                    keypoints.append(keypoint_with_orientation)

        return keypoints

    def _is_pixel_an_extremum(
        self, prev_subimage, current_subimage, next_subimage, threshold
    ):
        """
        Check if pixel is maximum or minimum compared to its 26 neighbors
        """
        center_pixel_value = current_subimage[1, 1]
        if abs(center_pixel_value) <= threshold:
            return False

        if center_pixel_value > 0:
            # Check if maximum
            return (
                np.all(center_pixel_value >= prev_subimage)
                and np.all(center_pixel_value >= next_subimage)
                and np.all(center_pixel_value >= current_subimage[0, :])
                and np.all(center_pixel_value >= current_subimage[2, :])
                and center_pixel_value >= current_subimage[1, 0]
                and center_pixel_value >= current_subimage[1, 2]
            )
        else:
            # Check if minimum
            return (
                np.all(center_pixel_value <= prev_subimage)
                and np.all(center_pixel_value <= next_subimage)
                and np.all(center_pixel_value <= current_subimage[0, :])
                and np.all(center_pixel_value <= current_subimage[2, :])
                and center_pixel_value <= current_subimage[1, 0]
                and center_pixel_value <= current_subimage[1, 2]
            )

    def _compute_gradient_at_center_pixel(self, pixel_array):
        """
        Compute gradient at center pixel [1, 1, 1] of 3x3x3 array
        """
        dx = 0.5 * (pixel_array[1, 1, 2] - pixel_array[1, 1, 0])
        dy = 0.5 * (pixel_array[1, 2, 1] - pixel_array[1, 0, 1])
        ds = 0.5 * (pixel_array[2, 1, 1] - pixel_array[0, 1, 1])
        return np.array([dx, dy, ds])

    def _compute_hessian_at_center_pixel(self, pixel_array):
        """
        Compute Hessian at center pixel [1, 1, 1] of 3x3x3 array
        """
        center_pixel_value = pixel_array[1, 1, 1]
        dxx = pixel_array[1, 1, 2] - 2 * center_pixel_value + pixel_array[1, 1, 0]
        dyy = pixel_array[1, 2, 1] - 2 * center_pixel_value + pixel_array[1, 0, 1]
        dss = pixel_array[2, 1, 1] - 2 * center_pixel_value + pixel_array[0, 1, 1]

        dxy = 0.25 * (
            pixel_array[1, 2, 2]
            - pixel_array[1, 2, 0]
            - pixel_array[1, 0, 2]
            + pixel_array[1, 0, 0]
        )
        dxs = 0.25 * (
            pixel_array[2, 1, 2]
            - pixel_array[2, 1, 0]
            - pixel_array[0, 1, 2]
            + pixel_array[0, 1, 0]
        )
        dys = 0.25 * (
            pixel_array[2, 2, 1]
            - pixel_array[2, 0, 1]
            - pixel_array[0, 2, 1]
            + pixel_array[0, 0, 1]
        )

        return np.array([[dxx, dxy, dxs], [dxy, dyy, dys], [dxs, dys, dss]])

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
        """
        Refine pixel positions of scale-space extrema via quadratic fit
        """
        extremum_is_outside_image = False
        image_shape = dog_images_in_octave[0].shape

        for attempt_index in range(num_attempts_until_convergence):
            # Get the pixel cube
            first_image, second_image, third_image = dog_images_in_octave[
                image_index - 1 : image_index + 2
            ]
            pixel_cube = (
                np.stack(
                    [
                        first_image[i - 1 : i + 2, j - 1 : j + 2],
                        second_image[i - 1 : i + 2, j - 1 : j + 2],
                        third_image[i - 1 : i + 2, j - 1 : j + 2],
                    ]
                ).astype("float32")
                / 255.0
            )

            # Compute gradient and Hessian
            gradient = self._compute_gradient_at_center_pixel(pixel_cube)
            hessian = self._compute_hessian_at_center_pixel(pixel_cube)

            # Solve for extremum update
            try:
                extremum_update = -np.linalg.lstsq(hessian, gradient, rcond=None)[0]
            except np.linalg.LinAlgError:
                return None

            if (
                abs(extremum_update[0]) < 0.5
                and abs(extremum_update[1]) < 0.5
                and abs(extremum_update[2]) < 0.5
            ):
                break

            # Update pixel coordinates
            j += int(round(extremum_update[0]))
            i += int(round(extremum_update[1]))
            image_index += int(round(extremum_update[2]))

            # Check if updated coordinates are within image bounds
            if (
                i < image_border_width
                or i >= image_shape[0] - image_border_width
                or j < image_border_width
                or j >= image_shape[1] - image_border_width
                or image_index < 1
                or image_index > len(dog_images_in_octave) - 2
            ):
                extremum_is_outside_image = True
                break

        if (
            extremum_is_outside_image
            or attempt_index >= num_attempts_until_convergence - 1
        ):
            return None

        # Calculate function value at updated extremum
        function_value = pixel_cube[1, 1, 1] + 0.5 * np.dot(gradient, extremum_update)

        # Check contrast threshold
        if abs(function_value) * num_intervals >= contrast_threshold:
            # Check edge response
            xy_hessian = hessian[:2, :2]
            xy_hessian_trace = np.trace(xy_hessian)
            xy_hessian_det = np.linalg.det(xy_hessian)

            if (
                xy_hessian_det > 0
                and eigenvalue_ratio * (xy_hessian_trace**2)
                < ((eigenvalue_ratio + 1) ** 2) * xy_hessian_det
            ):
                # Create keypoint
                keypoint = cv2.KeyPoint()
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
                    sigma
                    * (2 ** ((image_index + extremum_update[2]) / float(num_intervals)))
                    * (2 ** (octave_index + 1))
                )
                keypoint.response = abs(function_value)

                return keypoint, image_index
        return None

    def _compute_keypoints_with_orientations(
        self,
        keypoint,
        octave_index,
        gaussian_image,
        radius_factor=3,
        num_bins=36,
        peak_ratio=0.8,
        scale_factor=1.5,
    ):
        """
        Compute orientations for each keypoint
        """
        keypoints_with_orientations = []
        image_shape = gaussian_image.shape

        # Scale factors
        scale = scale_factor * keypoint.size / float(2 ** (octave_index + 1))
        radius = int(round(radius_factor * scale))
        weight_factor = -0.5 / (scale**2)

        # Initialize histogram
        raw_histogram = np.zeros(num_bins)
        smooth_histogram = np.zeros(num_bins)

        # For each pixel in the circular region around keypoint
        for i in range(-radius, radius + 1):
            region_y = int(round(keypoint.pt[1] / float(2**octave_index))) + i
            if region_y > 0 and region_y < image_shape[0] - 1:
                for j in range(-radius, radius + 1):
                    region_x = int(round(keypoint.pt[0] / float(2**octave_index))) + j
                    if region_x > 0 and region_x < image_shape[1] - 1:
                        # Compute gradient
                        dx = (
                            gaussian_image[region_y, region_x + 1]
                            - gaussian_image[region_y, region_x - 1]
                        )
                        dy = (
                            gaussian_image[region_y - 1, region_x]
                            - gaussian_image[region_y + 1, region_x]
                        )

                        # Compute magnitude and orientation
                        gradient_magnitude = np.sqrt(dx * dx + dy * dy)
                        gradient_orientation = np.rad2deg(np.arctan2(dy, dx))

                        # Weight by distance from keypoint and magnitude
                        weight = np.exp(weight_factor * (i**2 + j**2))
                        histogram_index = (
                            int(round(gradient_orientation * num_bins / 360.0))
                            % num_bins
                        )
                        raw_histogram[histogram_index] += weight * gradient_magnitude

        # Smooth histogram
        for n in range(num_bins):
            smooth_histogram[n] = (
                6 * raw_histogram[n]
                + 4
                * (
                    raw_histogram[(n - 1) % num_bins]
                    + raw_histogram[(n + 1) % num_bins]
                )
                + raw_histogram[(n - 2) % num_bins]
                + raw_histogram[(n + 2) % num_bins]
            ) / 16.0

        # Find peaks
        orientation_max = np.max(smooth_histogram)
        orientation_peaks = np.where(
            np.logical_and(
                smooth_histogram > np.roll(smooth_histogram, 1),
                smooth_histogram > np.roll(smooth_histogram, -1),
            )
        )[0]

        # Create keypoint for each peak above threshold
        for peak_index in orientation_peaks:
            peak_value = smooth_histogram[peak_index]
            if peak_value >= peak_ratio * orientation_max:
                # Quadratic interpolation for accurate peak position
                left_value = smooth_histogram[(peak_index - 1) % num_bins]
                right_value = smooth_histogram[(peak_index + 1) % num_bins]
                interpolated_peak_index = (
                    peak_index
                    + 0.5
                    * (left_value - right_value)
                    / (left_value - 2 * peak_value + right_value)
                ) % num_bins

                # Convert to degrees
                orientation = 360.0 - interpolated_peak_index * 360.0 / num_bins
                if abs(orientation - 360.0) < self.float_tolerance:
                    orientation = 0

                # Create new keypoint with this orientation
                new_keypoint = cv2.KeyPoint(
                    keypoint.pt[0],
                    keypoint.pt[1],
                    keypoint.size,
                    orientation,
                    keypoint.response,
                    keypoint.octave,
                )
                keypoints_with_orientations.append(new_keypoint)

        return keypoints_with_orientations

    def _compare_keypoints(self, keypoint1, keypoint2):
        """
        Compare keypoints for sorting
        """
        if keypoint1.pt[0] != keypoint2.pt[0]:
            return keypoint1.pt[0] - keypoint2.pt[0]
        if keypoint1.pt[1] != keypoint2.pt[1]:
            return keypoint1.pt[1] - keypoint2.pt[1]
        if keypoint1.size != keypoint2.size:
            return keypoint2.size - keypoint1.size
        if keypoint1.angle != keypoint2.angle:
            return keypoint1.angle - keypoint2.angle
        if keypoint1.response != keypoint2.response:
            return keypoint2.response - keypoint1.response
        if keypoint1.octave != keypoint2.octave:
            return keypoint2.octave - keypoint1.octave
        return 0

    def _remove_duplicate_keypoints(self, keypoints):
        """
        Sort keypoints and remove duplicates
        """
        if len(keypoints) < 2:
            return keypoints

        # Sort keypoints
        keypoints = sorted(keypoints, key=cmp_to_key(self._compare_keypoints))
        unique_keypoints = [keypoints[0]]

        # Remove duplicates
        for keypoint in keypoints[1:]:
            last_unique_keypoint = unique_keypoints[-1]
            if (
                last_unique_keypoint.pt[0] != keypoint.pt[0]
                or last_unique_keypoint.pt[1] != keypoint.pt[1]
                or last_unique_keypoint.size != keypoint.size
                or last_unique_keypoint.angle != keypoint.angle
            ):
                unique_keypoints.append(keypoint)

        return unique_keypoints

    def _convert_keypoints_to_input_image_size(self, keypoints):
        """
        Convert keypoint point, size, and octave to input image size
        """
        converted_keypoints = []
        for keypoint in keypoints:
            keypoint.pt = (keypoint.pt[0] * 0.5, keypoint.pt[1] * 0.5)
            keypoint.size *= 0.5
            keypoint.octave = (keypoint.octave & ~255) | ((keypoint.octave - 1) & 255)
            converted_keypoints.append(keypoint)
        return converted_keypoints

    def _unpack_octave(self, keypoint):
        """
        Compute octave, layer, and scale from a keypoint
        """
        octave = keypoint.octave & 255
        layer = (keypoint.octave >> 8) & 255

        if octave >= 128:
            octave = octave | -128

        scale = 1 / float(1 << octave) if octave >= 0 else float(1 << -octave)
        return octave, layer, scale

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
        Generate descriptors for each keypoint
        """
        descriptors = []

        for keypoint in keypoints:
            octave, layer, scale = self._unpack_octave(keypoint)
            gaussian_image = gaussian_images[octave + 1][layer]
            num_rows, num_cols = gaussian_image.shape
            point = np.round(scale * np.array(keypoint.pt)).astype("int")
            bins_per_degree = num_bins / 360.0
            angle = 360.0 - keypoint.angle
            cos_angle = np.cos(np.deg2rad(angle))
            sin_angle = np.sin(np.deg2rad(angle))
            weight_multiplier = -0.5 / ((0.5 * window_width) ** 2)

            # Initialize arrays
            row_bin_list = []
            col_bin_list = []
            magnitude_list = []
            orientation_bin_list = []
            histogram_tensor = np.zeros((window_width + 2, window_width + 2, num_bins))

            # Descriptor window size
            hist_width = scale_multiplier * 0.5 * scale * keypoint.size
            half_width = int(round(hist_width * np.sqrt(2) * (window_width + 1) * 0.5))
            half_width = int(min(half_width, np.sqrt(num_rows**2 + num_cols**2)))

            # For each pixel in the window
            for row in range(-half_width, half_width + 1):
                for col in range(-half_width, half_width + 1):
                    # Rotate coordinates
                    row_rot = col * sin_angle + row * cos_angle
                    col_rot = col * cos_angle - row * sin_angle

                    # Bin coordinates
                    row_bin = (row_rot / hist_width) + 0.5 * window_width - 0.5
                    col_bin = (col_rot / hist_width) + 0.5 * window_width - 0.5

                    # Check if bin coordinates are within bounds
                    if (
                        row_bin > -1
                        and row_bin < window_width
                        and col_bin > -1
                        and col_bin < window_width
                    ):
                        window_row = int(round(point[1] + row))
                        window_col = int(round(point[0] + col))

                        # Check if pixel coordinates are within image bounds
                        if (
                            window_row > 0
                            and window_row < num_rows - 1
                            and window_col > 0
                            and window_col < num_cols - 1
                        ):
                            # Compute gradient
                            dx = (
                                gaussian_image[window_row, window_col + 1]
                                - gaussian_image[window_row, window_col - 1]
                            )
                            dy = (
                                gaussian_image[window_row - 1, window_col]
                                - gaussian_image[window_row + 1, window_col]
                            )

                            # Compute magnitude and orientation
                            gradient_magnitude = np.sqrt(dx * dx + dy * dy)
                            gradient_orientation = np.rad2deg(np.arctan2(dy, dx)) % 360

                            # Compute weight
                            weight = np.exp(
                                weight_multiplier
                                * (
                                    (row_rot / hist_width) ** 2
                                    + (col_rot / hist_width) ** 2
                                )
                            )

                            # Add to lists
                            row_bin_list.append(row_bin)
                            col_bin_list.append(col_bin)
                            magnitude_list.append(weight * gradient_magnitude)
                            orientation_bin_list.append(
                                (gradient_orientation - angle) * bins_per_degree
                            )

            # Populate histogram tensor with trilinear interpolation
            for row_bin, col_bin, magnitude, orientation_bin in zip(
                row_bin_list, col_bin_list, magnitude_list, orientation_bin_list
            ):
                # Floor values
                row_bin_floor, col_bin_floor, orientation_bin_floor = np.floor(
                    [row_bin, col_bin, orientation_bin]
                ).astype(int)

                # Compute fractions
                row_fraction = row_bin - row_bin_floor
                col_fraction = col_bin - col_bin_floor
                orientation_fraction = orientation_bin - orientation_bin_floor

                # Wrap around for orientation
                if orientation_bin_floor < 0:
                    orientation_bin_floor += num_bins
                if orientation_bin_floor >= num_bins:
                    orientation_bin_floor -= num_bins

                # Trilinear interpolation
                c1 = magnitude * row_fraction
                c0 = magnitude * (1 - row_fraction)
                c11 = c1 * col_fraction
                c10 = c1 * (1 - col_fraction)
                c01 = c0 * col_fraction
                c00 = c0 * (1 - col_fraction)
                c111 = c11 * orientation_fraction
                c110 = c11 * (1 - orientation_fraction)
                c101 = c10 * orientation_fraction
                c100 = c10 * (1 - orientation_fraction)
                c011 = c01 * orientation_fraction
                c010 = c01 * (1 - orientation_fraction)
                c001 = c00 * orientation_fraction
                c000 = c00 * (1 - orientation_fraction)

                # Update histogram
                histogram_tensor[
                    row_bin_floor + 1, col_bin_floor + 1, orientation_bin_floor
                ] += c000
                histogram_tensor[
                    row_bin_floor + 1,
                    col_bin_floor + 1,
                    (orientation_bin_floor + 1) % num_bins,
                ] += c001
                histogram_tensor[
                    row_bin_floor + 1, col_bin_floor + 2, orientation_bin_floor
                ] += c010
                histogram_tensor[
                    row_bin_floor + 1,
                    col_bin_floor + 2,
                    (orientation_bin_floor + 1) % num_bins,
                ] += c011
                histogram_tensor[
                    row_bin_floor + 2, col_bin_floor + 1, orientation_bin_floor
                ] += c100
                histogram_tensor[
                    row_bin_floor + 2,
                    col_bin_floor + 1,
                    (orientation_bin_floor + 1) % num_bins,
                ] += c101
                histogram_tensor[
                    row_bin_floor + 2, col_bin_floor + 2, orientation_bin_floor
                ] += c110
                histogram_tensor[
                    row_bin_floor + 2,
                    col_bin_floor + 2,
                    (orientation_bin_floor + 1) % num_bins,
                ] += c111

            # Create descriptor vector and normalize
            descriptor_vector = histogram_tensor[1:-1, 1:-1, :].flatten()

            # Apply threshold
            threshold = np.linalg.norm(descriptor_vector) * descriptor_max_value
            descriptor_vector[descriptor_vector > threshold] = threshold

            # Renormalize
            norm_factor = max(np.linalg.norm(descriptor_vector), self.float_tolerance)
            descriptor_vector /= norm_factor

            # Convert to uint8
            descriptor_vector = np.round(512 * descriptor_vector)
            descriptor_vector[descriptor_vector < 0] = 0
            descriptor_vector[descriptor_vector > 255] = 255

            descriptors.append(descriptor_vector)

        return np.array(descriptors, dtype="float32")


if __name__ == "__main__":
    img_path = "school_gate.jpeg"
    try:
        img = cv2.imread(img_path)
        if img is None:
            print(f"Error: Could not read image from {img_path}")
            return
    except Exception as e:
        print(f"Error loading image: {e}")
        return

    # Initialize SIFT
    sift = SIFT(sigma=1.6, num_intervals=3, assumed_blur=0.5, image_border_width=5)

    # Visualize keypoints
    print("Visualizing SIFT keypoints...")
    sift.vis(img)

    # Demonstrate translation invariance
    print("Testing translation invariance...")
    sift.verify_invariance(img, "translation", params=(50, 30))

    # Demonstrate rotation invariance
    print("Testing rotation invariance...")
    sift.verify_invariance(img, "rotation", params=45)

    # Demonstrate scale invariance
    print("Testing scale invariance...")
    sift.verify_invariance(img, "scale", params=1.5)

    print("SIFT demo completed! Check the saved images.")
