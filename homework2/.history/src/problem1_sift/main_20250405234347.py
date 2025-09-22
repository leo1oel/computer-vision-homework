import cv2
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.distance import cdist


class SIFT(object):
    def __init__(self, **kwargs):
        """
        Implement Scale-Invariant Feature Transform(SIFT) algorithm
        :param kwargs: other hyperparameters, such as sigma, blur ratio, border, etc.
        """
        # Default parameters
        self.sigma = kwargs.get("sigma", 1.6)
        self.num_octaves = kwargs.get("num_octaves", 4)
        self.scales_per_octave = kwargs.get("scales_per_octave", 5)
        self.k = kwargs.get("k", 2 ** (1 / self.scales_per_octave))
        self.contrast_threshold = kwargs.get("contrast_threshold", 0.04)
        self.edge_threshold = kwargs.get("edge_threshold", 10)
        self.border = kwargs.get("border", 5)
        self.orientation_bins = kwargs.get("orientation_bins", 36)
        self.descriptor_bins = kwargs.get("descriptor_bins", 8)
        self.descriptor_size = kwargs.get("descriptor_size", 4)
        self.peak_ratio = kwargs.get("peak_ratio", 0.8)

    def generate_gaussian_pyramid(self, img, num_octaves, scales_per_octave, sigma):
        """
        Generate Gaussian pyramid
        :param img: input image
        :param num_octaves: number of octaves
        :param scales_per_octave: number of scales per octave
        :param sigma: base sigma
        :return: Gaussian pyramid
        """
        # Convert image to grayscale if it has multiple channels
        if len(img.shape) == 3:
            gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            gray_img = img.copy()

        # Convert to float and normalize
        gray_img = gray_img.astype(np.float32) / 255.0

        # Double the image size for better results at small scales
        gray_img = cv2.resize(
            gray_img, (0, 0), fx=2, fy=2, interpolation=cv2.INTER_LINEAR
        )

        # Start with twice the image resolution
        base_img = cv2.GaussianBlur(gray_img, (0, 0), sigmaX=sigma, sigmaY=sigma)

        # Calculate number of images per octave (scales + 3 for DoG computation)
        num_images_per_octave = scales_per_octave + 3

        # Precompute Gaussian sigmas
        k = 2 ** (1.0 / scales_per_octave)
        gaussian_sigmas = np.zeros(num_images_per_octave)
        gaussian_sigmas[0] = sigma

        for i in range(1, num_images_per_octave):
            sigma_prev = sigma * (k ** (i - 1))
            sigma_total = sigma_prev * k
            gaussian_sigmas[i] = np.sqrt(sigma_total**2 - sigma_prev**2)

        # Build Gaussian pyramid
        gaussian_pyramid = []

        for octave in range(num_octaves):
            octave_images = [base_img]

            for level in range(1, num_images_per_octave):
                blurred_img = cv2.GaussianBlur(
                    octave_images[-1],
                    (0, 0),
                    sigmaX=gaussian_sigmas[level],
                    sigmaY=gaussian_sigmas[level],
                )
                octave_images.append(blurred_img)

            gaussian_pyramid.append(octave_images)

            # Prepare base image for next octave (half the resolution)
            octave_base = octave_images[scales_per_octave]
            base_img = cv2.resize(
                octave_base,
                (octave_base.shape[1] // 2, octave_base.shape[0] // 2),
                interpolation=cv2.INTER_NEAREST,
            )

        return gaussian_pyramid

    def generate_dog_pyramid(self, gaussian_pyramid):
        """
        Generate Difference of Gaussian (DoG) pyramid
        :param gaussian_pyramid: Gaussian pyramid
        :return: DoG pyramid
        """
        dog_pyramid = []

        for octave_images in gaussian_pyramid:
            octave_dogs = []
            for i in range(len(octave_images) - 1):
                dog = octave_images[i + 1] - octave_images[i]
                octave_dogs.append(dog)

            dog_pyramid.append(octave_dogs)

        return dog_pyramid

    def find_scale_space_extrema(
        self, dog_pyramid, contrast_threshold, edge_threshold, border
    ):
        """
        Find extrema in the DoG pyramid
        :param dog_pyramid: DoG pyramid
        :param contrast_threshold: threshold for low contrast points
        :param edge_threshold: threshold for edge response
        :param border: border width to exclude
        :return: list of keypoints (octave, scale, y, x)
        """
        keypoints = []

        for octave_idx, octave_dogs in enumerate(dog_pyramid):
            for scale_idx in range(1, len(octave_dogs) - 1):
                # Get current, previous and next DoG images
                current_dog = octave_dogs[scale_idx]
                prev_dog = octave_dogs[scale_idx - 1]
                next_dog = octave_dogs[scale_idx + 1]

                height, width = current_dog.shape

                for y in range(border, height - border):
                    for x in range(border, width - border):
                        # 3x3x3 neighborhood
                        neighborhood = np.stack(
                            [
                                prev_dog[y - 1 : y + 2, x - 1 : x + 2],
                                current_dog[y - 1 : y + 2, x - 1 : x + 2],
                                next_dog[y - 1 : y + 2, x - 1 : x + 2],
                            ]
                        )

                        center_val = current_dog[y, x]

                        # Check if it's a local extrema
                        if center_val == np.max(neighborhood) or center_val == np.min(
                            neighborhood
                        ):
                            # Refine keypoint location
                            refinement = self.refine_keypoint(
                                octave_dogs, scale_idx, y, x
                            )

                            if refinement is not None:
                                scale_refined, y_refined, x_refined, peak_value = (
                                    refinement
                                )

                                # Reject unstable extrema with low contrast
                                if abs(peak_value) < contrast_threshold:
                                    continue

                                # Compute edge response and reject edge points
                                edge_response = self.compute_edge_response(
                                    octave_dogs[int(scale_refined)],
                                    int(y_refined),
                                    int(x_refined),
                                )
                                if edge_response > edge_threshold:
                                    continue

                                # Store keypoint
                                keypoints.append(
                                    (
                                        int(octave_idx),
                                        float(scale_refined),
                                        float(y_refined),
                                        float(x_refined),
                                    )
                                )

        return keypoints

    def refine_keypoint(
        self, dogs, scale_idx, y, x, max_iterations=5, convergence_threshold=0.5
    ):
        """
        Refine keypoint location using quadratic interpolation
        :param dogs: DoG images in the current octave
        :param scale_idx: scale index
        :param y: y coordinate
        :param x: x coordinate
        :param max_iterations: maximum number of iterations
        :param convergence_threshold: convergence threshold
        :return: refined keypoint (scale, y, x, peak_value) or None if refinement fails
        """
        height, width = dogs[0].shape

        # Convert to integers for initial indexing
        scale_idx_int = int(scale_idx)
        y_int = int(y)
        x_int = int(x)

        for _ in range(max_iterations):
            # Check if current position is within bounds
            if (
                scale_idx_int < 1
                or scale_idx_int >= len(dogs) - 1
                or y_int < 1
                or y_int >= height - 1
                or x_int < 1
                or x_int >= width - 1
            ):
                return None

            # Compute derivatives and Hessian
            dx = (
                dogs[scale_idx_int][y_int, x_int + 1]
                - dogs[scale_idx_int][y_int, x_int - 1]
            ) * 0.5
            dy = (
                dogs[scale_idx_int][y_int + 1, x_int]
                - dogs[scale_idx_int][y_int - 1, x_int]
            ) * 0.5
            ds = (
                dogs[scale_idx_int + 1][y_int, x_int]
                - dogs[scale_idx_int - 1][y_int, x_int]
            ) * 0.5

            dxx = (
                dogs[scale_idx_int][y_int, x_int + 1]
                + dogs[scale_idx_int][y_int, x_int - 1]
                - 2 * dogs[scale_idx_int][y_int, x_int]
            )
            dyy = (
                dogs[scale_idx_int][y_int + 1, x_int]
                + dogs[scale_idx_int][y_int - 1, x_int]
                - 2 * dogs[scale_idx_int][y_int, x_int]
            )
            dss = (
                dogs[scale_idx_int + 1][y_int, x_int]
                + dogs[scale_idx_int - 1][y_int, x_int]
                - 2 * dogs[scale_idx_int][y_int, x_int]
            )

            dxy = (
                dogs[scale_idx_int][y_int + 1, x_int + 1]
                - dogs[scale_idx_int][y_int + 1, x_int - 1]
                - dogs[scale_idx_int][y_int - 1, x_int + 1]
                + dogs[scale_idx_int][y_int - 1, x_int - 1]
            ) * 0.25
            dxs = (
                dogs[scale_idx_int + 1][y_int, x_int + 1]
                - dogs[scale_idx_int + 1][y_int, x_int - 1]
                - dogs[scale_idx_int - 1][y_int, x_int + 1]
                + dogs[scale_idx_int - 1][y_int, x_int - 1]
            ) * 0.25
            dys = (
                dogs[scale_idx_int + 1][y_int + 1, x_int]
                - dogs[scale_idx_int + 1][y_int - 1, x_int]
                - dogs[scale_idx_int - 1][y_int + 1, x_int]
                + dogs[scale_idx_int - 1][y_int - 1, x_int]
            ) * 0.25

            # Build Hessian matrix
            H = np.array([[dxx, dxy, dxs], [dxy, dyy, dys], [dxs, dys, dss]])

            # Build gradient vector
            g = np.array([dx, dy, ds])

            # Solve linear system for location update
            try:
                offset = -np.linalg.solve(H, g)
            except np.linalg.LinAlgError:
                return None

            # Update coordinates
            ds_update, dy_update, dx_update = offset

            # If offset is small, we've converged
            if (
                abs(ds_update) < convergence_threshold
                and abs(dy_update) < convergence_threshold
                and abs(dx_update) < convergence_threshold
            ):
                # Compute peak value
                peak_value = dogs[scale_idx_int][y_int, x_int] + 0.5 * np.dot(g, offset)

                # Return refined coordinates
                return (
                    scale_idx_int + ds_update,
                    y_int + dy_update,
                    x_int + dx_update,
                    peak_value,
                )

            # Update to nearest discrete coordinates for next iteration
            scale_idx_new = int(round(scale_idx_int + ds_update))
            y_new = int(round(y_int + dy_update))
            x_new = int(round(x_int + dx_update))

            # If position didn't change, we're done
            if scale_idx_new == scale_idx_int and y_new == y_int and x_new == x_int:
                peak_value = dogs[scale_idx_int][y_int, x_int] + 0.5 * np.dot(g, offset)
                return float(scale_idx_int), float(y_int), float(x_int), peak_value

            # Otherwise, update position for next iteration
            scale_idx_int, y_int, x_int = scale_idx_new, y_new, x_new

        return None

    def compute_edge_response(self, dog_img, y, x):
        """
        Compute edge response using Hessian matrix
        :param dog_img: DoG image
        :param y: y coordinate
        :param x: x coordinate
        :return: edge response (r)
        """
        # Convert to integers for indexing
        y_int = int(y)
        x_int = int(x)

        # Compute Hessian matrix elements
        dxx = (
            dog_img[y_int, x_int + 1]
            + dog_img[y_int, x_int - 1]
            - 2 * dog_img[y_int, x_int]
        )
        dyy = (
            dog_img[y_int + 1, x_int]
            + dog_img[y_int - 1, x_int]
            - 2 * dog_img[y_int, x_int]
        )
        dxy = (
            dog_img[y_int + 1, x_int + 1]
            - dog_img[y_int + 1, x_int - 1]
            - dog_img[y_int - 1, x_int + 1]
            + dog_img[y_int - 1, x_int - 1]
        ) * 0.25

        # Compute edge response
        trace = dxx + dyy
        det = dxx * dyy - dxy * dxy

        # Avoid division by zero
        if det <= 0:
            return float("inf")

        edge_response = (trace**2) / det
        return edge_response

    def assign_orientations(
        self, gaussian_pyramid, keypoints, scales_per_octave, orientation_bins=36
    ):
        """
        Assign orientations to keypoints
        :param gaussian_pyramid: Gaussian pyramid
        :param keypoints: list of keypoints (octave, scale, y, x)
        :param scales_per_octave: number of scales per octave
        :param orientation_bins: number of orientation bins
        :return: list of keypoints with orientations (octave, scale, y, x, orientation)
        """
        oriented_keypoints = []

        for keypoint in keypoints:
            octave_idx, scale_idx, y, x = keypoint

            # Get corresponding Gaussian blurred image
            # Make sure we're using integer indices for the Gaussian pyramid
            octave_idx_int = int(octave_idx)
            scale_idx_int = (
                int(scale_idx) + 1
            )  # offset because DoG pyramid has one less image per octave

            # Make sure indices are within bounds
            if (
                octave_idx_int < 0
                or octave_idx_int >= len(gaussian_pyramid)
                or scale_idx_int < 0
                or scale_idx_int >= len(gaussian_pyramid[octave_idx_int])
            ):
                continue

            gaussian_img = gaussian_pyramid[octave_idx_int][scale_idx_int]

            # Calculate orientation histogram
            sigma = (
                self.sigma
                * (
                    self.k
                    ** (
                        (int(scale_idx_in_gaussian) % scales_per_octave)
                        / scales_per_octave
                    )
                )
                * (2**octave_idx)
            )
            radius = int(3 * sigma)
            weight_factor = -0.5 / (sigma**2)

            hist = np.zeros(orientation_bins)

            # Iterate over patch and compute gradient orientations
            for dy in range(-radius, radius + 1):
                for dx in range(-radius, radius + 1):
                    yi = int(y + dy)
                    xi = int(x + dx)

                    if (
                        yi <= 0
                        or yi >= gaussian_img.shape[0] - 1
                        or xi <= 0
                        or xi >= gaussian_img.shape[1] - 1
                    ):
                        continue

                    # Compute gradient
                    dx_grad = gaussian_img[yi, xi + 1] - gaussian_img[yi, xi - 1]
                    dy_grad = gaussian_img[yi + 1, xi] - gaussian_img[yi - 1, xi]

                    gradient_magnitude = np.sqrt(dx_grad**2 + dy_grad**2)
                    gradient_orientation = np.arctan2(dy_grad, dx_grad)

                    # Convert to degrees and shift to [0, 360)
                    orientation_degrees = (np.degrees(gradient_orientation) + 360) % 360

                    # Calculate contribution weight
                    weight = (
                        np.exp(weight_factor * (dx**2 + dy**2)) * gradient_magnitude
                    )

                    # Add to histogram
                    bin_idx = (
                        int(round(orientation_degrees * orientation_bins / 360))
                        % orientation_bins
                    )
                    hist[bin_idx] += weight

            # Smooth histogram
            hist = np.concatenate([hist, hist, hist])
            hist = np.convolve(hist, np.array([1, 4, 6, 4, 1]) / 16.0, mode="same")
            hist = hist[orientation_bins : 2 * orientation_bins]

            # Find peak
            max_value = np.max(hist)

            # Add keypoint for orientations within peak_ratio of max value
            for bin_idx in range(orientation_bins):
                if hist[bin_idx] >= self.peak_ratio * max_value:
                    # Add keypoint with orientation
                    orientation = 360.0 * bin_idx / orientation_bins
                    oriented_keypoints.append(
                        (octave_idx, scale_idx, y, x, orientation)
                    )

        return oriented_keypoints

    def compute_descriptors(
        self,
        gaussian_pyramid,
        keypoints,
        scales_per_octave,
        descriptor_size=4,
        descriptor_bins=8,
    ):
        """
        Compute SIFT descriptors for keypoints
        :param gaussian_pyramid: Gaussian pyramid
        :param keypoints: list of keypoints with orientations (octave, scale, y, x, orientation)
        :param scales_per_octave: number of scales per octave
        :param descriptor_size: size of descriptor grid (e.g., 4x4)
        :param descriptor_bins: number of orientation bins per grid cell
        :return: list of keypoints with descriptors
        """
        keypoints_with_descriptors = []

        for keypoint in keypoints:
            octave_idx, scale_idx, y, x, orientation = keypoint

            # Get corresponding Gaussian blurred image
            # Make sure we're using integer indices for the Gaussian pyramid
            octave_idx_int = int(octave_idx)
            scale_idx_int = (
                int(scale_idx) + 1
            )  # offset because DoG pyramid has one less image per octave

            # Make sure indices are within bounds
            if (
                octave_idx_int < 0
                or octave_idx_int >= len(gaussian_pyramid)
                or scale_idx_int < 0
                or scale_idx_int >= len(gaussian_pyramid[octave_idx_int])
            ):
                continue

            gaussian_img = gaussian_pyramid[octave_idx_int][scale_idx_int]

            # Calculate scale
            sigma = (
                self.sigma
                * (
                    self.k
                    ** (
                        (int(scale_idx_in_gaussian) % scales_per_octave)
                        / scales_per_octave
                    )
                )
                * (2**octave_idx)
            )

            # Calculate descriptor window size
            window_size = int(3 * sigma)

            # Initialize descriptor
            descriptor = np.zeros((descriptor_size, descriptor_size, descriptor_bins))

            # Convert orientation to radians
            orientation_rad = np.radians(orientation)
            cos_angle = np.cos(orientation_rad)
            sin_angle = np.sin(orientation_rad)

            # Weight factor for Gaussian window
            weight_factor = -0.5 / ((0.5 * descriptor_size) ** 2)

            # Bin size for histogram
            hist_width = descriptor_size / 2.0

            # For each window position
            for dy_window in range(-window_size, window_size + 1):
                for dx_window in range(-window_size, window_size + 1):
                    # Rotate coordinates relative to keypoint orientation
                    dx_rot = (dx_window * cos_angle + dy_window * sin_angle) / sigma
                    dy_rot = (-dx_window * sin_angle + dy_window * cos_angle) / sigma

                    # Find position in descriptor array
                    row_bin = dy_rot + hist_width
                    col_bin = dx_rot + hist_width

                    # Skip points outside descriptor window
                    if (
                        row_bin < 0
                        or row_bin >= descriptor_size
                        or col_bin < 0
                        or col_bin >= descriptor_size
                    ):
                        continue

                    # Calculate sample's position in the image
                    yi = int(round(y + dy_window))
                    xi = int(round(x + dx_window))

                    if (
                        yi <= 0
                        or yi >= gaussian_img.shape[0] - 1
                        or xi <= 0
                        or xi >= gaussian_img.shape[1] - 1
                    ):
                        continue

                    # Compute gradient
                    dx_grad = gaussian_img[yi, xi + 1] - gaussian_img[yi, xi - 1]
                    dy_grad = gaussian_img[yi + 1, xi] - gaussian_img[yi - 1, xi]

                    # Rotate gradient relative to keypoint orientation
                    dx_rot_grad = dx_grad * cos_angle + dy_grad * sin_angle
                    dy_rot_grad = -dx_grad * sin_angle + dy_grad * cos_angle

                    # Compute gradient magnitude and orientation
                    gradient_magnitude = np.sqrt(dx_rot_grad**2 + dy_rot_grad**2)
                    gradient_orientation = np.arctan2(dy_rot_grad, dx_rot_grad)

                    # Convert to degrees and shift to [0, 360)
                    orientation_degrees = (np.degrees(gradient_orientation) + 360) % 360

                    # Calculate contribution weight
                    weight = (
                        np.exp(weight_factor * (dx_rot**2 + dy_rot**2))
                        * gradient_magnitude
                    )

                    # Trilinear interpolation
                    row_idx = int(row_bin)
                    col_idx = int(col_bin)
                    orientation_bin = orientation_degrees * descriptor_bins / 360.0

                    row_frac = row_bin - row_idx
                    col_frac = col_bin - col_idx
                    ori_frac = orientation_bin - int(orientation_bin)

                    if (
                        row_idx >= 0
                        and row_idx < descriptor_size - 1
                        and col_idx >= 0
                        and col_idx < descriptor_size - 1
                    ):
                        for ri in range(2):
                            row_weight = (1 - row_frac) if ri == 0 else row_frac
                            for ci in range(2):
                                col_weight = (1 - col_frac) if ci == 0 else col_frac
                                for oi in range(2):
                                    ori_weight = (1 - ori_frac) if oi == 0 else ori_frac

                                    bin_row = row_idx + ri
                                    bin_col = col_idx + ci
                                    bin_ori = (
                                        int(orientation_bin) + oi
                                    ) % descriptor_bins

                                    descriptor[bin_row, bin_col, bin_ori] += (
                                        weight * row_weight * col_weight * ori_weight
                                    )

            # Flatten descriptor and normalize
            flattened_descriptor = descriptor.flatten()

            # Threshold and normalize to unit length
            threshold = 0.2
            flattened_descriptor = np.minimum(
                flattened_descriptor, threshold * np.linalg.norm(flattened_descriptor)
            )

            # Avoid division by zero
            norm = np.linalg.norm(flattened_descriptor)
            if norm > 0:
                flattened_descriptor /= norm

            # Add keypoint with descriptor
            keypoints_with_descriptors.append((keypoint, flattened_descriptor))

        return keypoints_with_descriptors

    def out(self, img):
        """
        Implement Scale-Invariant Feature Transform(SIFT) algorithm
        :param img: float/int array, shape: (height, width, channel)
        :return sift_results (keypoints, descriptors)
        """
        # Convert to grayscale if necessary
        if len(img.shape) == 3:
            gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            gray_img = img.copy()

        # Generate Gaussian pyramid
        gaussian_pyramid = self.generate_gaussian_pyramid(
            gray_img, self.num_octaves, self.scales_per_octave, self.sigma
        )

        # Generate DoG pyramid
        dog_pyramid = self.generate_dog_pyramid(gaussian_pyramid)

        # Find keypoints
        keypoints = self.find_scale_space_extrema(
            dog_pyramid, self.contrast_threshold, self.edge_threshold, self.border
        )

        # Assign orientations
        oriented_keypoints = self.assign_orientations(
            gaussian_pyramid, keypoints, self.scales_per_octave, self.orientation_bins
        )

        # Compute descriptors
        keypoints_with_descriptors = self.compute_descriptors(
            gaussian_pyramid,
            oriented_keypoints,
            self.scales_per_octave,
            self.descriptor_size,
            self.descriptor_bins,
        )

        # Split keypoints and descriptors
        final_keypoints = []
        descriptors = []

        for keypoint_info, descriptor in keypoints_with_descriptors:
            octave_idx, scale_idx, y, x, orientation = keypoint_info

            # Calculate actual coordinates (accounting for pyramid downsampling)
            scale = (
                self.sigma
                * (self.k ** (float(scale_idx) / self.scales_per_octave))
                * (2**octave_idx)
            )
            y_orig = float(y) * (2**octave_idx)
            x_orig = float(x) * (2**octave_idx)

            keypoint = cv2.KeyPoint(
                x_orig,
                y_orig,
                size=scale * 2,
                angle=orientation,
                response=0,
                octave=octave_idx,
                class_id=-1,
            )

            final_keypoints.append(keypoint)
            descriptors.append(descriptor)

        descriptors = np.array(descriptors, dtype=np.float32)

        return final_keypoints, descriptors

    def vis(self, img):
        """
        Visualize the key points of the given image, you can save the result as an image or just plot it.
        :param img: float/int array, shape: (height, width, channel)
        :return your own stuff (DIY is ok)
        """
        # Clone the image
        img_vis = img.copy()

        # Compute keypoints and descriptors
        keypoints, _ = self.out(img)

        # Draw keypoints
        img_keypoints = cv2.drawKeypoints(
            img_vis, keypoints, None, flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
        )

        # Display the image
        plt.figure(figsize=(10, 8))
        plt.imshow(cv2.cvtColor(img_keypoints, cv2.COLOR_BGR2RGB))
        plt.title("SIFT Keypoints")
        plt.axis("off")
        plt.tight_layout()
        plt.savefig("sift_keypoints.jpg")
        plt.show()

        return img_keypoints

    def match(self, img1, img2):
        """
        Match keypoints between img1 and img2 and draw lines between the corresponding keypoints;
        you can save the result as an image or just plot it.
        :param img1: float/int array, shape: (height, width, channel)
        :param img1: float/int array, shape: (height, width, channel)
        :return your own stuff (DIY is ok)
        """
        # Compute keypoints and descriptors for both images
        keypoints1, descriptors1 = self.out(img1)
        keypoints2, descriptors2 = self.out(img2)

        # Match features
        # Use Euclidean distance
        distances = cdist(descriptors1, descriptors2)

        # For each descriptor in img1, find its two nearest neighbors in img2
        matches = []
        for i in range(distances.shape[0]):
            # Get sorted indices
            sorted_indices = np.argsort(distances[i])

            # Get two nearest neighbors
            nn1_idx = sorted_indices[0]
            nn2_idx = sorted_indices[1]

            # Apply Lowe's ratio test
            if distances[i, nn1_idx] < self.peak_ratio * distances[i, nn2_idx]:
                # Create a match
                match = cv2.DMatch()
                match.queryIdx = i
                match.trainIdx = nn1_idx
                match.distance = distances[i, nn1_idx]
                matches.append(match)

        # Sort matches by distance
        matches.sort(key=lambda x: x.distance)

        # Take top matches
        num_matches = min(50, len(matches))
        good_matches = matches[:num_matches]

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

        # Display the image
        plt.figure(figsize=(15, 8))
        plt.imshow(cv2.cvtColor(img_matches, cv2.COLOR_BGR2RGB))
        plt.title("SIFT Matches")
        plt.axis("off")
        plt.tight_layout()
        plt.savefig("sift_matches.jpg")
        plt.show()

        return img_matches

    def verify_invariance(self, img):
        """
        Verify translation, rotation, and scale invariance of SIFT
        :param img: input image
        :return: None (displays results)
        """
        # Original image
        original_img = img.copy()

        # Create transformed images
        # 1. Translation
        height, width = img.shape[:2]
        tx, ty = width // 4, height // 4
        translation_matrix = np.float32([[1, 0, tx], [0, 1, ty]])
        translated_img = cv2.warpAffine(
            original_img, translation_matrix, (width, height)
        )

        # 2. Rotation
        angle = 45
        rotation_matrix = cv2.getRotationMatrix2D((width // 2, height // 2), angle, 1)
        rotated_img = cv2.warpAffine(original_img, rotation_matrix, (width, height))

        # 3. Scaling
        scale_factor = 1.5
        scaled_img = cv2.resize(
            original_img,
            None,
            fx=1 / scale_factor,
            fy=1 / scale_factor,
            interpolation=cv2.INTER_LINEAR,
        )
        scaled_img = cv2.resize(
            scaled_img, (width, height), interpolation=cv2.INTER_LINEAR
        )

        # Match and visualize
        plt.figure(figsize=(15, 15))

        # Translation invariance
        plt.subplot(3, 1, 1)
        match_result = self.match(original_img, translated_img)
        plt.imshow(cv2.cvtColor(match_result, cv2.COLOR_BGR2RGB))
        plt.title("Translation Invariance")
        plt.axis("off")

        # Rotation invariance
        plt.subplot(3, 1, 2)
        match_result = self.match(original_img, rotated_img)
        plt.imshow(cv2.cvtColor(match_result, cv2.COLOR_BGR2RGB))
        plt.title("Rotation Invariance")
        plt.axis("off")

        # Scale invariance
        plt.subplot(3, 1, 3)
        match_result = self.match(original_img, scaled_img)
        plt.imshow(cv2.cvtColor(match_result, cv2.COLOR_BGR2RGB))
        plt.title("Scale Invariance")
        plt.axis("off")

        plt.tight_layout()
        plt.savefig("sift_invariance.jpg")
        plt.show()


if __name__ == "__main__":
    img_path = "school_gate.jpeg"

    kwargs = {}

    # =========================================================================================================
    # for testing this demo:
    img = cv2.imread(img_path)
    sift = SIFT(**kwargs)
    sift.vis(img)
    sift.match(img, img)
    sift.verify_invariance(img)
    # =========================================================================================================
