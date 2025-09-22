import cv2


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

    def out(self, img):
        """
        Implement Scale-Invariant Feature Transform(SIFT) algorithm
        :param img: float/int array, shape: (height, width, channel)
        :return sift_results (keypoints, descriptors)
        """
        # =========================================================================================================
        # TODO: Please fill this part with your code
        # But DO NOT change this interface
        keypoints = None
        descriptors = None
        pass
        # =========================================================================================================

        return keypoints, descriptors

    def vis(self, img):
        """
        Visualize the key points of the given image, you can save the result as an image or just plot it.
        :param img: float/int array, shape: (height, width, channel)
        :return your own stuff (DIY is ok)
        """
        # =========================================================================================================
        # TODO: Please fill this part with your code
        # But DO NOT change this interface
        # =========================================================================================================
        pass

    def match(self, img1, img2):
        """
        Match keypoints between img1 and img2 and draw lines between the corresponding keypoints;
        you can save the result as an image or just plot it.
        :param img1: float/int array, shape: (height, width, channel)
        :param img1: float/int array, shape: (height, width, channel)
        :return your own stuff (DIY is ok)
        """
        # =========================================================================================================
        # TODO: Please fill this part with your code
        # But DO NOT change this interface
        # =========================================================================================================
        pass


if __name__ == "__main__":
    img_path = "school_gate.jpeg"

    kwargs = {}

    # =========================================================================================================
    # for testing this demo:
    img = cv2.imread(img_path)
    sift = SIFT(**kwargs)
    sift.vis(img)
    sift.match(img, img)
    # =========================================================================================================
