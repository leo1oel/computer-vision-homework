import cv2


class SeamCarver(object):
    # =========================================================================================================
    # TODO: Please fill this class with your code, you can add other functions or files.
    # =========================================================================================================
    def __init__(self):
        pass

    def reduce_height(self, img, num_pixels):
        """
        Implement reduce height part for 3D image in paper "Seam Carving for Content-Aware Image Resizing".
        :param img: float/int array, given image, shape: (height, width, channel)
        :param num_pixels: int, the number of reduced height.
        :return reduced results, a 3D image numpy array (height, width, channel).
        """
        # =========================================================================================================
        # TODO: Please fill this part with your code, you can add other functions or files.
        # But DO NOT change this interface
        reduced_img = None
        pass
        # =========================================================================================================
        return reduced_img

    def reduce_width(self, img, num_pixels):
        """
        Implement reduce width part for 3D image in paper "Seam Carving for Content-Aware Image Resizing".
        :param img: float/int array, given image, shape: (height, width, channel)
        :param num_pixels: int, the number of reduced width.
        :return reduced results, a 3D image numpy array (height, width, channel).
        """
        # =========================================================================================================
        # TODO: Please fill this part with your code, you can add other functions or files.
        # But DO NOT change this interface
        reduced_img = None
        pass
        # =========================================================================================================
        return reduced_img


if __name__ == '__main__':
    path = 'motor.jpg'
    img = cv2.imread(path)

    # change BGR to RGB
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    seam_carver = SeamCarver()
    num_pixels = 100
    # =========================================================================================================
    # for testing this demo:
    reduced_height_img = seam_carver.reduce_height(img, num_pixels)
    reduced_width_img = seam_carver.reduce_width(img, num_pixels)
    # =========================================================================================================
