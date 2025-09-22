import matplotlib.image as mpimg


def do_canny_edge_detection(img):
    """
    Implement canny edge detection for 2D image.
    :param img: float/int array, given image, shape: (height, width)
    :return detection results, a 2D image numpy array.
    """
    # =========================================================================================================
    # TODO: Please fill this part with your code, you can add other functions or files.
    # But DO NOT change this interface
    detection_img = None
    pass
    # =========================================================================================================
    return detection_img


if __name__ == "__main__":
    path = "Hepburn.jpeg"
    img = mpimg.imread(path)

    # =========================================================================================================
    # for testing this demo:
    ncc_map = do_canny_edge_detection(img)
    # =========================================================================================================
