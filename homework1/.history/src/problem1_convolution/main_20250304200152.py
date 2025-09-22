import numpy as np


def my_conv2d(kernel, img, conv_type="full"):
    """
    Implement 2D image convolution
    :param kernel: float/int array, shape: (x, x)
    :param img: float/int array, shape: (height, width)
    :param conv_type: str, convolution padding choices, should in ['full', 'same', 'valid']
    :return conv results, numpy array
    """
    # =========================================================================================================
    # TODO: Please fill this part with your code, you can add other functions or files.
    # But DO NOT change this interface

    # =========================================================================================================
    return result


def my_conv3d(kernel, img, conv_type="full"):
    """
    Implement 3D image convolution
    :param kernel: float/int array, shape: (in_channel, x, x, out_channel)
    :param img: float/int array, shape: (height, width, channel)
    :param conv_type: str, convolution padding choices, should in ['full', 'same', 'valid']
    :return conv results, numpy array
    """
    # =========================================================================================================
    # TODO: Please fill this part with your code, you can add other functions or files.
    # But DO NOT change this interface
    result = None
    pass
    # =========================================================================================================
    return result


if __name__ == "__main__":
    kernel = np.array(
        [
            [1, 2, 3],
            [4, 5, 6],
            [7, 8, 9],
        ],
        dtype=np.float32,
    )

    img = np.array(
        [
            [3, 5, 7, 6, 5, 5],
            [5, 5, 0, 1, 6, 6],
            [8, 7, 0, 0, 5, 3],
            [0, 8, 2, 8, 9, 6],
            [1, 2, 6, 7, 1, 6],
            [7, 7, 5, 3, 7, 7],
        ],
        dtype=np.float32,
    )

    # =========================================================================================================
    # for testing this demo:
    conv_type = "full"
    my_result = my_conv2d(kernel, img, conv_type=conv_type)
    # =========================================================================================================
