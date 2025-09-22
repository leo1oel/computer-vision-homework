import numpy as np


def my_conv2d(kernel, img, conv_type="full"):
    """
    Implement 2D image convolution
    :param kernel: float/int array, shape: (x, x)
    :param img: float/int array, shape: (height, width)
    :param conv_type: str, convolution padding choices, should in ['full', 'same', 'valid']
    :return conv results, numpy array
    """
    kernel = np.flipud(np.fliplr(kernel))

    k_h, k_w = kernel.shape
    i_h, i_w = img.shape

    if conv_type == "full":
        pad_h, pad_w = k_h - 1, k_w - 1
        out_h, out_w = i_h + k_h - 1, i_w + k_w - 1
    elif conv_type == "same":
        pad_h, pad_w = (k_h - 1) // 2, (k_w - 1) // 2
        out_h, out_w = i_h, i_w
    elif conv_type == "valid":
        pad_h, pad_w = 0, 0
        out_h, out_w = i_h - k_h + 1, i_w - k_w + 1

    padded_img = np.pad(img, ((pad_h, pad_h), (pad_w, pad_w)), mode="constant")

    result = np.zeros((out_h, out_w))

    for i in range(out_h):
        for j in range(out_w):
            result[i, j] = np.sum(kernel * padded_img[i : i + k_h, j : j + k_w])

    return result


def my_conv3d(kernel, img, conv_type="full"):
    """
    Implement 3D image convolution
    :param kernel: float/int array, shape: (in_channel, x, x, out_channel)
    :param img: float/int array, shape: (height, width, channel)
    :param conv_type: str, convolution padding choices, should in ['full', 'same', 'valid']
    :return conv results, numpy array
    """
    in_channels, k_h, k_w, out_channels = kernel.shape
    i_h, i_w, channels = img.shape

    if conv_type == "full":
        pad_h, pad_w = k_h - 1, k_w - 1
        out_h, out_w = i_h + k_h - 1, i_w + k_w - 1
    elif conv_type == "same":
        pad_h, pad_w = (k_h - 1) // 2, (k_w - 1) // 2
        out_h, out_w = i_h, i_w
    elif conv_type == "valid":
        pad_h, pad_w = 0, 0
        out_h, out_w = i_h - k_h + 1, i_w - k_w + 1

    result = np.zeros((out_h, out_w, out_channels))

    for out_c in range(out_channels):
        for in_c in range(in_channels):
            k = np.flipud(np.fliplr(kernel[in_c, :, :, out_c]))
            padded_img = np.pad(
                img[:, :, in_c], ((pad_h, pad_h), (pad_w, pad_w)), mode="constant"
            )

            for i in range(out_h):
                for j in range(out_w):
                    result[i, j, out_c] += np.sum(
                        k * padded_img[i : i + k_h, j : j + k_w]
                    )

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
    print(my_result)
    # =========================================================================================================
