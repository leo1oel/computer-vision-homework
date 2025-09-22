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
    # 检查卷积类型是否合法
    if conv_type not in ["full", "same", "valid"]:
        raise ValueError("conv_type must be one of ['full', 'same', 'valid']")

    # 获取kernel和图像的尺寸
    k_h, k_w = kernel.shape
    i_h, i_w = img.shape

    # 根据卷积类型计算padding大小
    if conv_type == "full":
        pad_h = k_h - 1
        pad_w = k_w - 1
    elif conv_type == "same":
        pad_h = (k_h - 1) // 2
        pad_w = (k_w - 1) // 2
    else:  # valid
        pad_h = pad_w = 0

    # 对图像进行padding
    padded = np.pad(img, ((pad_h, pad_h), (pad_w, pad_w)), mode="constant")

    # 计算输出尺寸
    out_h = i_h + 2 * pad_h - k_h + 1
    out_w = i_w + 2 * pad_w - k_w + 1

    # 初始化输出
    result = np.zeros((out_h, out_w))

    # 翻转kernel用于卷积
    kernel = np.flip(kernel, (0, 1))

    # 执行卷积运算
    for i in range(out_h):
        for j in range(out_w):
            result[i, j] = np.sum(kernel * padded[i : i + k_h, j : j + k_w])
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
