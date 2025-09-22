import numpy as np


def my_conv2d(kernel, img, conv_type="full"):
    """
    Implement 2D image convolution
    :param kernel: float/int array, shape: (x, x)
    :param img: float/int array, shape: (height, width)
    :param conv_type: str, convolution padding choices, should in ['full', 'same', 'valid']
    :return conv results, numpy array
    """
    # 翻转卷积核（相关性操作变为卷积操作）
    kernel = np.flipud(np.fliplr(kernel))

    # 获取图像和卷积核的尺寸
    k_h, k_w = kernel.shape
    i_h, i_w = img.shape

    # 根据卷积类型确定输出尺寸和填充
    if conv_type == "full":
        pad_h, pad_w = k_h - 1, k_w - 1
        out_h, out_w = i_h + 2 * pad_h - k_h + 1, i_w + 2 * pad_w - k_w + 1
    elif conv_type == "same":
        pad_h, pad_w = (k_h - 1) // 2, (k_w - 1) // 2
        out_h, out_w = i_h, i_w
    elif conv_type == "valid":
        pad_h, pad_w = 0, 0
        out_h, out_w = i_h - k_h + 1, i_w - k_w + 1
    else:
        raise ValueError("卷积类型必须是 'full', 'same' 或 'valid'")

    # 创建填充后的图像
    padded_img = np.pad(img, ((pad_h, pad_h), (pad_w, pad_w)), mode="constant")

    # 初始化输出
    result = np.zeros((out_h, out_w))

    # 执行卷积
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
    # 获取参数尺寸
    in_channels, k_h, k_w, out_channels = kernel.shape
    i_h, i_w, channels = img.shape

    # 确保输入通道数匹配
    assert channels == in_channels, "输入通道数必须匹配"

    # 根据卷积类型确定输出尺寸
    if conv_type == "full":
        pad_h, pad_w = k_h - 1, k_w - 1
        out_h, out_w = i_h + 2 * pad_h - k_h + 1, i_w + 2 * pad_w - k_w + 1
    elif conv_type == "same":
        pad_h, pad_w = (k_h - 1) // 2, (k_w - 1) // 2
        out_h, out_w = i_h, i_w
    elif conv_type == "valid":
        pad_h, pad_w = 0, 0
        out_h, out_w = i_h - k_h + 1, i_w - k_w + 1
    else:
        raise ValueError("卷积类型必须是 'full', 'same' 或 'valid'")

    # 初始化输出
    result = np.zeros((out_h, out_w, out_channels))

    # 对每个输出通道执行卷积
    for out_c in range(out_channels):
        # 对每个输入通道执行卷积并累加结果
        for in_c in range(in_channels):
            # 翻转卷积核
            k = np.flipud(np.fliplr(kernel[in_c, :, :, out_c]))
            # 填充图像
            padded_img = np.pad(
                img[:, :, in_c], ((pad_h, pad_h), (pad_w, pad_w)), mode="constant"
            )

            # 执行卷积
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
    # =========================================================================================================
