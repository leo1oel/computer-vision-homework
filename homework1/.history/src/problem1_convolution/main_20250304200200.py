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
    # 获取内核和图像的尺寸
    kernel_height, kernel_width = kernel.shape
    img_height, img_width = img.shape

    # 翻转内核用于卷积操作
    kernel_flipped = np.flip(kernel, (0, 1))

    # 根据卷积类型确定填充大小和输出尺寸
    if conv_type == "full":
        pad_height = kernel_height - 1
        pad_width = kernel_width - 1
        output_height = img_height + pad_height
        output_width = img_width + pad_width
    elif conv_type == "same":
        pad_height = kernel_height // 2
        pad_width = kernel_width // 2
        output_height = img_height
        output_width = img_width
    elif conv_type == "valid":
        pad_height = 0
        pad_width = 0
        output_height = img_height - kernel_height + 1
        output_width = img_width - kernel_width + 1
    else:
        raise ValueError("卷积类型必须是 'full', 'same' 或 'valid'")

    # 对图像进行填充
    padded_img = np.pad(
        img, ((pad_height, pad_height), (pad_width, pad_width)), mode="constant"
    )

    # 初始化输出结果
    result = np.zeros((output_height, output_width))

    # 执行卷积操作
    for i in range(output_height):
        for j in range(output_width):
            # 提取当前窗口
            window = padded_img[i : i + kernel_height, j : j + kernel_width]
            # 计算卷积结果
            result[i, j] = np.sum(window * kernel_flipped)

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
