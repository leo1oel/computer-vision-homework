import cv2
import numpy as np


def NCC_map(source_img, template_img):
    """
    Produce Normalized Cross Correlation(NCC) feature map (which can be shown as 2D image);
    each pixel shows the relevance.
    :param source_img: float/int array, given image, shape: (height, width, channel)
    :param template_img: float/int array, template image, shape: (height, width, channel)
    :return NCC socre map, a 2D image numpy array
    """
    # =========================================================================================================
    # 获取源图像和模板图像的尺寸
    source_h, source_w, channels = source_img.shape
    template_h, template_w, _ = template_img.shape

    # 创建结果矩阵
    ncc_map = np.zeros((source_h - template_h + 1, source_w - template_w + 1))

    # 将图像转换为浮点型以进行计算
    source_img = source_img.astype(np.float32)
    template_img = template_img.astype(np.float32)

    # 计算模板的均值和标准差
    template_mean = np.mean(template_img)
    template_std = np.std(template_img)

    # 归一化模板
    template_normalized = (template_img - template_mean) / template_std

    # 对每个可能的位置计算NCC
    for y in range(ncc_map.shape[0]):
        for x in range(ncc_map.shape[1]):
            # 提取当前窗口
            window = source_img[y : y + template_h, x : x + template_w]

            # 计算窗口的均值和标准差
            window_mean = np.mean(window)
            window_std = np.std(window)

            # 避免除以零
            if window_std == 0:
                ncc_map[y, x] = 0
                continue

            # 归一化窗口
            window_normalized = (window - window_mean) / window_std

            # 计算NCC值
            ncc_value = np.mean(template_normalized * window_normalized)
            ncc_map[y, x] = ncc_value
    # =========================================================================================================
    return ncc_map


if __name__ == "__main__":
    source_path = "waldo.jpg"
    template_path = "template.jpg"

    # H, W, C (BGR)
    source_img = cv2.imread(source_path)
    template_img = cv2.imread(template_path)

    # change BGR to RGB
    source_img = cv2.cvtColor(source_img, cv2.COLOR_BGR2RGB)
    template_img = cv2.cvtColor(template_img, cv2.COLOR_BGR2RGB)

    # =========================================================================================================
    # 计算NCC匹配图
    ncc_map = NCC_map(source_img, template_img)

    # 找到最大匹配位置
    min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(ncc_map)
    top_left = max_loc
    bottom_right = (
        top_left[0] + template_img.shape[1],
        top_left[1] + template_img.shape[0],
    )

    # 将源图像转回BGR用于绘制
    source_img_bgr = cv2.cvtColor(source_img, cv2.COLOR_RGB2BGR)

    # 在源图像上绘制矩形框标记匹配位置
    cv2.rectangle(source_img_bgr, top_left, bottom_right, (0, 255, 0), 2)

    # 显示NCC匹配图
    cv2.imshow("NCC Map", ncc_map / np.max(ncc_map))  # 归一化以便显示

    # 显示带有匹配框的结果图像
    cv2.imshow("Template Matching Result", source_img_bgr)

    # 保存结果
    cv2.imwrite("ncc_map.jpg", (ncc_map / np.max(ncc_map) * 255).astype(np.uint8))
    cv2.imwrite("matching_result.jpg", source_img_bgr)

    cv2.waitKey(0)
    cv2.destroyAllWindows()
    # =========================================================================================================
