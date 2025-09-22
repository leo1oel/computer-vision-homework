import time

import cv2
import numpy as np


class Timer:
    """简单的计时器类，用于性能测量"""

    def __init__(self):
        self.start_time = time.time()
        self.status = 0

    def __call__(self):
        if self.status == 0:
            self.start_time = time.time()
            self.status = 1
        else:
            self.status = 0
            return time.time() - self.start_time


class SIFT:
    def __init__(
        self,
        num_octaves=5,
        num_scales_per_octave=7,
        base_sigma=1.6,
        match_threshold=0.9,
    ):
        """初始化SIFT检测器"""
        self.timer = Timer()
        self.num_octaves = num_octaves
        self.num_scales = num_scales_per_octave
        self.base_sigma = base_sigma
        self.k = 2 ** (1 / self.num_scales)
        self.sigmas = [self.base_sigma * (self.k**i) for i in range(self.num_scales)]
        self.match_threshold = match_threshold

    def _gaussian_blur(self, img, sigma):
        """应用高斯模糊"""
        return cv2.GaussianBlur(img, (0, 0), sigmaX=sigma, sigmaY=sigma)

    def _build_scale_space(self, base_img):
        """构建尺度空间的金字塔结构"""
        pyramid = []
        current_img = base_img

        for octave in range(self.num_octaves):
            # 存储当前组的差分高斯图像
            octave_images = []
            blurred_images = []

            # 为当前组生成模糊图像
            for sigma in self.sigmas:
                blurred_images.append(self._gaussian_blur(current_img, sigma))

            # 第一个级别是当前组的输入图像
            octave_images.append(current_img)

            # 计算并存储DoG图像
            for i in range(self.num_scales - 1):
                octave_images.append(blurred_images[i] - blurred_images[i + 1])

            # 添加到金字塔
            pyramid.append(np.array(octave_images))

            # 为下一组准备基础图像
            next_base_idx = self.num_scales - 3
            current_img = cv2.resize(
                blurred_images[next_base_idx],
                (current_img.shape[1] // 2, current_img.shape[0] // 2),
                interpolation=cv2.INTER_NEAREST,
            )

        return pyramid

    def _is_extremum(self, neighbors, threshold):
        """检查中心点是否为局部极值"""
        center = neighbors[1, 1, 1]
        if abs(center) < threshold:
            return False
        return (center > 0 and center >= np.max(neighbors)) or (
            center < 0 and center <= np.min(neighbors)
        )

    def _filter_edge_response(self, patch):
        """检查关键点是否为边缘响应"""
        # 计算Hessian矩阵分量
        center = patch[1, 1]
        Dxx = patch[1, 2] + patch[1, 0] - 2 * center
        Dyy = patch[2, 1] + patch[0, 1] - 2 * center
        Dxy = patch[0, 0] - patch[0, 1] - patch[1, 0] + patch[1, 1]

        # 计算Hessian的迹和行列式
        trace = Dxx + Dyy
        det = Dxx * Dyy - Dxy * Dxy

        # 避免除零
        if abs(det) < 1e-7:
            return False

        # 边缘响应检查
        edge_threshold = 10.0
        ratio = trace * trace / det
        if abs(ratio) > edge_threshold or abs(trace / det) > edge_threshold:
            return False

        return True

    def _orientation_histogram(self, angles, magnitudes, bins=36, offset=0):
        """计算梯度方向直方图"""
        hist = np.zeros(bins)
        bin_width = 360 / bins

        # 累积直方图
        for angle, magnitude in zip(angles, magnitudes):
            bin_idx = int(((angle + offset) % 360) / bin_width)
            hist[bin_idx] += magnitude

        # 平滑直方图
        smoothed = np.zeros(bins)
        for i in range(bins):
            smoothed[i] = (
                6 * hist[i]
                + 4 * (hist[(i - 1) % bins] + hist[(i + 1) % bins])
                + hist[(i - 2) % bins]
                + hist[(i + 2) % bins]
            ) / 16

        return smoothed

    def _extract_keypoint_orientations(self, x, y, img, octave_idx, scale_idx):
        """提取关键点方向"""
        bins = 36
        scale = self.sigmas[scale_idx]
        radius = int(round(3 * scale))

        # 计算梯度
        dx = (
            img[x - radius + 1 : x + radius + 2, y - radius : y + radius + 1]
            - img[x - radius - 1 : x + radius, y - radius : y + radius + 1]
        )
        dy = (
            img[x - radius : x + radius + 1, y - radius + 1 : y + radius + 2]
            - img[x - radius : x + radius + 1, y - radius - 1 : y + radius]
        )
        angles = np.degrees(np.arctan2(dy, dx)) % 360

        # 应用高斯权重
        g_range = np.arange(-radius, radius + 1)
        gaussian = np.exp(-(g_range**2) / (2 * scale**2))
        gaussian /= np.sum(gaussian)
        gaussian_weights = np.outer(gaussian, gaussian)

        magnitudes = np.sqrt(dx * dx + dy * dy) * gaussian_weights

        # 计算直方图并找到峰值
        histogram = self._orientation_histogram(
            angles.flatten(), magnitudes.flatten(), bins
        )
        max_val = np.max(histogram)
        peak_ratio = 0.8
        keypoints = []

        # 找出所有主要方向
        for i in range(bins):
            if (
                histogram[i] > histogram[i - 1]
                and histogram[i] > histogram[(i + 1) % bins]
                and histogram[i] >= peak_ratio * max_val
            ):
                orientation = i * 360 / bins
                keypoint = (
                    x * (2**octave_idx),
                    y * (2**octave_idx),
                    scale * (2**octave_idx),
                    orientation,
                )
                keypoints.append(keypoint)

        return keypoints

    def _compute_descriptor(self, x, y, img, scale_idx, orientation):
        """计算SIFT描述符"""
        # 方向角的三角函数
        cos_angle = np.cos(np.deg2rad(orientation))
        sin_angle = np.sin(np.deg2rad(orientation))

        # 设置描述符窗口
        scale = self.sigmas[scale_idx]
        radius = int(round(6 * scale))
        dx = np.zeros((2 * radius + 1, 2 * radius + 1))
        dy = np.zeros((2 * radius + 1, 2 * radius + 1))

        # 高斯权重
        g_range = np.arange(-radius, radius + 1)
        gaussian = np.exp(-(g_range**2) / (4 * radius**2))
        gaussian /= np.sum(gaussian)
        gaussian_weights = np.outer(gaussian, gaussian)

        # 计算旋转后坐标的梯度
        for i in range(-radius, radius + 1):
            for j in range(-radius, radius + 1):
                # 旋转坐标
                x_rot = i * cos_angle + j * sin_angle + x
                y_rot = i * sin_angle - j * cos_angle + y

                x_rot = int(round(x_rot))
                y_rot = int(round(y_rot))

                # 跳过边界外的点
                if (
                    x_rot <= 0
                    or x_rot >= img.shape[0] - 1
                    or y_rot <= 0
                    or y_rot >= img.shape[1] - 1
                ):
                    continue

                # 计算梯度
                dx[i + radius, j + radius] = (
                    img[x_rot + 1, y_rot] - img[x_rot - 1, y_rot]
                ) / 2
                dy[i + radius, j + radius] = (
                    img[x_rot, y_rot + 1] - img[x_rot, y_rot - 1]
                ) / 2

        # 计算梯度方向和幅值
        angles = np.degrees(np.arctan2(dy, dx)) % 360
        magnitudes = np.sqrt(dx * dx + dy * dy) * gaussian_weights

        # 将描述符区域分为4x4块
        splits = [0, radius // 2, radius, radius * 3 // 2, 2 * radius + 1]
        descriptor = []

        # 为每个块计算8方向直方图
        for i in range(4):
            for j in range(4):
                block_angles = angles[
                    splits[i] : splits[i + 1], splits[j] : splits[j + 1]
                ].flatten()
                block_magnitudes = magnitudes[
                    splits[i] : splits[i + 1], splits[j] : splits[j + 1]
                ].flatten()
                hist = self._orientation_histogram(
                    block_angles, block_magnitudes, 8, -orientation
                )
                descriptor.append(hist)

        # 合并所有块的直方图
        descriptor = np.concatenate(descriptor)

        # 归一化和阈值处理以提高鲁棒性
        norm = np.linalg.norm(descriptor)
        if norm > 0:
            descriptor /= norm

        # 限制大值以减少光照变化的影响
        descriptor[descriptor > 0.2] = 0.2

        # 再次归一化
        descriptor /= np.linalg.norm(descriptor)

        return descriptor

    def out(self, img):
        """执行SIFT算法，返回关键点和描述符"""
        img = img.astype(np.float32)
        pyramid = self._build_scale_space(img)

        keypoints = []
        descriptors = []

        # 在尺度空间中查找关键点
        for octave_idx, octave in enumerate(pyramid):
            H, W = octave[0].shape

            for scale_idx in range(1, self.num_scales - 2):
                # 边界保护
                border = int(4 * self.sigmas[scale_idx] + 1)

                # 搜索每个像素点
                for x in range(border, H - border):
                    for y in range(border, W - border):
                        # 检查是否是特征点
                        if self._is_extremum(
                            octave[
                                scale_idx - 1 : scale_idx + 2,
                                x - 1 : x + 2,
                                y - 1 : y + 2,
                            ],
                            1,
                        ) and self._filter_edge_response(
                            octave[scale_idx, x - 1 : x + 2, y - 1 : y + 2]
                        ):
                            # 提取此点的方向
                            new_keypoints = self._extract_keypoint_orientations(
                                x, y, octave[scale_idx], octave_idx, scale_idx
                            )

                            # 添加找到的关键点
                            keypoints.extend(new_keypoints)

                            # 为每个方向计算描述符
                            for kp in new_keypoints:
                                descriptors.append(
                                    self._compute_descriptor(
                                        x, y, octave[scale_idx], scale_idx, kp[3]
                                    )
                                )

        return keypoints, descriptors

    def vis(self, img):
        """可视化图像中的关键点"""
        # 转换为灰度图
        if len(img.shape) == 3 and img.shape[2] == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            vis_img = img.copy()  # 保留彩色图像用于可视化
        else:
            gray = img.copy()
            vis_img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

        gray = gray.astype(np.float32)
        vis_img = vis_img.astype(np.uint8)

        # 获取关键点
        keypoints, _ = self.out(gray)
        print(f"Detected {len(keypoints)} SIFT keypoints")

        # 创建一个叠加层用于绘制关键点，这样可以控制透明度
        overlay = vis_img.copy()

        # 获取所有关键点的尺度，用于归一化
        scales = [kp[2] for kp in keypoints]
        if scales:
            min_scale, max_scale = min(scales), max(scales)
            scale_range = max_scale - min_scale if max_scale > min_scale else 1
        else:
            min_scale, scale_range = 0, 1

        # 绘制每个关键点
        for kp in keypoints:
            y, x, scale, orientation = kp
            x, y = int(x), int(y)
            radius = int(max(2, scale))

            # 根据尺度大小计算颜色 (HSV色彩空间: 小尺度=蓝色，大尺度=红色)
            normalized_scale = (
                (scale - min_scale) / scale_range if scale_range > 0 else 0.5
            )
            hue = int(240 - normalized_scale * 240)  # 从蓝(240)到红(0)
            hsv_color = np.uint8([[[hue, 255, 255]]])
            rgb_color = cv2.cvtColor(hsv_color, cv2.COLOR_HSV2BGR)[0][0]
            color = tuple(map(int, rgb_color))

            # 绘制表示尺度的圆
            cv2.circle(overlay, (x, y), radius, color, 2)

            # 绘制方向线，用白色表示
            if orientation is not None:
                end_x = int(x + radius * np.cos(np.deg2rad(orientation)))
                end_y = int(y + radius * np.sin(np.deg2rad(orientation)))
                cv2.line(overlay, (x, y), (end_x, end_y), (255, 255, 255), 2)

            # 绘制中心点
            cv2.circle(overlay, (x, y), 2, (0, 0, 0), -1)
            cv2.circle(overlay, (x, y), 1, (255, 255, 255), -1)

        # 将叠加层与原图像混合
        alpha = 0.7  # 透明度
        cv2.addWeighted(overlay, alpha, vis_img, 1 - alpha, 0, vis_img)

        # 不再添加信息文本和图例
        return vis_img

    def match(self, img1, img2):
        """匹配两幅图像中的关键点"""
        # 保存原始图像用于可视化
        original_img1 = img1.copy()
        original_img2 = img2.copy()

        # 转换为灰度图
        if len(img1.shape) == 3 and img1.shape[2] == 3:
            gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
        else:
            gray1 = img1.copy()

        if len(img2.shape) == 3 and img2.shape[2] == 3:
            gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
        else:
            gray2 = img2.copy()

        # 转换为浮点类型
        gray1 = gray1.astype(np.float32)
        gray2 = gray2.astype(np.float32)

        # 计时并检测关键点
        self.timer()
        keypoints1, descriptors1 = self.out(gray1)
        keypoints2, descriptors2 = self.out(gray2)
        print(f"Image 1: Detected {len(keypoints1)} keypoints")
        print(f"Image 2: Detected {len(keypoints2)} keypoints")
        print("Keypoint detection time:", self.timer())

        # 检查是否有足够的关键点
        if not keypoints1 or not keypoints2:
            print("Not enough keypoints found in one or both images")
            return None

        # 转换描述符为numpy数组
        descriptors1 = np.array(descriptors1)
        descriptors2 = np.array(descriptors2)

        # 匹配描述符
        matches = []
        match_distances = []  # 存储匹配的距离

        for i, desc1 in enumerate(descriptors1):
            # 计算当前描述符与所有其他描述符的距离
            distances = np.linalg.norm(descriptors2 - desc1, axis=1)

            # 需要至少两个最近邻用于比例测试
            if len(distances) < 2:
                continue

            # 找到两个最小距离的索引
            sorted_idx = np.argsort(distances)
            best_idx, second_best_idx = sorted_idx[0], sorted_idx[1]

            # 获取距离值
            best_dist = distances[best_idx]
            second_best_dist = distances[second_best_idx]

            # Lowe比例测试
            if second_best_dist == 0:  # 避免除零
                continue
            if best_dist < self.match_threshold * second_best_dist:
                matches.append((i, best_idx))
                match_distances.append(best_dist)  # 记录匹配距离

        print(f"Found {len(matches)} matches after ratio test")

        # 如果没有找到匹配，返回None
        if not matches:
            print("No matches found")
            return None

        # 根据距离对匹配排序（这有助于显示最佳匹配）
        matches_with_dist = [(m, d) for m, d in zip(matches, match_distances)]
        matches_with_dist.sort(key=lambda x: x[1])  # 按距离排序
        sorted_matches = [m for m, _ in matches_with_dist]

        # 获取匹配的最小和最大距离，用于颜色映射
        min_dist = min(match_distances)
        max_dist = max(match_distances)
        dist_range = max_dist - min_dist if max_dist > min_dist else 1

        # 可视化匹配
        h1, w1 = original_img1.shape[:2]
        h2, w2 = original_img2.shape[:2]

        # 设置输出图像的大小，考虑垫片区域
        padding = 50  # 两图之间的间隔
        vis_height = max(h1, h2)
        vis_width = w1 + w2 + padding

        # 确保图像是BGR格式
        if len(original_img1.shape) == 2 or original_img1.shape[2] == 1:
            vis_img1 = cv2.cvtColor(original_img1.astype(np.uint8), cv2.COLOR_GRAY2BGR)
        else:
            vis_img1 = original_img1.astype(np.uint8)

        if len(original_img2.shape) == 2 or original_img2.shape[2] == 1:
            vis_img2 = cv2.cvtColor(original_img2.astype(np.uint8), cv2.COLOR_GRAY2BGR)
        else:
            vis_img2 = original_img2.astype(np.uint8)

        # 创建可视化图像（带灰色背景）
        vis_match_img = (
            np.ones((vis_height, vis_width, 3), dtype=np.uint8) * 220
        )  # 浅灰色
        vis_match_img[:h1, :w1] = vis_img1
        vis_match_img[:h2, w1 + padding : w1 + padding + w2] = vis_img2

        # 在两图之间的空白区域绘制垂直标记线
        cv2.line(
            vis_match_img,
            (w1 + padding // 2, 0),
            (w1 + padding // 2, vis_height),
            (180, 180, 180),
            2,
        )

        # 限制显示的匹配数量并优先显示最佳匹配
        max_matches = 50
        if len(sorted_matches) > max_matches:
            display_matches = sorted_matches[:max_matches]  # 取最佳的max_matches个匹配
            print(
                f"Visualizing top {max_matches} matches (of {len(sorted_matches)} total)"
            )
        else:
            display_matches = sorted_matches
            print(f"Visualizing all {len(sorted_matches)} matches")

        # 创建覆盖层以便应用透明度
        overlay = vis_match_img.copy()

        # 绘制匹配
        for idx, (idx1, idx2) in enumerate(display_matches):
            kp1 = keypoints1[idx1]
            kp2 = keypoints2[idx2]

            # 提取坐标
            pt1 = (int(kp1[1]), int(kp1[0]))
            pt2 = (int(kp2[1]) + w1 + padding, int(kp2[0]))

            # 计算匹配距离对应的颜色（好的匹配是绿色，较差的匹配偏红色）
            match_dist = match_distances[matches.index((idx1, idx2))]
            norm_dist = (match_dist - min_dist) / dist_range

            # 使用HSV色彩空间 (120=绿色 -> 0=红色)
            hue = int(120 * (1 - norm_dist))
            hsv_color = np.uint8([[[hue, 255, 255]]])
            rgb_color = cv2.cvtColor(hsv_color, cv2.COLOR_HSV2BGR)[0][0]
            color = tuple(map(int, rgb_color))

            # 设置线条宽度，更好的匹配使用更粗的线
            line_width = max(1, int(3 * (1 - norm_dist) + 1))

            # 绘制连接线（使用颜色渐变）
            draw_line_with_gradient(overlay, pt1, pt2, color, line_width)

            # 在关键点处绘制圆
            center_color = (0, 0, 0)  # 黑色边框
            cv2.circle(overlay, pt1, 5, center_color, 2)
            cv2.circle(overlay, pt1, 4, color, -1)
            cv2.circle(overlay, pt2, 5, center_color, 2)
            cv2.circle(overlay, pt2, 4, color, -1)

        # 将叠加层与原图像混合
        alpha = 0.8  # 透明度
        cv2.addWeighted(overlay, alpha, vis_match_img, 1 - alpha, 0, vis_match_img)

        # 不再添加文本和图例
        return vis_match_img


def draw_line_with_gradient(img, pt1, pt2, color, thickness=1):
    """绘制带有渐变色彩的线条"""
    # 计算线条的长度和方向
    dx, dy = pt2[0] - pt1[0], pt2[1] - pt1[1]
    distance = np.sqrt(dx * dx + dy * dy)

    if distance < 1:  # 防止除零
        cv2.line(img, pt1, pt2, color, thickness)
        return

    # 沿线分成多个段
    num_segments = max(int(distance / 5), 10)
    r, g, b = color

    for i in range(num_segments):
        start_ratio = i / num_segments
        end_ratio = (i + 1) / num_segments

        # 渐变点坐标
        x1 = int(pt1[0] + dx * start_ratio)
        y1 = int(pt1[1] + dy * start_ratio)
        x2 = int(pt1[0] + dx * end_ratio)
        y2 = int(pt1[1] + dy * end_ratio)

        # 根据位置调整透明度
        alpha = 0.6 + 0.4 * np.sin(np.pi * start_ratio)  # 中间段更明显
        segment_color = (int(b * alpha), int(g * alpha), int(r * alpha))

        cv2.line(img, (x1, y1), (x2, y2), segment_color, thickness)


if __name__ == "__main__":
    # 确保图像路径相对于此脚本正确
    img_path = "school_gate.jpeg"

    try:
        img = cv2.imread(img_path)
        if img is None:
            raise FileNotFoundError(f"Image not found at path {img_path}")
    except Exception as e:
        print(f"Error loading image: {e}")
        exit()

    # 使用合理的匹配阈值
    sift = SIFT(match_threshold=0.75)

    print("Processing original image...")
    vis_features_orig = sift.vis(img)
    if vis_features_orig is not None:
        cv2.imwrite("sift_features_orig.jpg", vis_features_orig)
        print("Original feature visualization saved to sift_features_orig.jpg")
    else:
        print("Original image feature visualization failed")

    # 创建变换后的图像用于匹配
    rows, cols = img.shape[:2]
    center = (cols // 2, rows // 2)
    scale = 0.9  # 略微缩小
    angle = 15  # 旋转
    M = cv2.getRotationMatrix2D(center, angle, scale)
    # 添加一些平移
    M[0, 2] += cols * 0.05
    M[1, 2] += rows * 0.05
    transformed_img = cv2.warpAffine(
        img, M, (cols, rows), borderMode=cv2.BORDER_REPLICATE
    )
    cv2.imwrite("sift_transformed_img.jpg", transformed_img)
    print("Transformed image saved to sift_transformed_img.jpg")

    print("Processing transformed image...")
    vis_features_transformed = sift.vis(transformed_img)
    if vis_features_transformed is not None:
        cv2.imwrite("sift_features_transformed.jpg", vis_features_transformed)
        print(
            "Transformed feature visualization saved to sift_features_transformed.jpg"
        )
    else:
        print("Transformed image feature visualization failed")

    print("Matching original and transformed images...")
    match_img = sift.match(img, transformed_img)
    if match_img is not None:
        cv2.imwrite("sift_matches.jpg", match_img)
        print("Match visualization saved to sift_matches.jpg")
    else:
        print("Matching failed or no output image generated")

    print("SIFT demonstration completed")
