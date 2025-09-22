import os

import cv2
import matplotlib.pyplot as plt
import numpy as np

from problem1_sift.main import SIFT


class CustomMatch:
    """模拟OpenCV的DMatch类"""

    def __init__(self, queryIdx, trainIdx, distance):
        self.queryIdx = queryIdx  # 第一组描述符中的索引
        self.trainIdx = trainIdx  # 第二组描述符中的索引
        self.distance = distance  # 描述符之间的距离


class CustomBFMatcher:
    """自定义的暴力匹配器，模拟OpenCV的BFMatcher功能"""

    def __init__(self, normType="L2"):
        """
        初始化匹配器
        :param normType: 距离计算方式，'L2'为欧氏距离，'L1'为曼哈顿距离
        """
        self.normType = normType

    def _compute_distances(self, desc1, desc2):
        """
        计算两个描述符之间的距离
        :param desc1: 第一个描述符
        :param desc2: 第二个描述符
        :return: 距离值
        """
        if self.normType == "L1":
            return np.sum(np.abs(desc1 - desc2))
        else:  # 默认使用L2距离
            return np.sqrt(np.sum((desc1 - desc2) ** 2))

    def knnMatch(self, descriptors1, descriptors2, k=2):
        """
        对每个描述符找到k个最近邻
        :param descriptors1: 第一组描述符 shape: (n1, d)
        :param descriptors2: 第二组描述符 shape: (n2, d)
        :param k: 需要找到的最近邻数量
        :return: 匹配结果列表，每个元素包含k个最佳匹配
        """
        n1 = descriptors1.shape[0]
        n2 = descriptors2.shape[0]

        # 存储所有匹配结果
        all_matches = []

        # 对第一组中的每个描述符
        for i in range(n1):
            # 计算与第二组所有描述符的距离
            distances = np.zeros(n2)

            for j in range(n2):
                distances[j] = self._compute_distances(descriptors1[i], descriptors2[j])

            # 找到k个最小距离的索引
            k_best = min(k, n2)  # 确保k不超过可用描述符数量
            best_indices = np.argsort(distances)[:k_best]

            # 为每个最近邻创建匹配对象
            matches = [CustomMatch(i, idx, distances[idx]) for idx in best_indices]
            all_matches.append(matches)

        return all_matches

    def match(self, descriptors1, descriptors2):
        """
        找到每个描述符的最佳匹配
        :param descriptors1: 第一组描述符
        :param descriptors2: 第二组描述符
        :return: 匹配结果列表
        """
        matches = self.knnMatch(descriptors1, descriptors2, k=1)
        return [m[0] for m in matches]  # 返回每组中的第一个匹配


class OptimizedBFMatcher:
    """使用NumPy向量化操作的优化版本BFMatcher"""

    def __init__(self, normType="L2"):
        self.normType = normType

    def knnMatch(self, descriptors1, descriptors2, k=2):
        """
        使用向量化操作的kNN匹配
        """
        n1 = descriptors1.shape[0]
        n2 = descriptors2.shape[0]
        all_matches = []

        for i in range(n1):
            # 计算当前描述符与所有第二组描述符的距离
            if self.normType == "L1":
                # 曼哈顿距离
                distances = np.sum(np.abs(descriptors2 - descriptors1[i]), axis=1)
            else:
                # 欧氏距离
                distances = np.sqrt(
                    np.sum((descriptors2 - descriptors1[i]) ** 2, axis=1)
                )

            # 找到k个最小距离的索引
            k_best = min(k, n2)
            best_indices = np.argsort(distances)[:k_best]

            # 创建匹配对象
            matches = [CustomMatch(i, idx, distances[idx]) for idx in best_indices]
            all_matches.append(matches)

        return all_matches

    def match(self, descriptors1, descriptors2):
        matches = self.knnMatch(descriptors1, descriptors2, k=1)
        return [m[0] for m in matches]


class Stitch(SIFT):
    def __init__(self, **kwargs):
        """
        实现全景图拼接，使用RANSAC算法
        :param kwargs: SIFT的超参数，如sigma, blur ratio, border等
        """
        super().__init__(**kwargs)

    def find_homography_ransac(self, src_pts, dst_pts, max_iters=1000, threshold=5.0):
        """
        使用RANSAC找到最佳单应性矩阵
        :param src_pts: 源图像中的点
        :param dst_pts: 目标图像中的点
        :param max_iters: 最大RANSAC迭代次数
        :param threshold: 内点阈值
        :return: 单应性矩阵（从src映射到dst）和内点掩码
        """
        if len(src_pts) < 4:
            print(f"点数不足，RANSAC需要至少4个点: {len(src_pts)}")
            return None, None

        src_pts = src_pts.reshape(-1, 2)
        dst_pts = dst_pts.reshape(-1, 2)
        num_points = len(src_pts)

        best_inliers = 0
        best_H = None
        best_mask = np.zeros(num_points, dtype=np.uint8)

        for _ in range(max_iters):
            # 随机选择4个点
            indices = np.random.choice(num_points, 4, replace=False)
            src_sample = src_pts[indices]
            dst_sample = dst_pts[indices]

            try:
                # 使用这4个点计算单应性矩阵
                H = cv2.getPerspectiveTransform(
                    src_sample.astype(np.float32), dst_sample.astype(np.float32)
                )

                # 检查H是否有效
                if np.isinf(H).any() or np.isnan(H).any():
                    continue

                # 转换所有源点
                src_transformed = cv2.perspectiveTransform(
                    src_pts.reshape(-1, 1, 2).astype(np.float32), H
                ).reshape(-1, 2)

                # 计算距离
                distances = np.sqrt(np.sum((src_transformed - dst_pts) ** 2, axis=1))

                # 创建内点掩码
                mask = (distances < threshold).astype(np.uint8)
                inliers = np.sum(mask)

                # 如果更好，则更新
                if inliers > best_inliers:
                    best_inliers = inliers
                    best_H = H
                    best_mask = mask

                    # 如果足够好，提前结束
                    if inliers > 0.8 * num_points:
                        break

            except:
                # 跳过无效配置
                continue

        # 如果有足够好的单应性矩阵，使用所有内点进行优化
        if best_inliers >= 4:
            inlier_src_pts = src_pts[best_mask == 1]
            inlier_dst_pts = dst_pts[best_mask == 1]

            try:
                # 使用所有内点优化单应性矩阵
                if len(inlier_src_pts) > 4:
                    refined_H, _ = cv2.findHomography(
                        inlier_src_pts.reshape(-1, 1, 2).astype(np.float32),
                        inlier_dst_pts.reshape(-1, 1, 2).astype(np.float32),
                        0,  # 使用所有点，不使用RANSAC
                    )
                    if not (np.isinf(refined_H).any() or np.isnan(refined_H).any()):
                        best_H = refined_H
            except:
                # 如果优化失败，保持RANSAC找到的最佳单应性矩阵
                pass

        return best_H, best_mask.reshape(-1, 1)

    def stitch_img_lst(self, img_lst):
        """
        按顺序拼接图像列表，确保图片1在最左侧
        :param img_lst: 图像列表，图像形状为(height, width, channel)
        :return: 拼接后的全景图
        """
        if not img_lst or len(img_lst) < 2:
            print("需要至少两张图片进行拼接")
            return None

        # 保存所有变换后的图像和它们在全景图中的位置
        transformed_imgs = []
        positions = []

        # 第一张图片不需要变换，直接添加
        transformed_imgs.append(img_lst[0].copy())
        positions.append((0, 0))  # 第一张图片从(0,0)开始

        # 当前全景图的宽度（初始为第一张图片的宽度）
        current_width = img_lst[0].shape[1]
        current_height = img_lst[0].shape[0]

        # 对于每一对连续的图像
        for i in range(1, len(img_lst)):
            print(f"正在拼接图片 {i + 1}/{len(img_lst)}...")

            # 获取当前图片和前一张图片
            prev_img = img_lst[i - 1].copy()
            curr_img = img_lst[i].copy()

            # 提取关键点和描述符
            kp_prev, desc_prev = self.out(prev_img)
            kp_curr, desc_curr = self.out(curr_img)

            # 匹配描述符（从当前图片到前一张图片）
            bf = cv2.BFMatcher()
            matches = bf.knnMatch(desc_curr, desc_prev, k=2)

            # 应用比率测试
            good_matches = []
            for m, n in matches:
                if m.distance < 0.75 * n.distance:
                    good_matches.append(m)

            # 可视化匹配
            match_img = cv2.drawMatches(
                curr_img,
                kp_curr,
                prev_img,
                kp_prev,
                good_matches[:50],
                None,
                flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
            )
            plt.figure(figsize=(12, 6))
            plt.imshow(cv2.cvtColor(match_img, cv2.COLOR_BGR2RGB))
            plt.title(f"图片{i}与图片{i + 1}的特征匹配")
            plt.axis("off")
            plt.tight_layout()
            plt.show()

            # 提取匹配的关键点
            if len(good_matches) < 4:
                print(f"在图片{i}和图片{i + 1}之间未找到足够的匹配点")
                # 如果没有足够的匹配，就把当前图片放在前一张图片的右侧
                offset_x = current_width
                offset_y = 0

                # 更新总宽度
                current_width += curr_img.shape[1]
                current_height = max(current_height, curr_img.shape[0])

                # 添加图片和位置
                transformed_imgs.append(curr_img)
                positions.append((offset_x, offset_y))
                continue

            # 前一张图片中的点（目标）
            prev_pts = np.float32(
                [kp_prev[m.trainIdx].pt for m in good_matches]
            ).reshape(-1, 1, 2)
            # 当前图片中的点（源）
            curr_pts = np.float32(
                [kp_curr[m.queryIdx].pt for m in good_matches]
            ).reshape(-1, 1, 2)

            # 使用RANSAC查找单应性矩阵（将当前图片映射到前一张图片的坐标系）
            H, mask = self.find_homography_ransac(curr_pts, prev_pts)

            if H is None:
                print(f"无法在图片{i}和图片{i + 1}之间找到单应性矩阵")
                # 如果没有找到有效的单应性矩阵，就把当前图片放在前一张图片的右侧
                offset_x = current_width
                offset_y = 0

                # 更新总宽度
                current_width += curr_img.shape[1]
                current_height = max(current_height, curr_img.shape[0])

                # 添加图片和位置
                transformed_imgs.append(curr_img)
                positions.append((offset_x, offset_y))
                continue

            # 计算变换后图像的尺寸
            h_curr, w_curr = curr_img.shape[:2]
            corners_curr = np.array(
                [[0, 0], [0, h_curr], [w_curr, h_curr], [w_curr, 0]], dtype=np.float32
            ).reshape(-1, 1, 2)
            corners_curr_transformed = cv2.perspectiveTransform(corners_curr, H)

            # 找到变换后图像的边界
            x_min_curr, y_min_curr = corners_curr_transformed.min(axis=0).ravel()
            x_max_curr, y_max_curr = corners_curr_transformed.max(axis=0).ravel()

            # 计算偏移量，确保当前图片与前一张图片正确对齐
            # 添加额外的偏移以确保当前图片放在右侧
            offset_x = max(0, -x_min_curr)  # 确保左边界不是负数
            offset_y = max(0, -y_min_curr)  # 确保上边界不是负数

            # 调整单应性矩阵以包含偏移
            translation = np.array([[1, 0, offset_x], [0, 1, offset_y], [0, 0, 1]])
            H_adjusted = translation @ H

            # 计算变换后图像的新尺寸
            warped_width = int(max(x_max_curr, prev_img.shape[1]) + offset_x) + 1
            warped_height = int(max(y_max_curr, prev_img.shape[0]) + offset_y) + 1

            # 变换当前图片
            warped_img = cv2.warpPerspective(
                curr_img, H_adjusted, (warped_width, warped_height)
            )

            # 更新位置和图像
            transformed_imgs.append(warped_img)
            positions.append((0, 0))  # 变换后的图像已经包含了适当的偏移

            # 更新当前全景图的尺寸
            current_width = warped_width
            current_height = max(current_height, warped_height)

            # 可视化当前变换结果
            plt.figure(figsize=(15, 8))
            plt.imshow(cv2.cvtColor(warped_img, cv2.COLOR_BGR2RGB))
            plt.title(f"图片{i + 1}变换后的结果")
            plt.axis("off")
            plt.tight_layout()
            plt.show()

        # 创建最终全景图
        panorama = np.zeros((current_height, current_width, 3), dtype=np.uint8)

        # 逆序放置图像（从右到左），确保左侧图像覆盖右侧图像的重叠部分
        for i in range(len(transformed_imgs) - 1, -1, -1):
            img = transformed_imgs[i]
            x, y = positions[i]

            # 创建ROI
            h, w = img.shape[:2]
            roi = panorama[y : y + h, x : x + w]

            # 创建掩码（非黑色区域）
            mask = np.sum(img, axis=2) > 0

            # 更新ROI
            roi[mask] = img[mask]

        # 裁剪掉不必要的黑色区域
        gray = cv2.cvtColor(panorama, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 1, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(
            thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        if contours:
            # 找到包含所有内容的边界框
            x, y, w, h = cv2.boundingRect(cv2.merge([thresh, thresh, thresh]))
            panorama = panorama[y : y + h, x : x + w]

        # 显示最终结果
        plt.figure(figsize=(20, 10))
        plt.imshow(cv2.cvtColor(panorama, cv2.COLOR_BGR2RGB))
        plt.title("最终拼接全景图")
        plt.axis("off")
        plt.tight_layout()
        plt.show()

        return panorama


if __name__ == "__main__":
    # 建筑图像路径
    path = "problem4_stitch/building_image"
    img_lst = []

    # 按顺序加载所有建筑图像
    for i in range(1, 5):
        img_path = os.path.join(path, f"building_{i}.jpg")
        if os.path.exists(img_path):
            img = cv2.imread(img_path)
            if img is not None:
                print(f"已加载图片: {img_path}, 形状: {img.shape}")
                img_lst.append(img)
            else:
                print(f"无法加载图片: {img_path}")
        else:
            print(f"未找到图片: {img_path}")

    if len(img_lst) < 2:
        print("加载的图片不足。需要至少2张图片。")
    else:
        print(f"开始全景图拼接，共{len(img_lst)}张图片...")
        stitch = Stitch()
        panorama = stitch.stitch_img_lst(img_lst)

        # 保存最终全景图
        if panorama is not None:
            cv2.imwrite("building_panorama_fixed.png", panorama)
            print("全景图拼接成功完成！")
