import os

import cv2
import matplotlib.pyplot as plt
import numpy as np

from problem1_sift.main import SIFT


class Stitch(SIFT):
    def __init__(self, **kwargs):
        """
        实现基于RANSAC的全景图拼接
        :param kwargs: SIFT的其他超参数，如sigma、模糊率、边界宽度等
        """
        super().__init__(**kwargs)

    def find_homography_ransac(self, src_pts, dst_pts, max_iters=1000, threshold=5.0):
        """
        使用RANSAC寻找最优单应性变换
        :param src_pts: 源点（来自要变换的图像）
        :param dst_pts: 目标点（来自参考图像）
        :param max_iters: RANSAC最大迭代次数
        :param threshold: 内点阈值
        :return: 单应性矩阵（将src映射到dst），内点掩码
        """
        if len(src_pts) < 4:
            print(f"RANSAC所需点的数量不足: {len(src_pts)}")
            return None, None

        # 确保点的形状正确
        src_pts = src_pts.reshape(-1, 2)
        dst_pts = dst_pts.reshape(-1, 2)
        num_points = len(src_pts)

        best_inliers = 0
        best_H = None
        best_mask = np.zeros(num_points, dtype=np.uint8)

        # RANSAC迭代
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

                # 变换所有源点
                src_transformed = cv2.perspectiveTransform(
                    src_pts.reshape(-1, 1, 2).astype(np.float32), H
                ).reshape(-1, 2)

                # 计算距离
                distances = np.sqrt(np.sum((src_transformed - dst_pts) ** 2, axis=1))

                # 创建内点掩码
                mask = (distances < threshold).astype(np.uint8)
                inliers = np.sum(mask)

                # 如果找到更好的结果则更新
                if inliers > best_inliers:
                    best_inliers = inliers
                    best_H = H
                    best_mask = mask

                    # 如果内点足够多，提前终止
                    if inliers > 0.8 * num_points:
                        break

            except:
                # 跳过无效配置
                continue

        # 如果找到了好的单应性变换，使用所有内点进行精炼
        if best_inliers >= 4:
            inlier_src_pts = src_pts[best_mask == 1]
            inlier_dst_pts = dst_pts[best_mask == 1]

            try:
                # 使用所有内点精炼单应性变换
                if len(inlier_src_pts) > 4:
                    refined_H, _ = cv2.findHomography(
                        inlier_src_pts.reshape(-1, 1, 2).astype(np.float32),
                        inlier_dst_pts.reshape(-1, 1, 2).astype(np.float32),
                        0,  # 使用所有点，不再使用RANSAC
                    )
                    if not (np.isinf(refined_H).any() or np.isnan(refined_H).any()):
                        best_H = refined_H
            except:
                # 如果精炼失败，保留RANSAC找到的最佳单应性变换
                pass

        return best_H, best_mask.reshape(-1, 1)

    def stitch_img_lst(self, img_lst):
        """
        按顺序拼接图片列表（按顺序1→2→3→4）
        :param img_lst: 图片列表，每张图片的形状为(height, width, channel)
        :return: 拼接后的全景图
        """
        if not img_lst or len(img_lst) < 2:
            print("需要至少两张图片来拼接")
            return None

        # 存储所有的全景图中间结果，从第一张图片开始
        panorama = img_lst[0].copy()

        # 可视化第一张图片
        plt.figure(figsize=(10, 8))
        plt.imshow(cv2.cvtColor(panorama, cv2.COLOR_BGR2RGB))
        plt.title("起始图片 (图片1)")
        plt.axis("off")
        plt.tight_layout()
        plt.show()

        # 按顺序处理每张图片
        for i in range(1, len(img_lst)):
            print(f"正在拼接图片 {i} 和 图片 {i + 1}")

            # 当前图片
            current_img = img_lst[i].copy()

            # 提取关键点和描述符
            kp_panorama, desc_panorama = self.out(panorama)  # 当前全景图
            kp_current, desc_current = self.out(current_img)  # 要添加的图片

            # 匹配描述符 (从current到panorama)
            bf = cv2.BFMatcher()
            matches = bf.knnMatch(desc_current, desc_panorama, k=2)

            # 应用比率测试
            good_matches = []
            for m, n in matches:
                if m.distance < 0.75 * n.distance:
                    good_matches.append(m)

            # 可视化匹配
            match_img = cv2.drawMatches(
                current_img,
                kp_current,
                panorama,
                kp_panorama,
                good_matches[:50],
                None,
                flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
            )

            plt.figure(figsize=(12, 6))
            plt.imshow(cv2.cvtColor(match_img, cv2.COLOR_BGR2RGB))
            plt.title(f"图片{i + 1}和当前全景图之间的特征匹配")
            plt.axis("off")
            plt.tight_layout()
            plt.show()

            # 提取匹配的关键点
            if len(good_matches) < 4:
                print(f"图片{i + 1}和当前全景图之间找不到足够的匹配点，跳过")
                continue

            # 从current_img提取点 (源)
            src_pts = np.float32(
                [kp_current[m.queryIdx].pt for m in good_matches]
            ).reshape(-1, 1, 2)
            # 从panorama提取点 (目标)
            dst_pts = np.float32(
                [kp_panorama[m.trainIdx].pt for m in good_matches]
            ).reshape(-1, 1, 2)

            # 使用RANSAC查找单应性变换 (从current_img到panorama)
            H, mask = self.find_homography_ransac(src_pts, dst_pts)

            if H is None:
                print(f"无法在图片{i + 1}和当前全景图之间找到单应性变换，跳过")
                continue

            # 计算全景图尺寸
            h_panorama, w_panorama = panorama.shape[:2]  # 当前全景图尺寸
            h_current, w_current = current_img.shape[:2]  # 当前图片尺寸

            # 获取两张图片的角点
            corners_panorama = np.array(
                [[0, 0], [0, h_panorama], [w_panorama, h_panorama], [w_panorama, 0]],
                dtype=np.float32,
            ).reshape(-1, 1, 2)
            corners_current = np.array(
                [[0, 0], [0, h_current], [w_current, h_current], [w_current, 0]],
                dtype=np.float32,
            ).reshape(-1, 1, 2)

            # 将当前图片的角点变换到全景图坐标系
            corners_current_transformed = cv2.perspectiveTransform(corners_current, H)

            # 合并所有角点获取全景图完整范围
            all_corners = np.concatenate(
                (corners_panorama, corners_current_transformed), axis=0
            )

            # 找到最小和最大坐标
            x_min, y_min = np.int32(all_corners.min(axis=0).ravel() - 0.5)
            x_max, y_max = np.int32(all_corners.max(axis=0).ravel() + 0.5)

            # 调整单应性变换以适应偏移
            translation = np.array([[1, 0, -x_min], [0, 1, -y_min], [0, 0, 1]])
            H_adjusted = translation @ H

            # 创建全景图画布
            new_panorama_width = x_max - x_min
            new_panorama_height = y_max - y_min
            new_panorama = np.zeros(
                (new_panorama_height, new_panorama_width, 3), dtype=np.uint8
            )

            # 将当前图片变换到全景图上
            warped_current = cv2.warpPerspective(
                current_img, H_adjusted, (new_panorama_width, new_panorama_height)
            )

            # 将现有的全景图放置到新画布上
            offset_x = -x_min
            offset_y = -y_min

            # 处理偏移可能为负的情况
            panorama_region = new_panorama[
                max(0, offset_y) : min(new_panorama_height, offset_y + h_panorama),
                max(0, offset_x) : min(new_panorama_width, offset_x + w_panorama),
            ]

            panorama_piece = panorama[
                max(0, -offset_y) : min(h_panorama, new_panorama_height - offset_y),
                max(0, -offset_x) : min(w_panorama, new_panorama_width - offset_x),
            ]

            if panorama_region.shape == panorama_piece.shape:
                panorama_region[:] = panorama_piece

            # 创建掩码
            gray_warped = cv2.cvtColor(warped_current, cv2.COLOR_BGR2GRAY)
            _, mask_warped = cv2.threshold(gray_warped, 1, 255, cv2.THRESH_BINARY)

            mask_panorama = np.zeros(
                (new_panorama_height, new_panorama_width), dtype=np.uint8
            )
            if panorama_region.shape == panorama_piece.shape:
                mask_panorama[
                    max(0, offset_y) : min(new_panorama_height, offset_y + h_panorama),
                    max(0, offset_x) : min(new_panorama_width, offset_x + w_panorama),
                ] = 255

            # 找到重叠区域
            overlap = cv2.bitwise_and(mask_warped, mask_panorama)

            # 为重叠区域创建渐变过渡
            # 计算到图像边界的距离变换
            dt_warped = cv2.distanceTransform(mask_warped, cv2.DIST_L2, 3)
            dt_panorama = cv2.distanceTransform(mask_panorama, cv2.DIST_L2, 3)

            # 在重叠区域归一化距离变换
            overlap_indices = overlap > 0

            if np.any(overlap_indices):
                # 创建权重
                dt_sum = dt_warped[overlap_indices] + dt_panorama[overlap_indices]

                # 避免除以零
                dt_sum[dt_sum == 0] = 1.0

                weight_warped = np.zeros_like(dt_warped)
                weight_panorama = np.zeros_like(dt_panorama)

                weight_warped[overlap_indices] = dt_panorama[overlap_indices] / dt_sum
                weight_panorama[overlap_indices] = dt_warped[overlap_indices] / dt_sum

                # 扩展维度用于与RGB相乘
                weight_warped = np.repeat(weight_warped[:, :, np.newaxis], 3, axis=2)
                weight_panorama = np.repeat(
                    weight_panorama[:, :, np.newaxis], 3, axis=2
                )

                # 在重叠区域进行加权平均
                new_panorama = (
                    warped_current * weight_warped + new_panorama * weight_panorama
                )

                # 将非重叠区域直接从各自图像复制
                non_overlap_warped = (mask_warped > 0) & (overlap == 0)
                non_overlap_panorama = (mask_panorama > 0) & (overlap == 0)

                new_panorama[non_overlap_warped] = warped_current[non_overlap_warped]
                new_panorama[non_overlap_panorama] = new_panorama[non_overlap_panorama]
            else:
                # 如果没有重叠，直接拼接图像
                mask_warped_3d = np.repeat(mask_warped[:, :, np.newaxis], 3, axis=2)
                new_panorama = np.where(
                    mask_warped_3d > 0, warped_current, new_panorama
                )

            # 更新全景图用于下一次迭代
            panorama = new_panorama.astype(np.uint8)

            # 可视化当前全景图
            plt.figure(figsize=(15, 10))
            plt.imshow(cv2.cvtColor(panorama, cv2.COLOR_BGR2RGB))
            plt.title(f"添加图片{i + 1}后的全景图")
            plt.axis("off")
            plt.tight_layout()
            plt.show()

        # 返回最终全景图
        return panorama


if __name__ == "__main__":
    # 建筑图片路径
    path = "problem4_stitch/building_image"
    img_lst = []

    # 按顺序加载所有建筑图片
    for i in range(1, 5):  # 假设有4张建筑图片，命名为1.png, 2.png, 3.png, 4.png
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
        print("加载的图片不足。至少需要2张图片。")
    else:
        print(f"开始全景图拼接，共{len(img_lst)}张图片...")
        stitch = Stitch()
        panorama = stitch.stitch_img_lst(img_lst)

        # 保存最终全景图
        if panorama is not None:
            cv2.imwrite("building_panorama_sequential.png", panorama)

            # 显示最终结果
            plt.figure(figsize=(20, 10))
            plt.imshow(cv2.cvtColor(panorama, cv2.COLOR_BGR2RGB))
            plt.title("最终建筑全景图（按顺序1→2→3→4拼接）")
            plt.axis("off")
            plt.tight_layout()
            plt.savefig(
                "building_panorama_display_sequential.png", dpi=300, bbox_inches="tight"
            )
            plt.show()

            print("全景图拼接成功完成！")
