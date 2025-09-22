import os

import cv2
import matplotlib.pyplot as plt
import numpy as np

from problem1_sift.main import SIFT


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

        # 创建最终全景图的序列，从左到右拼接（1→2→3→4）
        # 从第一张图片开始
        result = img_lst[0].copy()

        # 对于每一对连续的图像
        for i in range(1, len(img_lst)):
            print(f"正在拼接图片 {i + 1}/{len(img_lst)}...")

            # 获取当前图片
            img = img_lst[i].copy()

            # 提取关键点和描述符
            kp1, desc1 = self.out(result)  # 参考图像（左侧）
            kp2, desc2 = self.out(img)  # 待拼接图像（右侧）

            # 匹配描述符（从img到result，注意方向）
            bf = cv2.BFMatcher()
            matches = bf.knnMatch(desc2, desc1, k=2)  # 从右图到左图的方向

            # 应用比率测试
            good_matches = []
            for m, n in matches:
                if m.distance < 0.75 * n.distance:
                    good_matches.append(m)

            # 可视化匹配
            match_img = cv2.drawMatches(
                img,
                kp2,
                result,
                kp1,
                good_matches[:50],
                None,
                flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
            )
            plt.figure(figsize=(12, 6))
            plt.imshow(cv2.cvtColor(match_img, cv2.COLOR_BGR2RGB))
            plt.title(f"图片{i + 1}与已拼合图片的特征匹配")
            plt.axis("off")
            plt.tight_layout()
            plt.show()

            # 提取匹配的关键点
            if len(good_matches) < 4:
                print(f"在图片{i + 1}和参考图像之间未找到足够的匹配点，跳过")
                continue

            # 图片i+1中的点（源）
            src_pts = np.float32([kp2[m.queryIdx].pt for m in good_matches]).reshape(
                -1, 1, 2
            )
            # 参考图像中的点（目标）
            dst_pts = np.float32([kp1[m.trainIdx].pt for m in good_matches]).reshape(
                -1, 1, 2
            )

            # 使用RANSAC查找单应性矩阵（将当前图像映射到已有全景图）
            H, mask = self.find_homography_ransac(src_pts, dst_pts)

            if H is None:
                print(f"无法在图片{i + 1}和参考图像之间找到单应性矩阵，跳过")
                continue

            # 计算全景图尺寸
            h1, w1 = result.shape[:2]  # 参考图像尺寸
            h2, w2 = img.shape[:2]  # 当前图像尺寸

            # 获取两个图像的角点
            corners1 = np.array(
                [[0, 0], [0, h1], [w1, h1], [w1, 0]], dtype=np.float32
            ).reshape(-1, 1, 2)
            corners2 = np.array(
                [[0, 0], [0, h2], [w2, h2], [w2, 0]], dtype=np.float32
            ).reshape(-1, 1, 2)

            # 将img的角点转换到result的坐标系
            corners2_transformed = cv2.perspectiveTransform(corners2, H)

            # 组合所有角点以获取完整范围
            all_corners = np.concatenate((corners1, corners2_transformed), axis=0)

            # 找到最小和最大坐标
            x_min, y_min = np.int32(all_corners.min(axis=0).ravel() - 0.5)
            x_max, y_max = np.int32(all_corners.max(axis=0).ravel() + 0.5)

            # 调整单应性矩阵以适应偏移
            translation = np.array([[1, 0, -x_min], [0, 1, -y_min], [0, 0, 1]])
            H_adjusted = translation @ H

            # 创建全景图画布
            panorama_width = x_max - x_min
            panorama_height = y_max - y_min
            panorama = np.zeros((panorama_height, panorama_width, 3), dtype=np.uint8)

            # 将新图像变换到全景图上
            warped_img = cv2.warpPerspective(
                img, H_adjusted, (panorama_width, panorama_height)
            )

            # 将参考图像放置在全景图上
            offset_x = -x_min
            offset_y = -y_min
            panorama[offset_y : offset_y + h1, offset_x : offset_x + w1] = result

            # 创建变换图像的掩码
            gray_warped = cv2.cvtColor(warped_img, cv2.COLOR_BGR2GRAY)
            _, mask_warped = cv2.threshold(gray_warped, 1, 255, cv2.THRESH_BINARY)

            # 创建参考图像的掩码
            mask_ref = np.zeros((panorama_height, panorama_width), dtype=np.uint8)
            mask_ref[offset_y : offset_y + h1, offset_x : offset_x + w1] = 255

            # 找到重叠区域
            overlap = cv2.bitwise_and(mask_warped, mask_ref)

            # 创建用于重叠区域的混合掩码
            # 在重叠区域创建渐变过渡
            overlap_float = overlap.astype(np.float32) / 255.0

            # 计算距离变换以获取到图像边界的距离
            dt_warped = cv2.distanceTransform(mask_warped, cv2.DIST_L2, 3)
            dt_ref = cv2.distanceTransform(mask_ref, cv2.DIST_L2, 3)

            # 在重叠区域归一化距离变换
            dt_sum = np.zeros_like(dt_warped)
            mask_indices = overlap > 0
            dt_sum[mask_indices] = dt_warped[mask_indices] + dt_ref[mask_indices]

            # 避免除以零
            dt_sum[dt_sum == 0] = 1.0

            # 创建用于混合的权重图
            weight_warped = np.zeros_like(dt_warped)
            weight_ref = np.zeros_like(dt_ref)

            weight_warped[mask_indices] = dt_warped[mask_indices] / dt_sum[mask_indices]
            weight_ref[mask_indices] = dt_ref[mask_indices] / dt_sum[mask_indices]

            # 扩展维度以便与RGB进行元素级乘法
            weight_warped = np.repeat(weight_warped[:, :, np.newaxis], 3, axis=2)
            weight_ref = np.repeat(weight_ref[:, :, np.newaxis], 3, axis=2)

            # 为每个图像创建临时全景图
            panorama_warped = warped_img.copy()
            panorama_ref = np.zeros_like(warped_img)
            panorama_ref[offset_y : offset_y + h1, offset_x : offset_x + w1] = result

            # 在重叠区域混合
            blend_indices = overlap_float > 0
            if np.any(blend_indices):
                # 在重叠区域创建加权平均
                panorama = panorama_warped * weight_warped + panorama_ref * weight_ref

                # 在非重叠区域直接使用各自图像
                non_overlap_warped = (mask_warped > 0) & (overlap == 0)
                non_overlap_ref = (mask_ref > 0) & (overlap == 0)

                panorama[non_overlap_warped] = warped_img[non_overlap_warped]
                panorama[non_overlap_ref] = panorama_ref[non_overlap_ref]
            else:
                # 如果没有重叠，直接将图像并排放置
                panorama = np.where(
                    np.repeat(mask_ref[:, :, np.newaxis], 3, axis=2) > 0,
                    panorama_ref,
                    panorama_warped,
                )

            # 更新结果用于下一次迭代
            result = panorama

            # 可视化当前全景图
            plt.figure(figsize=(15, 10))
            plt.imshow(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
            plt.title(f"拼接图片{i + 1}后的全景图")
            plt.axis("off")
            plt.tight_layout()
            plt.show()

        # 返回最终全景图
        return result


if __name__ == "__main__":
    # 建筑图像路径
    path = "problem4_stitch/building_image"
    img_lst = []

    # 按顺序加载所有建筑图像（1→2→3→4）
    for i in range(1, 5):  # 假设有4张建筑图像，命名为1.png, 2.png等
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
            cv2.imwrite("building_panorama_sequential.png", panorama)

            # 显示最终结果
            plt.figure(figsize=(20, 10))
            plt.imshow(cv2.cvtColor(panorama, cv2.COLOR_BGR2RGB))
            plt.title("最终建筑全景图（从左到右：1→2→3→4）")
            plt.axis("off")
            plt.tight_layout()
            plt.savefig(
                "building_panorama_display_sequential.png", dpi=300, bbox_inches="tight"
            )
            plt.show()

            print("全景图拼接成功完成！")
