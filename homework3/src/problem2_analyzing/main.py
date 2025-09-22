import os
import traceback
from glob import glob

import cv2
import matplotlib.pyplot as plt
import numpy as np
import scipy.io as sio


def img_depth(disparity: np.ndarray, f: float, baseline: float):
    """
    calculate the image depth from the disparity
    :param disparity: a np.ndarray, shape: (n, m, 1)
    :param f: focal length, type: float
    :param baseline: type: float
    :return: depth matrix, type: np.ndarray, shape: (n, m, 1)
    """
    # Convert to float if not already
    if disparity.dtype != np.float32:
        disparity = disparity.astype(np.float32)

    # Create a mask for valid disparity values (greater than 0)
    mask = disparity > 0

    # Initialize depth map
    depth = np.zeros_like(disparity, dtype=np.float32)

    # Calculate depth where disparity is valid
    depth[mask] = (f * baseline) / disparity[mask]

    return depth


def draw_bbox(img, actual_dets):  # 参数名改为 actual_dets
    """
    draw the 2D bounding boxes on the image
    :param img: the image array, type: np.ndarray
    :param actual_dets: the actual detection information array: shape (num_detections, >=4)
                        [[x_left,y_top,x_right,y_bottom,id?,score?], ...]
    :return:
    """
    img_copy = img.copy()

    # actual_dets 应该是形状为 (num_detections, num_features) 的 2D NumPy 数组
    if not isinstance(actual_dets, np.ndarray) or actual_dets.ndim != 2:
        print(
            f"  Warning: draw_bbox received invalid data type/shape: {type(actual_dets)}, shape={getattr(actual_dets, 'shape', 'N/A')}"
        )
        return img_copy  # 返回原始图像副本

    for i, det_row in enumerate(actual_dets):  # 遍历检测框的每一行
        try:
            # 直接从行中提取坐标 (假设前4个是坐标)
            if len(det_row) < 4:
                print(
                    f"  Skipping drawing bbox for detection row {i}: not enough data (<4). Data: {det_row}"
                )
                continue

            x_left = float(det_row[0])
            y_top = float(det_row[1])
            x_right = float(det_row[2])
            y_bottom = float(det_row[3])

            # 转换为整数用于绘制
            x_left_int, y_top_int = int(x_left), int(y_top)
            x_right_int, y_bottom_int = int(x_right), int(y_bottom)

            # 绘制边界框
            cv2.rectangle(
                img_copy,
                (x_left_int, y_top_int),
                (x_right_int, y_bottom_int),
                (0, 255, 0),
                2,
            )

            # 计算并绘制中心点
            center_x = (x_left_int + x_right_int) // 2
            center_y = (y_top_int + y_bottom_int) // 2
            cv2.circle(img_copy, (center_x, center_y), 5, (0, 0, 255), -1)

            # 添加 ID 标签 (假设 ID 在索引 4)
            if len(det_row) > 4:
                try:
                    id_value = float(det_row[4])
                    cv2.putText(
                        img_copy,
                        f"ID: {int(id_value)}",  # 转为 int 显示
                        (x_left_int, y_top_int - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (255, 0, 0),
                        2,
                    )
                except (IndexError, ValueError, TypeError) as id_err:
                    # 即使有第5个元素，也可能无法转换为 float 或 int
                    print(
                        f"  Warning: Could not process ID for detection {i}. Error: {id_err}. ID Value: {det_row[4] if len(det_row) > 4 else 'N/A'}"
                    )

        except (ValueError, TypeError, IndexError) as e:
            print(
                f"  Skipping drawing bbox for detection row {i} due to error: {e}. Data: {det_row}"
            )
            continue  # 跳过这个有问题的检测行

    return img_copy


def coordinate_2d_to_3d(
    coordinate_q: np.ndarray, f: float, px: float, py: float, depth: np.ndarray
):
    """
    The function to convert 2D coordinates in the image plane  to 3D coordinates
    in the world coordinate system with the camera as the origin point
    :param coordinate_q: the pixel coordinate in the image, i.e. q
    :param f: focal length
    :param px: principal point in x axis, type: float
    :param py: principal point in y axis., type: float
    :param depth: depth matrix, type: np.ndarray, shape: (n, m, 1)
    :return: the 3D coordinate in the world
    """
    u, v = coordinate_q

    # Ensure u and v are integers for indexing
    u_int, v_int = int(u), int(v)

    # Ensure indices are within bounds
    height, width = depth.shape[:2]
    u_int = max(0, min(u_int, width - 1))
    v_int = max(0, min(v_int, height - 1))

    # Get the depth at this pixel location
    Z = float(depth[v_int, u_int])

    # If depth is invalid (zero or very large), use a default value
    if Z <= 0 or Z > 100:
        Z = 10.0  # Default depth of 10 meters

    # Calculate X and Y using pinhole camera model
    X = (u - px) * Z / f
    Y = (v - py) * Z / f

    return np.array([X, Y, Z])


def main():
    # Define paths
    left_imgs_path = "data/left"
    right_imgs_path = "data/right"
    detections_path = "data/detections"
    calib_path = "data/calib"
    output_path = "output"

    # Create output directory if it doesn't exist
    os.makedirs(output_path, exist_ok=True)

    # Get all left images
    left_img_files = sorted(glob(os.path.join(left_imgs_path, "*.jpg")))

    # Process each image
    for left_img_file in left_img_files:
        # Get the base filename
        base_name = os.path.basename(left_img_file)
        img_id = os.path.splitext(base_name)[0]

        print(f"Processing image: {img_id}")

        # Load the left image
        left_img = cv2.imread(left_img_file)
        if left_img is None:
            print(f"Error: Could not read left image {left_img_file}")
            continue

        # Load the disparity map
        disparity_file = os.path.join(detections_path, f"{img_id}_left_disparity.png")
        disparity = cv2.imread(disparity_file, cv2.IMREAD_GRAYSCALE)
        if disparity is None:
            print(f"Error: Could not read disparity map {disparity_file}")
            continue

        # Load the calibration data
        calib_file = os.path.join(calib_path, f"{img_id}_allcalib.txt")

        try:
            # Read the calibration file
            with open(calib_file, "r") as f:
                lines = f.readlines()

            # Parse the calibration data
            # Format may need adjustment based on actual file format
            f_value = float(lines[0].strip().split()[-1])  # Focal length
            px = float(lines[1].strip().split()[-1])  # Principal point x
            py = float(lines[2].strip().split()[-1])  # Principal point y
            baseline = float(lines[3].strip().split()[-1])  # Baseline
        except Exception as e:
            print(f"Error reading calibration file {calib_file}: {str(e)}")
            # Use default values as fallback
            f_value = 721.5377
            px = 609.5593
            py = 172.8540
            baseline = 0.5327

        # a) Compute depth
        depth = img_depth(disparity, f_value, baseline)

        # Visualize depth
        plt.figure(figsize=(12, 6))
        plt.subplot(1, 2, 1)
        plt.imshow(cv2.cvtColor(left_img, cv2.COLOR_BGR2RGB))
        plt.title("Left Image")
        plt.axis("off")

        plt.subplot(1, 2, 2)
        depth_display = np.clip(depth, 0, 50)  # Clip for better visualization
        plt.imshow(depth_display, cmap="jet")
        plt.colorbar(label="Depth (m)")
        plt.title("Depth Map")
        plt.axis("off")
        plt.savefig(os.path.join(output_path, f"{img_id}_depth.png"))
        plt.close()

        # b) Load detections and visualize bounding boxes
        det_file = os.path.join(detections_path, f"{img_id}_dets.mat")
        try:
            mat_data = sio.loadmat(det_file)
            if "dets" not in mat_data:
                print(f"Error: 'dets' key not found in {det_file}")
                continue

            raw_dets = mat_data["dets"]
            actual_dets = None  # 初始化为 None

            # --- 新增逻辑：处理嵌套结构 ---
            if isinstance(raw_dets, np.ndarray):
                print(
                    f"  Loaded raw_dets shape: {raw_dets.shape}, dtype: {raw_dets.dtype}"
                )
                # 检查是否是 problematic (N, 1) 形状且内部是 ndarray
                if raw_dets.ndim >= 2 and raw_dets.shape[-1] == 1 and raw_dets.size > 0:
                    # 检查第一个元素是否包含 ndarray
                    first_element = raw_dets[0, 0]
                    if isinstance(first_element, np.ndarray):
                        print(
                            f"  Detected nested structure in {img_id}. Extracting from dets[0][0]."
                        )
                        actual_dets = first_element  # 这才是真正的检测数据
                    else:
                        # (N, 1) 形状但内部不是 ndarray？ 打印警告
                        print(
                            f"  Warning: Shape is ({raw_dets.shape[0]}, 1) but dets[0][0] is not an ndarray (Type: {type(first_element)}). Trying to proceed cautiously."
                        )
                        # 尝试将整个 raw_dets 视为数据，但这可能不正确
                        # actual_dets = raw_dets.squeeze() # 尝试移除维度1？ 可能不安全
                        pass  # 让它在后面失败或跳过

                elif raw_dets.ndim == 2:  # 检查是否是 "正常" 的 (N, M) 形状
                    print(
                        f"  Detected standard structure in {img_id} with shape {raw_dets.shape}."
                    )
                    actual_dets = raw_dets
                else:
                    # 其他维度或类型？
                    print(
                        f"  Warning: 'dets' has unexpected ndim={raw_dets.ndim}. Skipping."
                    )

            else:
                # 如果不是 ndarray (例如，是 list 或 object array?)
                print(
                    f"  Warning: Loaded 'dets' is not a standard ndarray (Type: {type(raw_dets)}). Skipping."
                )
            # --- 结束新增逻辑 ---

            if (
                actual_dets is None
                or not isinstance(actual_dets, np.ndarray)
                or actual_dets.size == 0
            ):
                print(f"  No valid detections found or extracted for {img_id}.")
                # 尝试绘制一个空的 bbox 图像或直接跳过
                empty_bbox_img = left_img.copy()  # 创建副本以避免修改原图
                cv2.imwrite(
                    os.path.join(output_path, f"{img_id}_bbox.png"), empty_bbox_img
                )
                # 创建一个空的 3D 坐标文件
                with open(
                    os.path.join(output_path, f"{img_id}_3d_coords.txt"), "w"
                ) as f:
                    f.write("No detections found.\n")
                continue  # 跳到下一个图像

            # 确保 actual_dets 是 2D 的 (即使只有一个检测)
            if actual_dets.ndim == 1:
                if actual_dets.shape[0] >= 4:  # 确保至少有坐标数据
                    actual_dets = actual_dets.reshape(1, -1)  # 变为 (1, num_features)
                else:
                    print(
                        f"  Warning: Extracted 1D detection has too few elements ({actual_dets.shape[0]}). Skipping."
                    )
                    continue
            elif actual_dets.ndim != 2:
                print(
                    f"  Error: Extracted 'actual_dets' has unexpected dimensions {actual_dets.ndim} for {img_id}."
                )
                continue

            # --- 使用提取出的 actual_dets ---
            # 绘制边界框 (传入修正后的 actual_dets)
            bbox_img = draw_bbox(left_img, actual_dets)
            cv2.imwrite(os.path.join(output_path, f"{img_id}_bbox.png"), bbox_img)

            # 计算 3D 坐标
            with open(os.path.join(output_path, f"{img_id}_3d_coords.txt"), "w") as f:
                # 遍历 actual_dets 的行
                for i, det_row in enumerate(actual_dets):
                    try:
                        if len(det_row) < 4:
                            print(
                                f"  Skipping 3D calculation for detection row {i}: not enough data (<4)."
                            )
                            continue

                        # 直接从行中提取坐标
                        x_left = float(det_row[0])
                        y_top = float(det_row[1])
                        x_right = float(det_row[2])
                        y_bottom = float(det_row[3])

                        # 转换并计算中心点
                        x_left_int, y_top_int = int(x_left), int(y_top)
                        x_right_int, y_bottom_int = int(x_right), int(y_bottom)
                        center_x = (x_left_int + x_right_int) // 2
                        center_y = (y_top_int + y_bottom_int) // 2

                        # 转换为 3D 坐标
                        coord_3d = coordinate_2d_to_3d(
                            np.array([center_x, center_y]), f_value, px, py, depth
                        )

                        # 写入文件和打印
                        f.write(
                            f"Bounding Box {i + 1}: ({x_left_int}, {y_top_int}, {x_right_int}, {y_bottom_int})\n"
                        )
                        f.write(
                            f"Center: ({center_x}, {center_y}), 3D Coordinate: ({coord_3d[0]:.2f}, {coord_3d[1]:.2f}, {coord_3d[2]:.2f})\n\n"
                        )
                        print(
                            f"  Bounding Box {i + 1}: Center=({center_x}, {center_y}), 3D=({coord_3d[0]:.2f}, {coord_3d[1]:.2f}, {coord_3d[2]:.2f})"
                        )

                    except (ValueError, TypeError, IndexError) as e:
                        print(
                            f"  Error calculating 3D for detection row {i} for {img_id}: {str(e)}. Data: {det_row}"
                        )
                        continue  # 跳过这个检测行

        except FileNotFoundError:
            print(f"Error: Detection file not found: {det_file}")
        except Exception as e:
            # 捕获加载 .mat 文件或初始处理中的其他错误
            print(
                f"Error processing detections file or initial setup for {img_id}: {str(e)}"
            )
            print("Traceback:")
            traceback.print_exc()  # 打印详细的错误追踪信息


if __name__ == "__main__":
    main()
