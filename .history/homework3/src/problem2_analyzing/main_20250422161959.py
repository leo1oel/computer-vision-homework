import os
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

            dets = mat_data["dets"]

            # Draw bounding boxes
            bbox_img = draw_bbox(left_img, dets)

            # Save the image with bounding boxes
            cv2.imwrite(os.path.join(output_path, f"{img_id}_bbox.png"), bbox_img)

            # Calculate 3D coordinates for each bounding box
            with open(os.path.join(output_path, f"{img_id}_3d_coords.txt"), "w") as f:
                for i, det in enumerate(dets):
                    # Extract values and ensure they are scalars - THIS IS THE FIX
                    x_left = (
                        float(det[0][0])
                        if isinstance(det[0], np.ndarray)
                        else float(det[0])
                    )
                    y_top = (
                        float(det[1][0])
                        if isinstance(det[1], np.ndarray)
                        else float(det[1])
                    )
                    x_right = (
                        float(det[2][0])
                        if isinstance(det[2], np.ndarray)
                        else float(det[2])
                    )
                    y_bottom = (
                        float(det[3][0])
                        if isinstance(det[3], np.ndarray)
                        else float(det[3])
                    )

                    # Convert to integers
                    x_left_int, y_top_int = int(x_left), int(y_top)
                    x_right_int, y_bottom_int = int(x_right), int(y_bottom)

                    # Calculate diagonal intersection (center of the box)
                    center_x = (x_left_int + x_right_int) // 2
                    center_y = (y_top_int + y_bottom_int) // 2

                    # Convert to 3D coordinates
                    coord_3d = coordinate_2d_to_3d(
                        np.array([center_x, center_y]), f_value, px, py, depth
                    )

                    # Write to file
                    f.write(
                        f"Bounding Box {i + 1}: ({x_left_int}, {y_top_int}, {x_right_int}, {y_bottom_int})\n"
                    )
                    f.write(
                        f"Center: ({center_x}, {center_y}), 3D Coordinate: ({coord_3d[0]:.2f}, {coord_3d[1]:.2f}, {coord_3d[2]:.2f})\n\n"
                    )

                    # Print to console as well
                    print(
                        f"Bounding Box {i + 1}: Center=({center_x}, {center_y}), 3D=({coord_3d[0]:.2f}, {coord_3d[1]:.2f}, {coord_3d[2]:.2f})"
                    )

        except Exception as e:
            print(f"Error processing detections for {img_id}: {str(e)}")
            # 添加以下打印语句来检查数据结构
            try:
                print(f"Problematic 'dets' structure for {img_id}:")
                if "dets" in mat_data:
                    problem_dets = mat_data["dets"]
                    print(f"  Type of dets: {type(problem_dets)}")
                    if hasattr(problem_dets, "shape"):
                        print(f"  Shape of dets: {problem_dets.shape}")
                    if len(problem_dets) > 0:
                        print(f"  First detection element (det): {problem_dets[0]}")
                        print(f"  Type of first det: {type(problem_dets[0])}")
                        if len(problem_dets[0]) > 0:
                            print(
                                f"  First element within first det (e.g., det[0]): {problem_dets[0][0]}"
                            )
                            print(
                                f"  Type of first element within first det: {type(problem_dets[0][0])}"
                            )
                else:
                    print("  'dets' key was not found in mat_data.")
            except Exception as debug_e:
                print(f"  Error during debug printing: {debug_e}")
            continue  # 可以先跳过错误的文件继续处理其他的


if __name__ == "__main__":
    main()
