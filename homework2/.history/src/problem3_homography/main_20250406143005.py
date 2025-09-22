import cv2
import numpy as np


def calculate_distance(img):
    """
    Calculate the required distance through homography (metric: meter).
    Error less than 5% is ok.
    :param img: float/int array, shape: (height, width, channel)
    :return (distance 1, distance 2, distance 3), type: float
    """
    # Define the coordinates from the problem statement
    referee = (20, 375)
    soccer = (250, 360)

    # The red points in the image are:
    # Referee: (20, 375)
    # Soccer ball: (250, 360)
    # Goal area corners:
    far_left = (785, 295)  # Left corner on the goal line
    far_right = (875, 310)  # Right corner on the goal line
    near_left = (848, 342)  # Left corner 5.5m from goal line
    near_right = (995, 332)  # Right corner 5.5m from goal line

    # Other points:
    goalkeeper_left_foot = (655, 268)
    left_goalpost = (535, 278)

    # Define the real-world coordinates of the goal area (in meters)
    # The goal area is 18.32m wide and extends 5.5m from the goal line
    real_far_left = (0, 0)  # Origin at left edge of goal area on goal line
    real_far_right = (18.32, 0)  # Right edge of goal area on goal line
    real_near_left = (0, 5.5)  # Left edge of goal area 5.5m from goal line
    real_near_right = (18.32, 5.5)  # Right edge of goal area 5.5m from goal line

    # Set up source (image) and destination (real-world) points for homography
    src_pts = np.array([far_left, far_right, near_left, near_right], dtype=np.float32)
    dst_pts = np.array(
        [real_far_left, real_far_right, real_near_left, real_near_right],
        dtype=np.float32,
    )

    # Compute the homography matrix
    H, _ = cv2.findHomography(src_pts, dst_pts)

    # Transform the image coordinates to real-world coordinates
    points_to_transform = np.array(
        [soccer, referee, goalkeeper_left_foot, left_goalpost], dtype=np.float32
    ).reshape(-1, 1, 2)
    transformed_points = cv2.perspectiveTransform(points_to_transform, H)

    # Extract the transformed coordinates
    real_soccer = transformed_points[0, 0]
    real_referee = transformed_points[1, 0]
    real_goalkeeper_foot = transformed_points[2, 0]
    real_left_goalpost = transformed_points[3, 0]

    # 1. Distance of the football from the goal line
    # The goal line is at y=0, so the distance is the y-coordinate of the ball
    distance_1 = real_soccer[1]

    # 2. Distance of the referee from the football
    # Euclidean distance between the referee and the ball
    distance_2 = np.sqrt(
        (real_referee[0] - real_soccer[0]) ** 2
        + (real_referee[1] - real_soccer[1]) ** 2
    )

    # 3. Horizontal distance of the goalkeeper's left foot from the left goalpost
    # Absolute difference of the x-coordinates
    distance_3 = abs(real_goalkeeper_foot[0] - real_left_goalpost[0])

    return distance_1, distance_2, distance_3


if __name__ == "__main__":
    img_path = "football.png"
    img = cv2.imread(img_path)

    # For testing this demo:
    distance_1, distance_2, distance_3 = calculate_distance(img)
    print(f"Distance of football from goal line: {distance_1:.2f} meters")
    print(f"Distance of referee from football: {distance_2:.2f} meters")
    print(
        f"Horizontal distance of goalkeeper's left foot from left goalpost: {distance_3:.2f} meters"
    )
