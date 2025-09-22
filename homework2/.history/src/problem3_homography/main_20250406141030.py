import cv2
import matplotlib.pyplot as plt
import numpy as np


def calculate_distance(img):
    """
    Calculate the required distance through homography (metric: meter).
    Error less than 5% is ok.
    :param img: float/int array, shape: (height, width, channel)
    :return (distance_1, distance_2, distance_3), type: float
    """
    # Create a copy for visualization
    vis_img = img.copy()

    # Crucial insight: We need to properly define our coordinate systems
    # The goal area (yellow rectangle) is 18.32m×5.5m in real-world

    # Define known points in the image
    # For better accuracy, we'll use several points with known real-world distances
    # Goal line points
    goal_left_post = (950, 384)
    goal_right_post = (1224, 384)

    # Points 5.5m in front of goal (top edge of yellow area)
    penalty_area_left = (968, 352)
    penalty_area_right = (1135, 352)

    # Position of objects we need to measure
    football_pos = (355, 461)
    referee_pos = (52, 462)
    goalkeeper_left_foot = (1046, 384)

    # Draw these points on the visualization image
    cv2.circle(vis_img, goal_left_post, 5, (255, 0, 0), -1)
    cv2.circle(vis_img, goal_right_post, 5, (255, 0, 0), -1)
    cv2.circle(vis_img, penalty_area_left, 5, (255, 0, 0), -1)
    cv2.circle(vis_img, penalty_area_right, 5, (255, 0, 0), -1)

    cv2.circle(vis_img, football_pos, 7, (0, 0, 255), -1)
    cv2.circle(vis_img, referee_pos, 7, (0, 0, 255), -1)
    cv2.circle(vis_img, goalkeeper_left_foot, 7, (0, 0, 255), -1)

    # Create arrays for homography calculation
    src_points = np.array(
        [
            goal_left_post,  # (0,0) in world coordinates
            goal_right_post,  # (18.32,0) in world coordinates
            penalty_area_right,  # (18.32,5.5) in world coordinates
            penalty_area_left,  # (0,5.5) in world coordinates
        ],
        dtype=np.float32,
    )

    dst_points = np.array(
        [
            [0, 0],  # Origin at left goalpost
            [18.32, 0],  # Right goalpost
            [18.32, 5.5],  # Top-right of penalty area
            [0, 5.5],  # Top-left of penalty area
        ],
        dtype=np.float32,
    )

    # Calculate homography matrix
    H, _ = cv2.findHomography(src_points, dst_points)

    # Transform our points of interest to world coordinates
    def transform_point(point):
        """Transform a single point using the homography matrix"""
        p = np.array([[[point[0], point[1]]]], dtype=np.float32)
        transformed = cv2.perspectiveTransform(p, H)[0][0]
        return transformed

    # Get world coordinates
    football_world = transform_point(football_pos)
    referee_world = transform_point(referee_pos)
    goalkeeper_foot_world = transform_point(goalkeeper_left_foot)
    left_post_world = transform_point(goal_left_post)  # Should be [0,0]

    # Calculate Distance 1: Football to goal line
    # The goal line is at y=0, so the distance is simply the y-coordinate
    distance_1 = float(football_world[1])

    # Calculate Distance 2: Referee to football
    distance_2 = float(
        np.sqrt(
            (referee_world[0] - football_world[0]) ** 2
            + (referee_world[1] - football_world[1]) ** 2
        )
    )

    # Calculate Distance 3: Goalkeeper's left foot to left goalpost
    # This is the x-distance along the goal line
    distance_3 = float(abs(goalkeeper_foot_world[0] - left_post_world[0]))

    # Draw the distances on the visualization image
    # Distance 1: Football to goal line (perpendicular)
    goal_line_point = (football_pos[0], goal_left_post[1])
    cv2.line(vis_img, football_pos, goal_line_point, (0, 0, 255), 2)
    cv2.putText(
        vis_img,
        f"Dist 1: {distance_1:.2f}m",
        (football_pos[0] - 120, (football_pos[1] + goal_line_point[1]) // 2),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 0, 255),
        2,
    )

    # Distance 2: Referee to football
    cv2.line(vis_img, referee_pos, football_pos, (0, 0, 255), 2)
    cv2.putText(
        vis_img,
        f"Dist 2: {distance_2:.2f}m",
        ((referee_pos[0] + football_pos[0]) // 2 - 40, referee_pos[1] - 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 0, 255),
        2,
    )

    # Distance 3: Goalkeeper's left foot to left goalpost
    cv2.line(vis_img, goalkeeper_left_foot, goal_left_post, (0, 0, 255), 2)
    cv2.putText(
        vis_img,
        f"Dist 3: {distance_3:.2f}m",
        (
            (goalkeeper_left_foot[0] + goal_left_post[0]) // 2 - 40,
            goal_left_post[1] - 15,
        ),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 0, 255),
        2,
    )

    # Display the visualization
    plt.figure(figsize=(15, 10))
    plt.imshow(cv2.cvtColor(vis_img, cv2.COLOR_BGR2RGB))
    plt.title("Distance Measurements on Football Field")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig("football_distances.png")

    # Debug output
    print(f"Football world coordinates: {football_world}")
    print(f"Referee world coordinates: {referee_world}")
    print(f"Left post world coordinates: {left_post_world}")
    print(f"Goalkeeper's foot world coordinates: {goalkeeper_foot_world}")

    print(f"Distance 1 (football to goal line): {distance_1:.2f} meters")
    print(f"Distance 2 (referee to football): {distance_2:.2f} meters")
    print(
        f"Distance 3 (goalkeeper's left foot to left goalpost): {distance_3:.2f} meters"
    )

    return distance_1, distance_2, distance_3


if __name__ == "__main__":
    img_path = "football.png"
    img = cv2.imread(img_path)

    if img is None:
        print(f"Error: Could not read the image at {img_path}")
    else:
        distance_1, distance_2, distance_3 = calculate_distance(img)
