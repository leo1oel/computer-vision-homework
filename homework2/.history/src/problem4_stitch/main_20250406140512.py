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

    # Define the corners of the yellow goal area in the image (carefully measured from image)
    yellow_area_corners_img = np.array(
        [
            [950, 384],  # Bottom-left corner of yellow area
            [1224, 384],  # Bottom-right corner of yellow area
            [1135, 352],  # Top-right corner of yellow area
            [968, 352],  # Top-left corner of yellow area
        ],
        dtype=np.float32,
    )

    # Define corresponding real-world coordinates (in meters)
    # The goal area is 18.32m×5.5m
    yellow_area_corners_world = np.array(
        [
            [0, 0],  # Bottom-left corner
            [18.32, 0],  # Bottom-right corner
            [18.32, 5.5],  # Top-right corner
            [0, 5.5],  # Top-left corner
        ],
        dtype=np.float32,
    )

    # Mark the yellow area corners on the visualization image
    for i, corner in enumerate(yellow_area_corners_img):
        cv2.circle(vis_img, (int(corner[0]), int(corner[1])), 5, (0, 255, 255), -1)
        cv2.putText(
            vis_img,
            f"Corner {i + 1}",
            (int(corner[0]) + 5, int(corner[1]) + 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 255),
            2,
        )

    # Compute homography matrix from image to real-world coordinates
    H, _ = cv2.findHomography(yellow_area_corners_img, yellow_area_corners_world)

    # Define points for the three distances we need to calculate
    # These points are based on the red lines in the image

    # Distance 1: Football to goal line
    football_img = np.array([355, 461, 1])  # Position of the football (point 1)
    cv2.circle(vis_img, (355, 461), 7, (0, 0, 255), -1)
    cv2.putText(
        vis_img,
        "Football",
        (355 + 10, 461 + 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 0, 255),
        2,
    )

    # Transform football to real-world coordinates
    football_world = np.dot(H, football_img)
    football_world = football_world / football_world[2]  # Normalize

    # The goal line is at y = 0 in our coordinate system
    # Distance 1 is the perpendicular distance from the football to the goal line (y-coordinate)
    distance_1 = football_world[1]

    # Draw a line representing distance 1
    goal_line_point = np.array(
        [355, 384]
    )  # Point on the goal line directly below the football
    cv2.line(vis_img, (355, 461), (355, 384), (0, 0, 255), 2)
    cv2.putText(
        vis_img,
        f"Distance 1: {distance_1:.2f}m",
        (250, 420),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 0, 255),
        2,
    )

    # Distance 2: Referee to football
    referee_img = np.array([52, 462, 1])  # Position of the referee (point 2)
    cv2.circle(vis_img, (52, 462), 7, (0, 0, 255), -1)
    cv2.putText(
        vis_img,
        "Referee",
        (52 - 70, 462 - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 0, 255),
        2,
    )

    # Transform referee to real-world coordinates
    referee_world = np.dot(H, referee_img)
    referee_world = referee_world / referee_world[2]  # Normalize

    # Calculate Euclidean distance between referee and football
    distance_2 = np.sqrt(
        (referee_world[0] - football_world[0]) ** 2
        + (referee_world[1] - football_world[1]) ** 2
    )

    # Draw a line representing distance 2
    cv2.line(vis_img, (52, 462), (355, 461), (0, 0, 255), 2)
    cv2.putText(
        vis_img,
        f"Distance 2: {distance_2:.2f}m",
        (180, 482),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 0, 255),
        2,
    )

    # Distance 3: Goalkeeper's left foot to left goalpost
    goalkeeper_left_foot_img = np.array(
        [1046, 384, 1]
    )  # Position of the goalkeeper's left foot (point 3)
    left_goalpost_img = np.array([950, 384, 1])  # Position of the left goalpost

    cv2.circle(vis_img, (1046, 384), 7, (0, 0, 255), -1)
    cv2.putText(
        vis_img,
        "GK Left Foot",
        (1046 + 10, 384 - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 0, 255),
        2,
    )

    cv2.circle(vis_img, (950, 384), 7, (0, 0, 255), -1)
    cv2.putText(
        vis_img,
        "Left Post",
        (950 - 80, 384 - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 0, 255),
        2,
    )

    # Transform to real-world coordinates
    goalkeeper_left_foot_world = np.dot(H, goalkeeper_left_foot_img)
    goalkeeper_left_foot_world = (
        goalkeeper_left_foot_world / goalkeeper_left_foot_world[2]
    )

    left_goalpost_world = np.dot(H, left_goalpost_img)
    left_goalpost_world = left_goalpost_world / left_goalpost_world[2]

    # Calculate horizontal distance along the goal line
    distance_3 = abs(goalkeeper_left_foot_world[0] - left_goalpost_world[0])

    # Draw a line representing distance 3
    cv2.line(vis_img, (950, 384), (1046, 384), (0, 0, 255), 2)
    cv2.putText(
        vis_img,
        f"Distance 3: {distance_3:.2f}m",
        (970, 364),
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
