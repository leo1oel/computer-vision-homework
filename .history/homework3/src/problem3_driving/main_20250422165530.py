import glob
import json
import sys

import cv2
import numpy as np

sys.path.append("../")


IMAGE_WIDTH = 800
IMAGE_HEIGHT = 600
VIEW_FOV = 100

BB_COLOR = (248, 64, 24)  # the color for drawing bounding boxes


class Agent(object):
    def __init__(self, measure):
        super(Agent, self).__init__()
        self.attr = {}
        for k, v in measure.items():
            if isinstance(v, dict):
                self.attr[k] = Agent(v)
            else:
                self.attr[k] = v

    def __getattr__(self, item):
        return self.attr[str(item)]

    def get_transform(self):
        if "transform" in self.attr:
            return self.attr["transform"]
        else:
            raise Exception

    def __str__(self):
        return self.attr.__str__()


# ==============================================================================
# -- BoundingBoxesTransform ---------------------------------------------------
# ==============================================================================


class BoundingBoxesTransform(object):
    """
    This is a module responsible for creating 3D bounding boxes and drawing them
    client-side on pygame surface.
    """

    @staticmethod
    def get_bounding_boxes(nonplayers: list, camera, player):
        """
        Creates 3D bounding boxes based on nonplayers list and camera.
        :param nonplayers: the list of non-player-agent objects
        :param camera: camera object
        :param player: player object, i.e. the ego car
        :return: the list of coordinates of bounding boxes (each has 8 vertexes)
        """
        bounding_boxes = [
            BoundingBoxesTransform.get_bounding_box(nonplayer, camera, player)
            for nonplayer in nonplayers
        ]
        # Filter out bounding boxes behind the camera (z <= 0)
        bounding_boxes = [bb for bb in bounding_boxes if all(bb[:, 2] > 0)]
        return bounding_boxes

    @staticmethod
    def draw_3D_bounding_boxes(image: np.matrix, bounding_boxes: list):
        """
        Draws 3D bounding boxes on the input image.
        Do not modify this function! Adjust the format of your bounding boxes to fit this function.
        :param image: image matrix
        :param bounding_boxes: a list of bounding box coordinates
        :return: image array: np.matrix
        """
        for bbox in bounding_boxes:
            points = [(int(bbox[i, 0]), int(bbox[i, 1])) for i in range(8)]
            # draw lines
            # base
            cv2.line(image, points[0], points[1], color=BB_COLOR, thickness=2)
            cv2.line(image, points[1], points[2], color=BB_COLOR, thickness=2)
            cv2.line(image, points[2], points[3], color=BB_COLOR, thickness=2)
            cv2.line(image, points[3], points[0], color=BB_COLOR, thickness=2)
            # top
            cv2.line(image, points[4], points[5], color=BB_COLOR, thickness=2)
            cv2.line(image, points[5], points[6], color=BB_COLOR, thickness=2)
            cv2.line(image, points[6], points[7], color=BB_COLOR, thickness=2)
            cv2.line(image, points[7], points[4], color=BB_COLOR, thickness=2)
            # base-top
            cv2.line(image, points[0], points[4], color=BB_COLOR, thickness=2)
            cv2.line(image, points[1], points[5], color=BB_COLOR, thickness=2)
            cv2.line(image, points[2], points[6], color=BB_COLOR, thickness=2)
            cv2.line(image, points[3], points[7], color=BB_COLOR, thickness=2)
        return image

    @staticmethod
    def get_bounding_box(nonplayer: Agent, camera: Agent, player: Agent):
        """
        Returns 3D bounding box for a vehicle based on camera view.
        :param nonplayer: the non-player object
        :param camera: the camera object
        :param player: the player object, i.e. the ego vehicle
        :return: the 2D coordinates of the bounding box vertexes
        """
        # Get 3D coordinates of the bounding box in nonplayer's local coordinate system
        bb_cords = BoundingBoxesTransform._create_bb_points(nonplayer)

        # Transform from nonplayer coordinates to world coordinates
        world_cords = BoundingBoxesTransform._nonplayer_to_world(bb_cords, nonplayer)

        # Transform from world coordinates to sensor coordinates
        sensor_cords = BoundingBoxesTransform._world_to_sensor(
            world_cords, camera, player
        )

        # Extract the x, y, z coordinates
        cords_x_y_z = sensor_cords[:3, :]

        # Reorder coordinates as required by the calibration matrix (y, -z, x)
        # This matches the coordinate system convention used in the reference code
        cords_y_minus_z_x = np.concatenate(
            [cords_x_y_z[1, :], -cords_x_y_z[2, :], cords_x_y_z[0, :]]
        )

        # Project 3D points to 2D image plane using camera calibration
        bbox = np.transpose(np.dot(camera.calibration, cords_y_minus_z_x))

        # Calculate final 2D coordinates and keep z-value for depth testing
        camera_bbox = np.concatenate(
            [bbox[:, 0] / bbox[:, 2], bbox[:, 1] / bbox[:, 2], bbox[:, 2]], axis=1
        )

        return camera_bbox

    @staticmethod
    def _create_bb_points(nonplayer):
        """
        Returns 3D bounding box for a non-player-agent, relative to the vehicle coordinate system.
        """

        cords = np.zeros((8, 4))
        extent = nonplayer.boundingBox.extent
        cords[0, :] = np.array([extent.x, extent.y, -extent.z, 1])
        cords[1, :] = np.array([-extent.x, extent.y, -extent.z, 1])
        cords[2, :] = np.array([-extent.x, -extent.y, -extent.z, 1])
        cords[3, :] = np.array([extent.x, -extent.y, -extent.z, 1])
        cords[4, :] = np.array([extent.x, extent.y, extent.z, 1])
        cords[5, :] = np.array([-extent.x, extent.y, extent.z, 1])
        cords[6, :] = np.array([-extent.x, -extent.y, extent.z, 1])
        cords[7, :] = np.array([extent.x, -extent.y, extent.z, 1])
        return cords

    @staticmethod
    def _complete_transform(transform):
        """
        Complete the missing items in transform so avoid raising errors. Maybe useful for you.
        """
        if "x" not in transform.location.attr:
            transform.location.x = 0.0
        if "y" not in transform.location.attr:
            transform.location.y = 0.0
        if "z" not in transform.location.attr:
            transform.location.z = 0.0
        if "yaw" not in transform.rotation.attr:
            transform.rotation.yaw = 0.0
        if "roll" not in transform.rotation.attr:
            transform.rotation.roll = 0.0
        if "pitch" not in transform.rotation.attr:
            transform.rotation.pitch = 0.0
        return transform

    @staticmethod
    def _nonplayer_to_world(cords, nonplayer):
        """
        Transforms coordinates of a nonplayer bounding box to world coordinates.
        """
        # Get transform for the bounding box relative to the nonplayer
        bb_transform = Agent(
            {
                "transform": {
                    "location": nonplayer.boundingBox.location.attr,
                    "rotation": {"pitch": 0.0, "roll": 0.0, "yaw": 0.0},
                }
            }
        )
        bb_transform = BoundingBoxesTransform._complete_transform(
            bb_transform.transform
        )
        bb_nonplayer_matrix = BoundingBoxesTransform._get_matrix(bb_transform)

        # Get transform for the nonplayer to world
        nonplayer_transform = BoundingBoxesTransform._complete_transform(
            nonplayer.get_transform()
        )
        nonplayer_world_matrix = BoundingBoxesTransform._get_matrix(nonplayer_transform)

        # Combine the transformations
        bb_world_matrix = np.dot(nonplayer_world_matrix, bb_nonplayer_matrix)
        world_cords = np.dot(bb_world_matrix, np.transpose(cords))

        return world_cords

    @staticmethod
    def _world_to_sensor(cords, camera, player):
        """
        Transforms world coordinates to sensor coordinates.
        """
        # Get player-to-world transform
        player_transform = BoundingBoxesTransform._complete_transform(
            player.get_transform()
        )
        player_world_matrix = BoundingBoxesTransform._get_matrix(player_transform)

        # Get camera-to-player transform
        camera_transform = BoundingBoxesTransform._complete_transform(camera.transform)
        camera_player_matrix = BoundingBoxesTransform._get_matrix(camera_transform)

        # Combine to get camera-to-world transform
        camera_world_matrix = np.dot(player_world_matrix, camera_player_matrix)

        # Invert to get world-to-camera transform
        world_camera_matrix = np.linalg.inv(camera_world_matrix)

        # Apply transformation to get coordinates in camera space
        sensor_cords = np.dot(world_camera_matrix, cords)

        return sensor_cords

    @staticmethod
    def _get_matrix(transform):
        """
        Creates matrix from transform.
        """
        rotation = transform.rotation
        location = transform.location

        # Convert rotation angles from degrees to radians
        c_y = np.cos(np.radians(rotation.yaw))
        s_y = np.sin(np.radians(rotation.yaw))
        c_r = np.cos(np.radians(rotation.roll))
        s_r = np.sin(np.radians(rotation.roll))
        c_p = np.cos(np.radians(rotation.pitch))
        s_p = np.sin(np.radians(rotation.pitch))

        # Create transformation matrix
        matrix = np.matrix(np.identity(4))
        matrix[0, 3] = location.x
        matrix[1, 3] = location.y
        matrix[2, 3] = location.z
        matrix[0, 0] = c_p * c_y
        matrix[0, 1] = c_y * s_p * s_r - s_y * c_r
        matrix[0, 2] = -c_y * s_p * c_r - s_y * s_r
        matrix[1, 0] = s_y * c_p
        matrix[1, 1] = s_y * s_p * s_r + c_y * c_r
        matrix[1, 2] = -s_y * s_p * c_r + c_y * s_r
        matrix[2, 0] = s_p
        matrix[2, 1] = -c_p * s_r
        matrix[2, 2] = c_p * c_r

        return matrix


def set_calibration(camera):
    """
    get the camera calibration matrix
    :param camera: the camera agent object
    :return: camera
    """
    calibration = np.identity(3)
    # Set principal point to the image center
    calibration[0, 2] = IMAGE_WIDTH / 2.0
    calibration[1, 2] = IMAGE_HEIGHT / 2.0
    # Set focal length based on the field of view
    calibration[0, 0] = calibration[1, 1] = IMAGE_WIDTH / (
        2.0 * np.tan(VIEW_FOV * np.pi / 360.0)
    )
    camera.calibration = calibration
    return camera


def filte_out_near_nonplayer(nonPlayerAgents, playerAgent, threshold=50):
    player_location = np.array(
        [
            playerAgent.transform.location.x,
            playerAgent.transform.location.y,
            playerAgent.transform.location.z,
        ]
    )
    near_nonPlayerAgents = []
    for nonplayer in nonPlayerAgents:
        nonplayer_location = np.array(
            [
                nonplayer.transform.location.x,
                nonplayer.transform.location.y,
                nonplayer.transform.location.z,
            ]
        )
        dis = np.linalg.norm(player_location - nonplayer_location)
        if dis <= threshold:
            near_nonPlayerAgents.append(nonplayer)
    return near_nonPlayerAgents


def main():
    img_path_list = glob.glob("./data/image_*.png")
    img_path_list.sort()
    measurement_path_list = glob.glob("./data/measurements_*.json")
    measurement_path_list.sort()

    for img_path, measurement_path in zip(img_path_list, measurement_path_list):
        idx = img_path.split("_")[1].split(".")[0]
        image = cv2.imread(img_path)

        with open(measurement_path, "r") as f:
            measurement = json.load(f)

        nonPlayerAgents = []
        for item in measurement["nonPlayerAgents"]:
            if "vehicle" in item:
                nonPlayerAgents.append(Agent(item["vehicle"]))
            elif "pedestrian" in item:
                nonPlayerAgents.append(Agent(item["pedestrian"]))

        playerAgent = Agent(measurement["playerMeasurements"])

        nonPlayerAgents = filte_out_near_nonplayer(nonPlayerAgents, playerAgent)

        camera_player_transform = {
            "transform": {
                "location": {"x": 2.0, "y": 0.0, "z": 1.4},
                "orientation": {"x": 0.0, "y": 0.0, "z": 0.0},
                "rotation": {"pitch": -15.0, "roll": 0.0, "yaw": 0.0},
            }
        }
        camera_agent = Agent(camera_player_transform)
        camera_agent = set_calibration(camera_agent)

        bounding_boxes = BoundingBoxesTransform.get_bounding_boxes(
            nonPlayerAgents, camera_agent, playerAgent
        )
        result = BoundingBoxesTransform.draw_3D_bounding_boxes(image, bounding_boxes)

        cv2.imwrite("test_{}.png".format(idx), result)


if __name__ == "__main__":
    main()
