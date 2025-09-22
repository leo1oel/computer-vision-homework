import os
from glob import glob
import scipy.io as sio
import numpy as np
import cv2
import matplotlib.pyplot as plt
from PIL import Image


def img_depth(disparity: np.ndarray, f: float, baseline: float):
    """
    calculate the image depth from the disparity
    :param disparity: a np.ndarray, shape: (n, m, 1)
    :param f: focal length, type: float
    :param baseline: type: float
    :return: depth matrix, type: np.ndarray, shape: (n, m, 1)
    """
    pass


def draw_bbox(img, dets):
    """
    draw the 2D bounding boxes on the image
    :param img: the image array, type: np.ndarray
    :param dets: the detection information: [[x_left,y_top,x_right,y_bottom,id,score]]
    :return:
    """
    pass


def coordinate_2d_to_3d(coordinate_q: np.ndarray, f: float, px: float, py: float, depth: np.ndarray):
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
    pass


def main():
    ############    load the data, implement the above three functions and solve the two questions   #######
    pass


if __name__ == '__main__':
    main()
