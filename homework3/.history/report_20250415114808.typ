#import "template.typ": *

// Take a look at the file `template.typ` in the file panel
// to customize this template and discover how it works.
#show: project.with(
  title: "Computer Vision: Homework 3",
  authors: (
    (name: "Yiming Liu", phone: "2023010747"),
  ),
)
= Problem 1
== (a)
The internal camera parameter matrix K encodes the intrinsic properties of the camera and has the form:

```
K = [ fx  s  cx ]
    [ 0  fy  cy ]
    [ 0   0   1 ]
```

Where:
- fx, fy are the focal lengths in x and y directions (in pixels)
- (cx, cy) is the principal point
- s is the skew parameter (typically 0 for most cameras)

Given:
- Focal length = 721.5 (assuming the same in both directions)
- Principal point = (609.6, 172.9)

Therefore, the internal camera parameter matrix K is:

```
K = [ 721.5    0    609.6 ]
    [   0    721.5  172.9 ]
    [   0      0      1   ]
```

## b) Ground Plane Equation

To find the equation of the ground plane in the camera's coordinate system, I need to use the following information:
- The camera is 1.7 meters above the ground
- The camera's image plane is orthogonal to the ground

In a standard camera coordinate system:
- The origin is at the camera's optical center
- The z-axis points along the optical axis (forward into the scene)
- The x-axis points to the right in the image
- The y-axis points down in the image

Since the camera's image plane is orthogonal to the ground, and the image plane is perpendicular to the optical axis (z-axis), the ground plane is parallel to the z-axis. Given that the camera is 1.7 meters above the ground, and the y-axis points down, the ground plane is 1.7 meters in the positive y direction from the camera.

The equation of the ground plane in the camera's coordinate system is:

**y - 1.7 = 0**

This represents all points that are exactly 1.7 meters below the camera in the direction of the y-axis.
== (b)
== (c)
