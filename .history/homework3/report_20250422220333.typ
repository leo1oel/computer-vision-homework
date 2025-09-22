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

== (b) Ground Plane Equation

We know that:
- The camera is 1.7 meters above the ground
- The camera's image plane is orthogonal to the ground

In a standard camera coordinate system:
- The origin is at the camera's optical center
- The z-axis points along the optical axis (forward into the scene)
- The x-axis points to the right in the image
- The y-axis points down in the image

Since the camera's image plane is orthogonal to the ground, and the image plane is perpendicular to the optical axis (z-axis), the ground plane is parallel to the z-axis. Given that the camera is 1.7 meters above the ground, and the y-axis points down, the ground plane is 1.7 meters in the positive $-y$ direction from the camera.

The equation of the ground plane in the camera's coordinate system is:
$
y + 1.7 = 0
$

This represents all points that are exactly 1.7 meters below the camera in the direction of the y-axis.
== (c)

First, we need to convert the image point $(x,y)$ to a ray originating from the camera center. Using the inverse of the camera matrix K, we can convert from pixel coordinates to normalized image coordinates:

$
vec(x_n, y_n, 1) = K^(-1) * vec(x, y, 1)
$

Where:
$
K^(-1) = mat( 1/721.5,    0 ,    -609.6/721.5;
            0,        1/721.5, -172.9/721.5;
            0,        0,           1)
$

This gives us the normalized coordinates:

$
x_n = (x - 609.6) / 721.5 \
y_n = (y - 172.9) / 721.5
$


The ray through this point can be parameterized as:

$
"Ray"(λ) = vec(0, 0, 0) + λ * vec(x_n, y_n, 1)
$

In camera coordinates:
$
X = λ * x_n \
Y = λ * y_n \
Z = λ
$

Since the ground plane equation is $Y = -1.7$, we can find where the ray intersects this plane:

$
λ * y_n = -1.7
$

Solving for λ:

$
λ = - 1.7 / y_n = - 1.7 / ((y - 172.9) / 721.5) = - 1.7 * 721.5 / (y - 172.9)
$

Now we can substitute this $λ$ value back into the ray equation to get the 3D point:

$
X = λ * x_n = (- 1.7 * 721.5 / (y - 172.9)) * ((x - 609.6) / 721.5) = - 1.7 * (x - 609.6) / (y - 172.9)
$
$
Y = -1.7
$
$
Z = λ = - 1.7 * 721.5 / (y - 172.9)
$

= Problem 2
== 004945
#image("src/problem2_analyzing/output/004945_depth.png")
#image("src/problem2_analyzing/output/004945_bbox.png")
Bounding Box 1: (815, 181, 1086, 331)
Center: (950, 256), 3D Coordinate: (3.24, 0.79, 6.86)

Bounding Box 2: (722, 171, 794, 196)
Center: (758, 183), 3D Coordinate: (9.88, 0.68, 48.05)

Bounding Box 3: (500, 176, 577, 204)
Center: (538, 190), 3D Coordinate: (-3.47, 0.83, 34.94)
== 004964
#image("src/problem2_analyzing/output/004964_depth.png")
#image("src/problem2_analyzing/output/004964_bbox.png")
Bounding Box 1: (624, 173, 719, 207)
Center: (671, 190), 3D Coordinate: (2.98, 0.83, 34.94)

Bounding Box 2: (898, 166, 980, 196)
Center: (939, 181), 3D Coordinate: (14.62, 0.36, 32.03)

Bounding Box 3: (286, 183, 388, 240)
Center: (337, 211), 3D Coordinate: (-6.91, 0.97, 18.30)
== 005002
#image("src/problem2_analyzing/output/005002_depth.png")
#image("src/problem2_analyzing/output/005002_bbox.png")
Bounding Box 1: (503, 172, 637, 220)
Center: (570, 196), 3D Coordinate: (-1.40, 0.82, 25.62)

Bounding Box 2: (227, 178, 371, 258)
Center: (299, 218), 3D Coordinate: (-6.89, 1.00, 16.02)

Bounding Box 3: (1091, 159, 1200, 220)
Center: (1145, 189), 3D Coordinate: (13.58, 0.41, 18.30)

== 005043
#image("src/problem2_analyzing/output/005043_depth.png")
#image("src/problem2_analyzing/output/005043_bbox.png")
Bounding Box 1: (104, 191, 294, 259)
Center: (199, 225), 3D Coordinate: (-8.41, 1.07, 14.78)

Bounding Box 2: (526, 172, 651, 217)
Center: (588, 194), 3D Coordinate: (-0.82, 0.80, 27.46)


== 006374
#image("src/problem2_analyzing/output/006374_depth.png")
#image("src/problem2_analyzing/output/006374_bbox.png")
Bounding Box 1: (709, 184, 945, 315)
Center: (827, 249), 3D Coordinate: (2.19, 0.77, 7.25)

Bounding Box 2: (608, 182, 682, 245)
Center: (645, 213), 3D Coordinate: (0.94, 1.07, 19.22)
= Problem 3
#image("src/problem3_driving/test_0.png")
#image("src/problem3_driving/test_1.png")
#image("src/problem3_driving/test_2.png")
