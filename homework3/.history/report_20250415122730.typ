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

Since the camera's image plane is orthogonal to the ground, and the image plane is perpendicular to the optical axis (z-axis), the ground plane is parallel to the z-axis. Given that the camera is 1.7 meters above the ground, and the y-axis points down, the ground plane is 1.7 meters in the positive y direction from the camera.

The equation of the ground plane in the camera's coordinate system is:
$
y - 1.7 = 0
$

This represents all points that are exactly 1.7 meters below the camera in the direction of the y-axis.
== (c)

First, we need to convert the image point $(x,y)$ to a ray originating from the camera center. Using the inverse of the camera matrix K, I can convert from pixel coordinates to normalized image coordinates:

```
[x_n]   = K^(-1) * [x]
[y_n]     [y]
[ 1 ]     [1]
```

Where:
```
K^(-1) = [ 1/721.5    0     -609.6/721.5 ]
         [   0      1/721.5  -172.9/721.5 ]
         [   0        0           1       ]
```

This gives us the normalized coordinates:
```
x_n = (x - 609.6) / 721.5
y_n = (y - 172.9) / 721.5
```

The ray through this point can be parameterized as:
```
Ray(λ) = [0, 0, 0] + λ * [x_n, y_n, 1]
```

In camera coordinates:
```
X = λ * x_n
Y = λ * y_n
Z = λ
```

## Step 2: Intersect the ray with the ground plane

Since the ground plane equation is Y = 1.7, I can find where the ray intersects this plane:

```
λ * y_n = 1.7
```

Solving for λ:
```
λ = 1.7 / y_n = 1.7 / ((y - 172.9) / 721.5) = 1.7 * 721.5 / (y - 172.9)
```

## Step 3: Compute the 3D coordinates

Now I can substitute this λ value back into the ray equation to get the 3D point:

```
X = λ * x_n = (1.7 * 721.5 / (y - 172.9)) * ((x - 609.6) / 721.5) = 1.7 * (x - 609.6) / (y - 172.9)

Y = 1.7 (by definition, since it's on the ground plane)

Z = λ = 1.7 * 721.5 / (y - 172.9)
```

Therefore, the 3D coordinates of the image point (x,y) in the camera coordinate system are:

```
X = 1.7 * (x - 609.6) / (y - 172.9)
Y = 1.7
Z = 1.7 * 721.5 / (y - 172.9)
```

Note: This formula only works for image points where y > 172.9 (below the principal point), which corresponds to ground plane points visible in front of the camera.
