#import "template.typ": *

// Take a look at the file `template.typ` in the file panel
// to customize this template and discover how it works.
#show: project.with(
  title: "Computer Vision: Homework 2",
  authors: (
    (name: "Yiming Liu", phone: "2023010747"),
  ),
)
= Problem 1
== Keypoints with their scales and orientations
#image("src/problem1_sift/sift_keypoints.png")
== Translation invariance of SIFT
#image("src/problem1_sift/sift_translation_invariance.png")
== Rotation invariance of SIFT
#image("src/problem1_sift/sift_rotation_invariance.png")
== Scale invariance of SIFT
#image("src/problem1_sift/sift_scale_invariance.png")

= Problem 2
#image("src/problem2_match/ransac_sift_comparison.png")

= Problem 3
- Distance of football from goal line: 28.02 meters
- Distance of referee from football: 11.50 meters
- Horizontal distance of goalkeeper's left foot from left goalpost: 4.39 meters
#image(image.png)
= Problem 4




