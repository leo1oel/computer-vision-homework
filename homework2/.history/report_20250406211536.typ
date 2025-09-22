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
#image("src/problem3_homography/image.png")
= Problem 4
#image("src/problem4_stitch/panorama_step_1.png")
#image("src/problem4_stitch/panorama_step_2.png")
#image("src/problem4_stitch/panorama_step_3.png")
#image("src/problem4_stitch/building_panorama.png")


= Acknowledgements
Thanks to the following resources for helping me complete this assignment:
- https://www.youtube.com/watch?v=4AvTMVD9ig0&ab_channel=CyrillStachniss
- https://github.com/SamL98/PySIFT
- https://github.com/rmislam/PythonSIFT
- https://github.com/adumrewal/SIFTImageSimilarity
- https://github.com/paulaner/SIFT
- https://stanford-cs131.github.io/winter2025/