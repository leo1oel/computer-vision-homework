#import "template.typ": *

// Take a look at the file `template.typ` in the file panel
// to customize this template and discover how it works.
#show: project.with(
  title: "Computer Vision: Homework 1",
  authors: (
    (name: "Yiming Liu", phone: "2023010747"),
  ),
)
= 1
== 1.1
Given:
- Filter $f = mat(
  1, 2, 3;
  4, 5, 6;
  7, 8, 9
)$

- 2D image $I = mat(
  3, 5, 7, 6, 5, 5;
  5, 5, 0, 1, 6, 6;
  8, 7, 0, 0, 5, 3;
  0, 8, 2, 8, 9, 6;
  1, 2, 6, 7, 1, 6;
  7, 7, 5, 3, 7, 7
)$

=== Valid Padding Result (4×4)

$f * I_(text("valid")) = mat(
  209, 198, 180, 202;
  186, 130, 101, 184;
  189, 178, 156, 207;
  158, 248, 248, 287
)$

=== Same Padding Result (6×6)
With same padding, zeros are added around the input image to maintain the output size same as the input:

$f * I_(text("same")) = mat(
  50, 96, 105, 100, 102, 85;
  127, 209, 198, 180, 202, 172;
  151, 186, 130, 101, 184, 186;
  149, 189, 178, 156, 207, 168;
  90, 158, 248, 248, 287, 200;
  85, 164, 194, 190, 194, 134;
)$

=== Full Padding Result (8×8)
With full padding, the filter passes over every possible overlap with the input image, including partial overlaps at the edges:

$f * I_(text("full")) = mat(
  3, 11, 26, 35, 38, 33, 25, 15;
  17, 50, 96, 105, 100, 102, 85, 48;
  49, 127, 209, 198, 180, 202, 172, 90;
  67, 151, 186, 130, 101, 184, 186, 90;
  57, 149, 189, 178, 156, 207, 168, 81;
  11, 90, 158, 248, 248, 287, 200, 111;
  35, 85, 164, 194, 190, 194, 134, 96;
  49, 105, 154, 124, 118, 132, 119, 63
)$

== 1.2
To compute the second derivative filter, we convolve the first derivative filter with its flipped version.

First, we flip the filter: $f'_(text("flipped")) = mat(0, 1/2, 0, -1/2, 0)$

Then, we compute the convolution: $f'' = f' * f'_(text("flipped"))$

The resulting second derivative filter is:

$f'' = mat(0.00, 0.00, -0.25, 0.00, 0.50, 0.00, -0.25, 0.00, 0.00)$

== 1.3
Let's denote the 2D filter $f$ as a separable filter, which means it can be expressed as the outer product of two 1D filters $f_1$ and $f_2$:
$f[m,n] = f_1[m] dot.c f_2[n]$

The 2D convolution of image $I$ with filter $f$ is defined as:
$(I * f)[i,j] = sum_m sum_n I[i-m, j-n] dot f[m,n]$

Substituting the separable filter definition:
$(I * f)[i,j] = sum_m sum_n I[i-m, j-n] dot.c f_1[m] dot.c f_2[n]$

We can rewrite this as:
$(I * f)[i,j] = sum_m f_1[m] sum_n I[i-m, j-n] dot.c f_2[n]$

The inner sum represents the 1D convolution of the image with filter $f_2$ along the $n$ dimension:
$sum_n I[i-m, j-n] dot.c f_2[n] = (I * f_2)[i-m, j]$

Substituting this back:
$(I * f)[i,j] = sum_m f_1[m] dot.c (I * f_2)[i-m, j]$

This is equivalent to the 1D convolution of $(I * f_2)$ with filter $f_1$ along the $m$ dimension:
$(I * f)[i,j] = ((I * f_2) * f_1)[i,j]$

Due to the commutative property of convolution with linear filters, we can also write:
$(I * f)[i,j] = ((I * f_1) * f_2)[i,j]$

Therefore:
$I * f = (I * f_1) * f_2$

= 2
The test result is: 
$mat(
  3, 11, 26, 35, 38, 33, 25, 15;
  17, 50, 96, 105, 100, 102, 85, 48;
  49, 127, 209, 198, 180, 202, 172, 90;
  67, 151, 186, 130, 101, 184, 186, 90;
  57, 149, 189, 178, 156, 207, 168, 81;
  11, 90, 158, 248, 248, 287, 200, 111;
  35, 85, 164, 194, 190, 194, 134, 96;
  49, 105, 154, 124, 118, 132, 119, 63
)$
= 3
#image("/src/problem2_denoise/denoising_results.png")
Filter Characteristics Analysis:
- Mean Filter:
  - Characteristics: Computes the average of surrounding pixels, smooths variations in intensity, reduces random noise
  - Pros: Computationally efficient, good for Gaussian noise reduction
  - Cons: Blurs edges and fine details, poor performance with impulse noise
  - Best for: Images with Gaussian/random noise, when edge preservation is less critical
- Median Filter:
  - Characteristics: Replaces each pixel with the median of surrounding values, preserves edges while removing isolated noise points
  - Pros: Excellent at preserving edges, very effective against salt & pepper noise
  - Cons: Higher computational complexity, less effective against Gaussian noise
  - Best for: Images with impulse/salt & pepper noise, when edge preservation is important
- Effect of Kernel Size:
  - Larger kernels (5x5) provide stronger noise reduction but cause more blurring
  - Smaller kernels (3x3) preserve more details but may leave some noise
= 4
#image("/src/problem3_template/ncc_map.jpg")
#image("/src/problem3_template/matching_result.jpg")
= 5
#image("src/problem4_edge/canny_edge_result.png")
= 6
This paper introduces "seam carving," a content-aware image resizing technique that intelligently removes or adds paths of pixels (seams) to preserve important image content during resizing operations.

== Algorithm Flow

1. Define an energy function to quantify pixel importance
  - Basic function: $e_1(I) = |(∂I)/(∂x)| + |(∂I)/(∂y)|$ (gradient magnitude)
  - Alternative functions: entropy, HoG (Histogram of Gradients), saliency, etc.

2. Define seams as optimal 8-connected paths across the image
  - Vertical seam: connected path from top to bottom with one pixel per row
  - Horizontal seam: connected path from left to right with one pixel per column

3. Find optimal seams using dynamic programming
  - Compute cumulative minimum energy $M$ for each pixel:
    $M(i,j) = e(i,j) + min(M(i-1,j-1), M(i-1,j), M(i-1,j+1))$
  - Backtrack from minimum value in last row to find optimal seam

4. Image resizing operations
  - Reduction: Remove optimal seams (lowest energy paths)
  - Enlargement: Duplicate optimal seams (compute on original image)
  - Retargeting: Use transport map $T$ to determine optimal ordering of horizontal and vertical seam operations

5. Multi-size image representation
  - Create index maps $V$ and $H$ to store order of seam removals
  - Enables real-time resizing without recomputation

#image("src/problem5_seam/result.png")