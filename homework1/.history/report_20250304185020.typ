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
# Image Processing Problems

## 1.1 Convolution with Different Padding Methods

Given:
- Filter $f = \begin{pmatrix} 1 & 2 & 3 \\ 4 & 5 & 6 \\ 7 & 8 & 9 \end{pmatrix}$
- 2D image $I = \begin{pmatrix} 
3 & 5 & 7 & 6 & 5 & 5 \\
5 & 5 & 0 & 1 & 6 & 6 \\
8 & 7 & 0 & 0 & 5 & 3 \\
0 & 8 & 2 & 8 & 9 & 6 \\
1 & 2 & 6 & 7 & 1 & 6 \\
7 & 7 & 5 & 3 & 7 & 7
\end{pmatrix}$

### Valid Padding Result (4×4)
With valid padding, the convolution is only computed where the filter fully overlaps with the input image, resulting in a smaller output:

$f * I_{valid} = \begin{pmatrix}
191 & 112 & 120 & 168 \\
164 & 180 & 209 & 256 \\
151 & 222 & 224 & 243 \\
222 & 232 & 232 & 253
\end{pmatrix}$

### Same Padding Result (6×6)
With same padding, zeros are added around the input image to maintain the output size same as the input:

$f * I_{same} = \begin{pmatrix}
27 & 69 & 124 & 145 & 142 & 127 \\
63 & 130 & 154 & 135 & 150 & 188 \\
111 & 203 & 191 & 112 & 120 & 168 \\
63 & 179 & 164 & 180 & 209 & 256 \\
33 & 111 & 151 & 222 & 224 & 243 \\
69 & 160 & 222 & 232 & 232 & 253
\end{pmatrix}$

### Full Padding Result (8×8)
With full padding, the filter passes over every possible overlap with the input image, including partial overlaps at the edges:

$f * I_{full} = \begin{pmatrix}
0 & 0 & 0 & 0 & 0 & 0 & 0 & 0 \\
0 & 0 & 0 & 0 & 0 & 0 & 0 & 0 \\
0 & 0 & 27 & 69 & 124 & 145 & 142 & 127 \\
0 & 0 & 63 & 130 & 154 & 135 & 150 & 188 \\
0 & 0 & 111 & 203 & 191 & 112 & 120 & 168 \\
0 & 0 & 63 & 179 & 164 & 180 & 209 & 256 \\
0 & 0 & 33 & 111 & 151 & 222 & 224 & 243 \\
0 & 0 & 69 & 160 & 222 & 232 & 232 & 253
\end{pmatrix}$

## 1.2 Second Derivative Filter

Given the first derivative filter $f' = [0, -\frac{1}{2}, 0, \frac{1}{2}, 0]$ which estimates the first derivative in the $x$ direction, we need to find the corresponding second derivative filter $f''$.

To compute the second derivative filter, we convolve the first derivative filter with its flipped version.

First, we flip the filter: $f'_{flipped} = [0, \frac{1}{2}, 0, -\frac{1}{2}, 0]$

Then, we compute the convolution: $f'' = f' * f'_{flipped}$

The resulting second derivative filter is:

$f'' = [0.00, 0.00, -0.25, 0.00, 0.50, 0.00, -0.25, 0.00, 0.00]$

This filter follows the pattern of the numerical approximation of the second derivative, with central coefficient positive and neighboring coefficients negative.

## 1.3 Proof of Separable Filter Property

We need to prove that for any separable filter $f = f_1 f_2$, the convolution with an image $I$ satisfies:
$I * f = (I * f_1) * f_2$

### Proof:

Let's denote the 2D filter $f$ as a separable filter, which means it can be expressed as the outer product of two 1D filters $f_1$ and $f_2$:
$f[m,n] = f_1[m] \cdot f_2[n]$

The 2D convolution of image $I$ with filter $f$ is defined as:
$$(I * f)[i,j] = \sum_{m} \sum_{n} I[i-m, j-n] \cdot f[m,n]$$

Substituting the separable filter definition:
$$(I * f)[i,j] = \sum_{m} \sum_{n} I[i-m, j-n] \cdot f_1[m] \cdot f_2[n]$$

We can rewrite this as:
$$(I * f)[i,j] = \sum_{m} f_1[m] \sum_{n} I[i-m, j-n] \cdot f_2[n]$$

The inner sum represents the 1D convolution of the image with filter $f_2$ along the $n$ dimension:
$$\sum_{n} I[i-m, j-n] \cdot f_2[n] = (I * f_2)[i-m, j]$$

Substituting this back:
$$(I * f)[i,j] = \sum_{m} f_1[m] \cdot (I * f_2)[i-m, j]$$

This is equivalent to the 1D convolution of $(I * f_2)$ with filter $f_1$ along the $m$ dimension:
$$(I * f)[i,j] = ((I * f_2) * f_1)[i,j]$$

Due to the commutative property of convolution with linear filters, we can also write:
$$(I * f)[i,j] = ((I * f_1) * f_2)[i,j]$$

Therefore:
$$I * f = (I * f_1) * f_2$$

This proves that for any separable filter $f = f_1 f_2$, the convolution with an image $I$ satisfies the given property.
== 1.1

== 1.2

== 1.3

= 2
= 3
= 4
= 5
= 6
= 7