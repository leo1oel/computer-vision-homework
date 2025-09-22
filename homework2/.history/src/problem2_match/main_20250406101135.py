import cv2
import matplotlib.pyplot as plt
import numpy as np

from problem1_sift.main import SIFT


class R_SIFT(SIFT):
    def __init__(self, **kwargs):
        """
        Implement Scale-Invariant Feature Transform(SIFT) algorithm with RANSAC
        :param kwargs: other hyperparameters, such as sigma, blur ratio, border, etc.
        """
        super().__init__(**kwargs)
        # Add RANSAC specific parameters if needed, e.g., threshold
        self.ransac_reproj_threshold = 5.0  # RANSAC reprojection threshold

    # =========================================================================================================
    # TODO: you can add other functions here or files in this directory
    # =========================================================================================================

    def match(self, img1, img2):
        """
        Match keypoints between img1 and img2 and draw lines between the corresponding keypoints with RANSAC,
        you can save the result as an image or just plot it.
        :param img1: float/int array, shape: (height, width, channel)
        :param img2: float/int array, shape: (height, width, channel)
        :return img_ransac_matches: Image showing the RANSAC inlier matches
        """
        # =========================================================================================================
        # TODO: Please fill this part with your code
        # But DO NOT change this interface
        # =========================================================================================================
        # 1. Get keypoints and descriptors using inherited SIFT implementation
        keypoints1, descriptors1 = self.out(img1)
        keypoints2, descriptors2 = self.out(img2)

        # 2. Initial matching using BFMatcher and Ratio Test
        bf = cv2.BFMatcher()
        # Find 2 nearest neighbors for each descriptor
        matches = bf.knnMatch(descriptors1, descriptors2, k=2)

        # Apply ratio test (Lowe's ratio test)
        good_matches = []
        for m, n in matches:
            if m.distance < 0.75 * n.distance:
                good_matches.append(m)

        print(f"Found {len(good_matches)} good matches after ratio test.")

        # 3. Apply RANSAC using findHomography
        # Need at least 4 matches to estimate homography
        min_match_count = 4
        if len(good_matches) >= min_match_count:
            # Extract location of good matches
            src_pts = np.float32(
                [keypoints1[m.queryIdx].pt for m in good_matches]
            ).reshape(-1, 1, 2)
            dst_pts = np.float32(
                [keypoints2[m.trainIdx].pt for m in good_matches]
            ).reshape(-1, 1, 2)

            # Find Homography matrix M using RANSAC
            M, mask = cv2.findHomography(
                src_pts, dst_pts, cv2.RANSAC, self.ransac_reproj_threshold
            )

            # mask contains 1 for inliers and 0 for outliers
            matches_mask = mask.ravel().tolist()

            num_inliers = np.sum(matches_mask)
            print(f"Found {num_inliers} inliers after RANSAC.")

            # 4. Draw RANSAC inlier matches
            # DrawMatchesFlags_MATCHES_ONLY_DRAW_MATCHES draws only the inliers
            # DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS ensures keypoints without matches are not drawn
            draw_params = dict(
                matchColor=(0, 255, 0),  # Draw inliers in green
                singlePointColor=None,
                matchesMask=matches_mask,  # Draw only inliers
                flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
            )

            img_ransac_matches = cv2.drawMatches(
                img1, keypoints1, img2, keypoints2, good_matches, None, **draw_params
            )

        else:
            print(
                f"Not enough matches are found - {len(good_matches)}/{min_match_count}"
            )
            matches_mask = None
            # Draw all good matches if RANSAC failed
            img_ransac_matches = cv2.drawMatches(
                img1,
                keypoints1,
                img2,
                keypoints2,
                good_matches,
                None,
                flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
            )

        # 5. Visualize the result
        plt.figure(figsize=(16, 8))
        plt.imshow(cv2.cvtColor(img_ransac_matches, cv2.COLOR_BGR2RGB))
        if matches_mask is not None:
            plt.title(
                f"Robust SIFT Matches using RANSAC ({np.sum(matches_mask)} inliers)"
            )
        else:
            plt.title(
                f"SIFT Matches (RANSAC failed, showing {len(good_matches)} matches)"
            )
        plt.axis("off")
        plt.tight_layout()
        plt.savefig("sift_ransac_matches.png")
        plt.show()

        return img_ransac_matches
        # =========================================================================================================


if __name__ == "__main__":
    img1_path = "book_reference.jpeg"
    img2_path = "books.jpeg"

    kwargs = {}

    # =========================================================================================================
    # for testing this demo:
    img1 = cv2.imread(img1_path)
    img2 = cv2.imread(img2_path)
    r_sift = R_SIFT(**kwargs)
    r_sift.match(img1, img2)
    # =========================================================================================================
