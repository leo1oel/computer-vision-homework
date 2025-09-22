# ------------------ Main Execution Example ------------------
# ------------------ Main Execution Example ------------------
if __name__ == "__main__":
    # Define the path to the building images
    path = "building_image"  # Make sure this directory exists and contains the images
    # Use jpg extension as per user's traceback
    img_files = [f"building_{i}.jpg" for i in range(1, 5)]  # 1, 2, 3, 4

    img_lst = []
    print(f"Loading images from: {os.path.abspath(path)}")
    for fname in img_files:
        img_path = os.path.join(path, fname)
        img = cv2.imread(img_path)
        if img is None:
            print(f"Error: Could not load image {img_path}")
            # Exit or handle error appropriately
            exit()
        else:
            print(f" Loaded {fname} with shape {img.shape}")
            img_lst.append(img)

    if len(img_lst) < 2:
        print("Need at least two images to stitch.")
    else:
        # Instantiate the Stitch class
        # You can pass SIFT parameters here if needed, e.g., Stitch(sigma=1.5)
        # Pass stitch-specific parameters as keyword arguments
        stitcher = Stitch(
            ransac_reproj_thresh=5.0,
            min_match_count=10,
            lowe_ratio=0.75,  # Increased ratio slightly
        )

        # Perform stitching
        final_panorama = stitcher.stitch_img_lst(img_lst, crop=True)

        # Display or save the result
        if (
            final_panorama is not None and final_panorama.size > 0
        ):  # Check if panorama is valid
            print("\nDisplaying final panorama...")
            # Save the result
            output_filename = "panorama_stitched.png"
            try:
                cv2.imwrite(output_filename, final_panorama)
                print(f"Final panorama saved as {output_filename}")
            except Exception as e:
                print(f"Error saving panorama: {e}")

            # Display the result using matplotlib
            plt.figure(figsize=(15, 10))  # Adjust figure size as needed
            # Check if image is grayscale before trying to convert color
            if len(final_panorama.shape) == 2:  # Grayscale
                plt.imshow(final_panorama, cmap="gray")
            elif len(final_panorama.shape) == 3:  # Color
                plt.imshow(cv2.cvtColor(final_panorama, cv2.COLOR_BGR2RGB))
            else:  # Unexpected shape
                print(
                    f"Warning: Final panorama has unexpected shape {final_panorama.shape}"
                )
                # Try to display anyway if possible, or skip display
                plt.imshow(final_panorama)

            plt.title("Final Stitched Panorama")
            plt.axis("off")
            plt.tight_layout()
            plt.show()
        else:
            print("Stitching process failed or resulted in an empty image.")
