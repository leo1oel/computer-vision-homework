import cv2


def NCC_map(source_img, template_img):
    """
    Produce Normalized Cross Correlation(NCC) feature map (which can be shown as 2D image);
    each pixel shows the relevance.
    :param source_img: float/int array, given image, shape: (height, width, channel)
    :param template_img: float/int array, template image, shape: (height, width, channel)
    :return NCC socre map, a 2D image numpy array
    """
    # =========================================================================================================
    # TODO: Please fill this part with your code, you can add other functions or files.
    # But DO NOT change this interface
    ncc_map = None
    pass
    # =========================================================================================================
    return ncc_map


if __name__ == '__main__':
    source_path = 'waldo.jpg'
    template_path = 'template.jpg'

    # H, W, C (BGR)
    source_img = cv2.imread(source_path)
    template_img = cv2.imread(template_path)

    # change BGR to RGB
    source_img = cv2.cvtColor(source_img, cv2.COLOR_BGR2RGB)
    template_img = cv2.cvtColor(template_img, cv2.COLOR_BGR2RGB)

    # =========================================================================================================
    # for testing this demo:
    ncc_map = NCC_map(source_img, template_img)
    # =========================================================================================================
