"""Test suite for ops."""

import numpy as np
from paracell.improcess import ops

class TestThreshImg:
    """Test suite for the `thresh_img` fn."""
    def test_grayscale_img(self):
        """
        Test on a grayscale image with two brightness groups.
        Ie the dark background and a brighter foreground.
        """

        img = np.array([
            [1, 10, 53],
            [0, 67, 88],
            [1, 5, 76]], dtype=np.uint16)

        # The bright patch of pixels.
        expected = np.array([
            [0, 0, 1],
            [0, 1, 1],
            [0, 0, 1]
        ])
        actual = ops.thresh_img(img)

        assert np.array_equal(actual, expected), "Unexpected thresholded image."

    def test_coloured_img(self):
        """Test on an image with colours, ie 3d shape."""

        chan_red = [
            [10, 78, 3],
            [255, 5, 89],
            [16, 5, 2]
        ]

        chan_green = [
            [0, 255, 2],
            [80, 150, 90],
            [0, 200, 5]
        ]

        chan_blue = [
            [10, 0, 19],
            [0, 0, 80],
            [25, 0, 13]
        ]

        np_chans = [np.array(x, dtype=np.uint8) for x in [chan_red, chan_green, chan_blue]]
        img = np.stack(np_chans, axis=-1)

        expected = np.array([
            [0, 1, 0],
            [1, 1, 1],
            [0, 1, 0]
        ])
        actual = ops.thresh_img(img)

        assert np.array_equal(actual, expected), "Unexpected thresholded image."


class TestCropAndMultiply:
    """Test suite for the `crop_and_multiply` fn."""

    def test_crop_and_multiply_general_case(self):
        """Test on a small generic ndarray image."""
        img1 = np.array([[3, 0, 8], [9, 14, 1], [0, 3, 0]])
        img2 = np.array([[0, 5, 1], [2, 2, 5], [1, 0, 0]])

        bbox = (1, 0, 2, 2)

        # basically removing the first column
        expected = np.array([[0, 8], [28, 5], [0, 0]])
        actual = ops.crop_and_multiply(bbox, img1, img2)

        assert np.array_equal(expected, actual)


class TestCroppedImg:
    """Test suite for the `cropped_img` fn."""

    def test_cropped_img_general_case(self):
        """Test on a small generic ndarray image."""
        img = np.array([[3, 0, 8], [9, 14, 1], [0, 3, 0]])
        coords = (1, 1, 2, 2)

        actual = ops.cropped_img(img, coords)
        expected = np.array([[14, 1], [3, 0]])

        assert np.array_equal(actual, expected)

    def test_cropped_img_empty_image(self):
        """Test on an image where the crop results in an empty crop."""
        img = np.zeros((0, 0))
        coords = (0, -1, 0, -1)

        actual = ops.cropped_img(img, coords)
        expected = np.zeros((0, 0))

        assert np.array_equal(actual, expected)

    def test_cropped_img_single_px(self):
        """Test cropping an image to a single pixel."""
        np.random.seed(8336)
        img = np.random.randint(0, 256, (4, 4)).astype(np.uint8)
        coords = (2, 3, 2, 3)

        # numpy indexing is y, x
        expected = np.array([[img[3, 2]]])
        actual = ops.cropped_img(img, coords)

        assert np.array_equal(actual, expected)

    def test_cropped_img_no_crop(self):
        """Test cropping an image to its original size(ie no crop)."""
        np.random.seed(3867)
        img = np.random.randint(0, 256, (20, 20)).astype(np.uint8)
        coords = (0, 0, 19, 19)

        expected = np.copy(img)
        actual = ops.cropped_img(img, coords)

        assert np.array_equal(actual, expected)

    def test_cropped_img_mutation(self):
        """Test to ensure crop image does not mutate the original image."""
        np.random.seed(6347)
        img = np.random.randint(0, 256, (20, 20)).astype(np.uint8)
        img_copy = np.copy(img)

        coords = (2, 5, 10, 8)
        ops.cropped_img(img, coords)

        assert np.array_equal(img, img_copy)
