import numpy as np
import paracell.improcess.manipulation as manip


class TestGetCellIndicies:
    def test_empty_image(self):
        """Test getting the cell indices when there are no cells."""
        cp_masks = np.zeros((200, 200))

        actual = manip.get_cell_indices(cp_masks)
        expected = np.array([])

        np.testing.assert_array_equal(actual, expected)
    
    def test_many_cells(self):
        """Test getting many cell indices in an image."""

        cp_masks = np.array([
            [1, 1, 0, 0, 2, 2],
            [1, 0, 0, 2, 2, 2],
            [0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
            [0, 3, 3, 0, 0, 0],
            [3, 3, 0, 0, 0, 5]
        ])

        expected = np.array([1, 2, 3, 5])
        # Ignore the ordering.
        actual = np.sort(manip.get_cell_indices(cp_masks))

        np.testing.assert_array_equal(actual, expected)


class TestGetSingleIdx:
    def test_idx_not_in_image(self):
        """Test getting a mask for an index that isn't in the image."""
        cp_masks = np.array([
            [1, 1, 0, 0],
            [0, 0, 2, 2],
            [0, 0, 2, 2]
        ])
        
        actual = manip.get_single_idx(cp_masks, 3)
        expected = np.zeros_like(cp_masks, dtype=bool)
        
        np.testing.assert_array_equal(actual, expected)
    
    def test_many_idx(self):
        """Test getting a mask for a specific index in an image with many indices."""
        cp_masks = np.array([
            [1, 1, 0, 0, 2, 2],
            [1, 0, 0, 2, 2, 2],
            [0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
            [0, 3, 3, 0, 0, 0],
            [3, 3, 0, 0, 0, 5]
        ])
        
        actual = manip.get_single_idx(cp_masks, 3)
        expected = np.array([
            [0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
            [0, 1, 1, 0, 0, 0],
            [1, 1, 0, 0, 0, 0]
        ], dtype=bool)
        
        np.testing.assert_array_equal(actual, expected)
    
    def test_bool_output(self):
        """Test that the output is boolean type with 0s and 1s."""
        cp_masks = np.array([
            [1, 1, 0],
            [0, 0, 2]
        ])
        
        result = manip.get_single_idx(cp_masks, 1, dtype=bool)
        
        assert result.dtype == bool, f"Expected bool dtype, got {result.dtype}"
        assert set(np.unique(result)) <= {0, 1}, "Output should only contain 0s and 1s"
    
    def test_uint16_output(self):
        """Test that the function works with uint16 output."""
        cp_masks = np.array([
            [1, 1, 0],
            [0, 0, 2]
        ])
        
        result = manip.get_single_idx(cp_masks, 1, dtype=np.uint16)
        expected = np.array([
            [1, 1, 0],
            [0, 0, 0]
        ], dtype=np.uint16)
        
        assert result.dtype == np.uint16, f"Expected uint16 dtype, got {result.dtype}"
        np.testing.assert_array_equal(result, expected)

class TestGetBbox:
    def test_get_rectangle_bbox(self):
        """Test getting the bounding box of a rectangle."""
        img = np.array([
            [0, 0, 0, 0, 0],
            [0, 1, 1, 1, 0],
            [0, 1, 1, 1, 0],
            [0, 1, 1, 1, 0],
            [0, 1, 1, 1, 0]
        ], dtype=np.uint8)

        actual = manip.get_bbox(img)
        expected = (1, 1, 3, 4)

        assert actual == expected

    def test_get_circle_bbox(self):
        """Test getting the bounding box of a circle."""
        img = np.array([
            [0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0],
            [0, 1, 1, 1, 0],
            [0, 0, 1, 0, 0],
            [0, 0, 0, 0, 0]
        ], dtype=np.uint8)

        actual = manip.get_bbox(img)
        expected = (1, 1, 3, 3)

        assert actual == expected

    def test_corner_object(self):
        """Test getting the bounding box of an object that is at the corner of the image."""
        img = np.array([
            [0, 0, 0, 0, 1],
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0]
        ], dtype=np.uint8)

        actual = manip.get_bbox(img)
        expected = (4, 0, 4, 0)

        assert actual == expected
