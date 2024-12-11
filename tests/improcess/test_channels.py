import numpy as np
from paracell.improcess.channels import add_thresh_channels
from paracell.paradata import FOV

class TestAddThreshChannel:
    def test_empty_fov(self):
        """Test adding threshold channels to an empty FOV with no channels."""
        fov = FOV("test")
        
        add_thresh_channels(fov)

        assert len(fov.processed_channels) == 0, "Unexpected processed channels added for an empty FOV."
    
    def test_fov_without_thresh_chans(self):
        """Test adding threshold channels to an FOV with no threshold channels."""
        fitc_channel = np.array([
            [1, 10, 53],
            [0, 67, 88],
            [1, 5, 76]
        ], dtype=np.uint16)
        dapi_channel = np.array([
            [2, 73, 10],
            [92, 77, 88],
            [1, 70, 14]
        ], dtype=np.uint16)

        fov = FOV("test")
        fov.channels["FITC"] = fitc_channel
        fov.channels["DAPI"] = dapi_channel

        add_thresh_channels(fov)

        expected_fitc = np.array([
            [0, 0, 1],
            [0, 1, 1],
            [0, 0, 1]
        ])
        expected_dapi = np.array([
            [0, 1, 0],
            [1, 1, 1],
            [0, 1, 0]
        ])

        np.testing.assert_array_equal(fov.get_processed_channel("thresh", "FITC"), expected_fitc)
        np.testing.assert_array_equal(fov.get_processed_channel("thresh", "DAPI"), expected_dapi)
        assert len(fov.processed_channels) == 2, "Unexpected number of processed channels added."
    
    def test_fov_with_thresh_chans(self):
        """Test adding threshold channels to an FOV with threshold channels."""
        fitc_channel = np.array([
            [1, 10, 53],
            [0, 67, 88],
            [1, 5, 76]
        ], dtype=np.uint16)

        expected_fitc = np.ones_like(fitc_channel)

        fov = FOV("test")
        fov.channels["FITC"] = fitc_channel
        # Add an incorrect threshold channel, to test that it is not overwritten.
        fov.add_processed_channel("thresh", "FITC", expected_fitc.copy())

        add_thresh_channels(fov)

        np.testing.assert_array_equal(fov.get_processed_channel("thresh", "FITC"), expected_fitc)
        assert len(fov.processed_channels) == 1, "Unexpected number of processed channels added."
