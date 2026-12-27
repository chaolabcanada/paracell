"""Test suites for testing the vision feature extraction classes."""

import numpy as np
import pytest
from helper import (
    assert_cell_has_stats,
    assert_no_prefixed_stats_on_cell,
    create_cell,
    create_fov_with_round_cell,
    empty_img,
)
from skimage import draw

from paracell.feature_extraction.vision import (
    BasicShapeAnalysis,
    ColocalizationAnalysis,
    CompartmentAnalysis,
    IntensityAnalysis,
    ObjectAnalysis,
)
from paracell.improcess.ops import cropped_img
from paracell.paradata import FOV

CHANNELS = ["DAPI", "FITC", "Cy3", "Cy5", "Cyan"]


@pytest.fixture(name="fov_with_rect_cell_mask")
def create_fov_with_rect_cell_mask():
    """FOV with 1 cell mask for a 0 to 20 square and no channels."""
    masks = np.zeros((2048, 2048))
    # Assign the bounding box to the entire cell.
    masks[0:20, 0:20] = 1

    fov = FOV(prefix="A1--W00001--P00001--Z00002--T00000")
    fov.set_masks(masks)
    fov.set_outlines(empty_img())

    return fov


@pytest.fixture(name="fov_with_round_cell_mask")
def create_fov_with_round_cell_mask():
    """FOV with the mask of a round cell at the position of `create_fov_with_round_cell`."""
    return create_fov_with_round_cell()[0]


class TestColocalizationAnalysis:
    """Tests for the Colocalization class."""

    def test_empty_channels(self, fov_with_rect_cell_mask):
        """Test colocalization when both FOV channels contain nothing."""
        fov = fov_with_rect_cell_mask
        fov.channels["DAPI"] = empty_img()
        fov.channels["Cyan"] = empty_img()

        cell = create_cell(fov)

        ColocalizationAnalysis().analyze_cell(cell, fov)

        assert_cell_has_stats(
            cell,
            {
                "COLOCALIZATION__Cyan_DAPI_Intersection_Coefficient": 0.0,
                "COLOCALIZATION__DAPI_Cyan_Intersection_Coefficient": 0.0,
                "COLOCALIZATION__Cyan_DAPI_Manders_Colocalization_Coefficient": 0.0,
                "COLOCALIZATION__DAPI_Cyan_Manders_Colocalization_Coefficient": 0.0,
                # Images of solid colours means pearson can't be calculated.
                # Blank images means manders can't be calculated.
                # So both default to 0.
                "COLOCALIZATION__Cyan_DAPI_Manders_Overlap_Coefficient": 0,
                "COLOCALIZATION__Cyan_DAPI_Pearson_Correlation_Coefficient": 0,
            },
        )

    def test_same_fully_filled_channels(self, fov_with_rect_cell_mask):
        """Test colocalization when both FOV channels are fully coloured."""
        fov = fov_with_rect_cell_mask
        fov.channels["DAPI"] = np.full(shape=(2048, 2048), fill_value=65535, dtype=np.uint16)
        fov.channels["Cyan"] = np.full(shape=(2048, 2048), fill_value=65535, dtype=np.uint16)

        cell = create_cell(fov)

        ColocalizationAnalysis().analyze_cell(cell, fov)

        assert_cell_has_stats(
            cell,
            {
                "COLOCALIZATION__Cyan_DAPI_Intersection_Coefficient": 1.0,
                "COLOCALIZATION__DAPI_Cyan_Intersection_Coefficient": 1.0,
                "COLOCALIZATION__Cyan_DAPI_Manders_Colocalization_Coefficient": 1.0,
                "COLOCALIZATION__DAPI_Cyan_Manders_Colocalization_Coefficient": 1.0,
                "COLOCALIZATION__Cyan_DAPI_Manders_Overlap_Coefficient": 1.0,
                # Pearson on images where all px are the same is nan, so it defaults to 0.
                "COLOCALIZATION__Cyan_DAPI_Pearson_Correlation_Coefficient": 0,
            },
        )

    def test_same_randomly_filled_channels(self, fov_with_rect_cell_mask):
        """Test colocalization when both FOV channels are the same noise."""
        fov = fov_with_rect_cell_mask
        np.random.seed(43)
        fov.channels["DAPI"] = np.random.randint(0, 256**2, (2048, 2048)).astype(np.uint16)
        fov.channels["Cyan"] = fov.channels["DAPI"]

        cell = create_cell(fov)

        ColocalizationAnalysis().analyze_cell(cell, fov)

        assert_cell_has_stats(
            cell,
            {
                "COLOCALIZATION__Cyan_DAPI_Intersection_Coefficient": 1.0,
                "COLOCALIZATION__DAPI_Cyan_Intersection_Coefficient": 1.0,
                # Despite being identical, these are not 1 bc thresholding.
                "COLOCALIZATION__Cyan_DAPI_Manders_Colocalization_Coefficient": 0.7744616831217678,
                "COLOCALIZATION__DAPI_Cyan_Manders_Colocalization_Coefficient": 0.7744616831217678,
                "COLOCALIZATION__Cyan_DAPI_Manders_Overlap_Coefficient": 1.0,
                "COLOCALIZATION__Cyan_DAPI_Pearson_Correlation_Coefficient": 1.0,
            },
        )

    def test_completely_different_channels(self, fov_with_rect_cell_mask):
        """Test colocalization for two FOV channels of completely different values."""
        fov = fov_with_rect_cell_mask

        # Create an alternating checkerboard for one channel.
        chan1 = np.indices((2048, 2048)).sum(axis=0) % 2

        # Opposite checkerboard for other.
        chan2 = chan1 ^ 1

        # Scale 1s them up to 255.
        chan1 *= 65535
        chan2 *= 65535

        fov.channels["DAPI"] = chan1.astype(np.uint16)
        fov.channels["Cyan"] = chan2.astype(np.uint16)

        cell = create_cell(fov)

        ColocalizationAnalysis().analyze_cell(cell, fov)

        assert_cell_has_stats(
            cell,
            {
                "COLOCALIZATION__Cyan_DAPI_Intersection_Coefficient": 0.0,
                "COLOCALIZATION__DAPI_Cyan_Intersection_Coefficient": 0.0,
                "COLOCALIZATION__Cyan_DAPI_Manders_Colocalization_Coefficient": 0.0,
                "COLOCALIZATION__DAPI_Cyan_Manders_Colocalization_Coefficient": 0.0,
                "COLOCALIZATION__Cyan_DAPI_Manders_Overlap_Coefficient": 0.0,
                "COLOCALIZATION__Cyan_DAPI_Pearson_Correlation_Coefficient": -1.0,
            },
        )

    def test_partially_overlapping_channels(self, fov_with_rect_cell_mask):
        """Test colocalization for generic FOVs consisting of noise."""
        fov = fov_with_rect_cell_mask
        np.random.seed(382)
        fov.channels["DAPI"] = np.random.randint(0, 256**2, (2048, 2048)).astype(np.uint16)
        fov.channels["Cyan"] = np.random.randint(0, 256**2, (2048, 2048)).astype(np.uint16)

        cell = create_cell(fov)

        ColocalizationAnalysis().analyze_cell(cell, fov)

        assert_cell_has_stats(
            cell,
            {
                "COLOCALIZATION__Cyan_DAPI_Intersection_Coefficient": 0.42857142857142855,
                "COLOCALIZATION__DAPI_Cyan_Intersection_Coefficient": 0.4540540540540541,
                "COLOCALIZATION__Cyan_DAPI_Manders_Colocalization_Coefficient": 0.45269016697588127,
                "COLOCALIZATION__DAPI_Cyan_Manders_Colocalization_Coefficient": 0.4741328808355049,
                "COLOCALIZATION__Cyan_DAPI_Manders_Overlap_Coefficient": 1.1404195725721995,
                "COLOCALIZATION__Cyan_DAPI_Pearson_Correlation_Coefficient": -0.037298675244331496,
            },
        )

    def test_all_channels_added(self, fov_with_rect_cell_mask):
        """Test that all the required channel combinations are added for colocalization."""
        blank_channel = empty_img()

        fov = fov_with_rect_cell_mask
        fov.channels["Cyan"] = np.copy(blank_channel)
        fov.channels["DAPI"] = np.copy(blank_channel)
        fov.channels["Cy3"] = np.copy(blank_channel)
        fov.channels["Cy5"] = np.copy(blank_channel)
        fov.channels["FITC"] = np.copy(blank_channel)

        cell = create_cell(fov)
        ColocalizationAnalysis().analyze_cell(cell, fov)

        combinations = [
            "Cy3_FITC",
            "Cy5_FITC",
            "Cyan_FITC",
            "DAPI_FITC",
            "Cy5_DAPI",
            "Cy5_DAPI",
            "Cyan_DAPI",
            "Cy3_Cyan",
            "Cy5_Cyan",
            "Cy3_Cy5",
        ]

        # We know the pcc will default to 0 for blank images.
        assert_cell_has_stats(
            cell, {f"COLOCALIZATION__{c}_Pearson_Correlation_Coefficient": 0 for c in combinations}
        )


class TestBasicShapeAnalysis:
    """Test suite for the BasicShapeAnalysis class."""

    def test_fully_filled_cell_mask(self, fov_with_rect_cell_mask):
        """Test on a cell who's mask is the entire bbox."""
        fov = fov_with_rect_cell_mask
        fov.channels["DAPI"] = empty_img()

        cell = create_cell(fov)

        BasicShapeAnalysis().analyze_cell(cell, fov)

        assert_cell_has_stats(
            cell,
            {
                "BASIC_SHAPE__Centroid_X": 9,
                "BASIC_SHAPE__Centroid_Y": 9,
                "BASIC_SHAPE__X1": 0,
                "BASIC_SHAPE__Y1": 0,
                "BASIC_SHAPE__X2": 19,
                "BASIC_SHAPE__Y2": 19,
                "BASIC_SHAPE__Total_Cell_Fill": 400,
                "BASIC_SHAPE__Total_BBox_Area": 361,
                "BASIC_SHAPE__Fill_Coverage": 1.10803324099723,
                "BASIC_SHAPE__Area": 361.0,
                "BASIC_SHAPE__Perimeter": 76.0,
                "BASIC_SHAPE__Elongation": 1.0,
                "BASIC_SHAPE__Convex_Perimeter": 76.0,
                "BASIC_SHAPE__Convex_Area": 361.0,
                "BASIC_SHAPE__Circularity": 0.7853981633974482,
                "BASIC_SHAPE__Convexity": 1.0,
                "BASIC_SHAPE__Solidity": 1.0,
                "BASIC_SHAPE__Aspect_Ratio": 1.0,
                "BASIC_SHAPE__Compactness": 0.7853981633974482,
            },
        )

    def test_round_cell(self):
        """Test on a circular cell."""
        fov, cell_fill = create_fov_with_round_cell(x=32, y=51, radius=9)
        fov.channels["DAPI"] = empty_img()
        fov.channels["DAPI"][cell_fill] = 65535

        cell = create_cell(fov)
        BasicShapeAnalysis().analyze_cell(cell, fov)

        assert_cell_has_stats(
            cell,
            {
                "BASIC_SHAPE__Centroid_X": 32,
                "BASIC_SHAPE__Centroid_Y": 51,
                "BASIC_SHAPE__X1": 24,
                "BASIC_SHAPE__Y1": 43,
                "BASIC_SHAPE__X2": 40,
                "BASIC_SHAPE__Y2": 59,
                "BASIC_SHAPE__Total_Cell_Fill": 249,
                "BASIC_SHAPE__Total_BBox_Area": 256,
                "BASIC_SHAPE__Fill_Coverage": 0.97265625,
                "BASIC_SHAPE__Area": 224.0,
                "BASIC_SHAPE__Perimeter": 54.62741661071777,
                "BASIC_SHAPE__Elongation": 1.0,
                "BASIC_SHAPE__Convex_Perimeter": 54.62741661071777,
                "BASIC_SHAPE__Convex_Area": 224.0,
                "BASIC_SHAPE__Circularity": 0.9432711611657616,
                "BASIC_SHAPE__Convexity": 1.0,
                "BASIC_SHAPE__Solidity": 1.0,
                "BASIC_SHAPE__Aspect_Ratio": 1.0,
                "BASIC_SHAPE__Compactness": 0.9432711611657616,
            },
        )

    def test_round_cell_with_empty_interior(self):
        """Test on a cell a hole in the interior."""
        masks = np.zeros((2048, 2048))

        # A cell with a hole in it.
        masks[draw.disk((20, 20), radius=9)] = 1
        masks[draw.disk((23, 18), radius=4)] = 0

        fov = FOV(prefix="A1--W00001--P00001--Z00002--T00000")
        fov.set_masks(masks)
        fov.set_outlines(empty_img())

        fov.channels["DAPI"] = empty_img()

        cell = create_cell(fov)

        BasicShapeAnalysis().analyze_cell(cell, fov)

        assert_cell_has_stats(
            cell,
            {
                "BASIC_SHAPE__Centroid_X": 20,
                "BASIC_SHAPE__Centroid_Y": 20,
                "BASIC_SHAPE__X1": 12,
                "BASIC_SHAPE__Y1": 12,
                "BASIC_SHAPE__X2": 28,
                "BASIC_SHAPE__Y2": 28,
                "BASIC_SHAPE__Total_Cell_Fill": 204,
                "BASIC_SHAPE__Total_BBox_Area": 256,
                "BASIC_SHAPE__Fill_Coverage": 0.796875,
                "BASIC_SHAPE__Area": 224.0,
                "BASIC_SHAPE__Perimeter": 54.62741661071777,
                "BASIC_SHAPE__Elongation": 1.0,
                "BASIC_SHAPE__Convex_Perimeter": 54.62741661071777,
                "BASIC_SHAPE__Convex_Area": 224.0,
                "BASIC_SHAPE__Circularity": 0.9432711611657616,
                "BASIC_SHAPE__Convexity": 1.0,
                "BASIC_SHAPE__Solidity": 1.0,
                "BASIC_SHAPE__Aspect_Ratio": 1.0,
                "BASIC_SHAPE__Compactness": 0.9432711611657616,
            },
        )

    def test_all_channels_added(self, fov_with_rect_cell_mask):
        """Test to ensure all channels have been added."""
        channels = ["DAPI", "FITC", "Cy3", "Cy5", "Cyan"]
        fov = fov_with_rect_cell_mask
        for chan in channels:
            fov.channels[chan] = empty_img()
        cell = create_cell(fov)

        BasicShapeAnalysis().analyze_cell(cell, fov)

        assert_cell_has_stats(
            cell, {f"BASIC_SHAPE__Cell_Coverage_of_{chan}": 0.0 for chan in channels}
        )

    def test_full_cell_channel_coverage(self, fov_with_round_cell_mask):
        """Test on a channel where the cell is entirely illuminated."""
        fov = fov_with_round_cell_mask
        fov.channels["DAPI"] = fov.masks * 65535
        cell = create_cell(fov)
        BasicShapeAnalysis().analyze_cell(cell, fov)

        assert_cell_has_stats(cell, {"BASIC_SHAPE__Cell_Coverage_of_DAPI": 65535.0})

    def test_partial_cell_channel_coverage(self):
        """Test on a channel where the cell is partially illuminated."""
        fov = create_fov_with_round_cell(x=10, y=10, radius=8)[0]

        # The channel is the left half of the cell filled in.
        dapi_chan = empty_img()
        dapi_chan[:, 0:10] = 65535
        fov.channels["DAPI"] = dapi_chan

        cell = create_cell(fov)
        BasicShapeAnalysis().analyze_cell(cell, fov)

        assert_cell_has_stats(cell, {"BASIC_SHAPE__Cell_Coverage_of_DAPI": 30220.80310880829})

    def test_no_cell_channel_coverage(self, fov_with_round_cell_mask):
        """Test on a channel where the cell is not at all illuminated."""
        fov = fov_with_round_cell_mask
        fov.channels["DAPI"] = empty_img()

        cell = create_cell(fov)
        BasicShapeAnalysis().analyze_cell(cell, fov)

        assert_cell_has_stats(cell, {"BASIC_SHAPE__Cell_Coverage_of_DAPI": 0.0})


class TestIntensityAnalysis:
    """Test suite for the IntensityAnalysis class."""

    def test_empty_intensity(self, fov_with_rect_cell_mask):
        """Test intensity for an empty channel."""
        fov = fov_with_rect_cell_mask
        fov.channels["DAPI"] = empty_img()
        cell = create_cell(fov)

        IntensityAnalysis().analyze_cell(cell, fov)

        # All stats should be 0 for empty fov channel.
        assert_cell_has_stats(
            cell,
            {
                "INTENSITY__Total_DAPI_Intensity": 0.0,
                "INTENSITY__Average_DAPI_Intensity": 0.0,
                "INTENSITY__25th_Percentile_DAPI_Intensity": 0.0,
                "INTENSITY__Median_DAPI_Intensity": 0.0,
                "INTENSITY__75th_Percentile_DAPI_Intensity": 0.0,
                "INTENSITY__STD_DAPI_Intensity": 0.0,
            },
        )

    def test_full_intensity(self, fov_with_rect_cell_mask):
        """Test intensity for fully lit channel."""
        fov = fov_with_rect_cell_mask
        fov.channels["DAPI"] = np.full(shape=(2048, 2048), fill_value=65535, dtype=np.uint16)
        cell = create_cell(fov)

        IntensityAnalysis().analyze_cell(cell, fov)

        assert_cell_has_stats(
            cell,
            {
                "INTENSITY__Total_DAPI_Intensity": 26214000.0,
                "INTENSITY__Average_DAPI_Intensity": 65535.0,
                "INTENSITY__25th_Percentile_DAPI_Intensity": 65535.0,
                "INTENSITY__Median_DAPI_Intensity": 65535.0,
                "INTENSITY__75th_Percentile_DAPI_Intensity": 65535.0,
                "INTENSITY__STD_DAPI_Intensity": 0.0,
            },
        )

    def test_multichannel_intensity(self, fov_with_rect_cell_mask):
        """Test that intensity is calculated for all channels."""
        # Ensure all channels are added.

        fov = fov_with_rect_cell_mask
        for chan in CHANNELS:
            fov.channels[chan] = np.zeros((2048, 2048))
        cell = create_cell(fov)

        IntensityAnalysis().analyze_cell(cell, fov)

        assert_cell_has_stats(
            cell, {f"INTENSITY__Average_{chan}_Intensity": 0.0 for chan in CHANNELS}
        )

    def test_random_intensity(self):
        """Test intensity calculations on a channel of random noise."""
        fov, _ = create_fov_with_round_cell(x=341, y=155, radius=16)

        np.random.seed(382)
        fov.channels["FITC"] = np.random.randint(0, 256**2, (2048, 2048)).astype(np.uint16)

        cell = create_cell(fov)
        IntensityAnalysis().analyze_cell(cell, fov)

        assert_cell_has_stats(
            cell,
            {
                "INTENSITY__Total_FITC_Intensity": 26669520,
                "INTENSITY__Average_FITC_Intensity": 33631.172761664566,
                "INTENSITY__25th_Percentile_FITC_Intensity": 18795.0,
                "INTENSITY__Median_FITC_Intensity": 33900.0,
                "INTENSITY__75th_Percentile_FITC_Intensity": 50095.0,
                "INTENSITY__STD_FITC_Intensity": 21093.56067184519,
            },
        )


class TestObjectAnalysis:
    """Test suite for the ObjectAnalysis class."""

    def test_round_cell(self):
        """Test object analysis with a round cell channel of that cell."""

        fov, circ = create_fov_with_round_cell(x=20, y=20, radius=9)

        chan = empty_img()
        chan[circ] = 65535
        fov.channels["FITC"] = chan

        cell = create_cell(fov)

        ObjectAnalysis().analyze_cell(cell, fov)

        assert_cell_has_stats(
            cell,
            {
                "OBJECT__Largest_FITC_Object_Perimeter": 54.62741661071777,
                "OBJECT__Largest_FITC_Object_Area": 224.0,
                "OBJECT__Largest_FITC_Object_Convex_Perimeter": 54.62741661071777,
                "OBJECT__Largest_FITC_Object_Convex_Area": 224.0,
                "OBJECT__Largest_FITC_Object_Min_Enclosing_Radius": 8.944372177124023,
                "OBJECT__FITC_Object_Count": 1,
                "OBJECT__Max_FITC_Object_Area": 224.0,
                "OBJECT__Mean_FITC_Object_Area": 224.0,
                "OBJECT__STD_FITC_Object_Area": 0.0,
                "OBJECT__Min_FITC_Object_Area": 224.0,
                "OBJECT__25th_Percentile_FITC_Object_Area": 224.0,
                "OBJECT__Median_FITC_Object_Area": 224.0,
                "OBJECT__75th_Percentile_FITC_Object_Area": 224.0,
                "OBJECT__Max_FITC_Object_Perimeter": 54.62741661071777,
                "OBJECT__Mean_FITC_Object_Perimeter": 54.62741661071777,
                "OBJECT__STD_FITC_Object_Perimeter": 0.0,
                "OBJECT__Min_FITC_Object_Perimeter": 54.62741661071777,
                "OBJECT__25th_Percentile_FITC_Object_Perimeter": 54.62741661071777,
                "OBJECT__Median_FITC_Object_Perimeter": 54.62741661071777,
                "OBJECT__75th_Percentile_FITC_Object_Perimeter": 54.62741661071777,
                "OBJECT__Max_FITC_Object_Convex_Perimeter": 54.62741661071777,
                "OBJECT__Mean_FITC_Object_Convex_Perimeter": 54.62741661071777,
                "OBJECT__STD_FITC_Object_Convex_Perimeter": 0.0,
                "OBJECT__Min_FITC_Object_Convex_Perimeter": 54.62741661071777,
                "OBJECT__25th_Percentile_FITC_Object_Convex_Perimeter": 54.62741661071777,
                "OBJECT__Median_FITC_Object_Convex_Perimeter": 54.62741661071777,
                "OBJECT__75th_Percentile_FITC_Object_Convex_Perimeter": 54.62741661071777,
                "OBJECT__Max_FITC_Object_Convex_Area": 224.0,
                "OBJECT__Mean_FITC_Object_Convex_Area": 224.0,
                "OBJECT__STD_FITC_Object_Convex_Area": 0.0,
                "OBJECT__Min_FITC_Object_Convex_Area": 224.0,
                "OBJECT__25th_Percentile_FITC_Object_Convex_Area": 224.0,
                "OBJECT__Median_FITC_Object_Convex_Area": 224.0,
                "OBJECT__75th_Percentile_FITC_Object_Convex_Area": 224.0,
                "OBJECT__Max_FITC_Object_Min_Enclosing_Radius": 8.944372177124023,
                "OBJECT__Mean_FITC_Object_Min_Enclosing_Radius": 8.944372177124023,
                "OBJECT__STD_FITC_Object_Min_Enclosing_Radius": 0.0,
                "OBJECT__Min_FITC_Object_Min_Enclosing_Radius": 8.944372177124023,
                "OBJECT__25th_Percentile_FITC_Object_Min_Enclosing_Radius": 8.944372177124023,
                "OBJECT__Median_FITC_Object_Min_Enclosing_Radius": 8.944372177124023,
                "OBJECT__75th_Percentile_FITC_Object_Min_Enclosing_Radius": 8.944372177124023,
                "OBJECT__Max_FITC_Object_Distance_From_Center_of_Mass": 0.0,
                "OBJECT__Mean_FITC_Object_Distance_From_Center_of_Mass": 0.0,
                "OBJECT__STD_FITC_Object_Distance_From_Center_of_Mass": 0.0,
                "OBJECT__Min_FITC_Object_Distance_From_Center_of_Mass": 0.0,
                "OBJECT__25th_Percentile_FITC_Object_Distance_From_Center_of_Mass": 0.0,
                "OBJECT__Median_FITC_Object_Distance_From_Center_of_Mass": 0.0,
                "OBJECT__75th_Percentile_FITC_Object_Distance_From_Center_of_Mass": 0.0,
            },
        )

    def test_empty_channel(self, fov_with_round_cell_mask):
        """Test on an empty channel, ie one without the cell."""
        fov = fov_with_round_cell_mask
        fov.channels["FITC"] = empty_img()

        cell = create_cell(fov)
        ObjectAnalysis().analyze_cell(cell, fov)

        # Ensure all the properties are defaulted to 0.
        assert_cell_has_stats(
            cell,
            {
                "OBJECT__Largest_FITC_Object_Perimeter": 0.0,
                "OBJECT__Largest_FITC_Object_Convex_Perimeter": 0.0,
                "OBJECT__Largest_FITC_Object_Convex_Area": 0.0,
                "OBJECT__Largest_FITC_Object_Min_Enclosing_Radius": 0.0,
                "OBJECT__Largest_FITC_Object_Area": 0.0,
                "OBJECT__FITC_Object_Count": 0,
                "OBJECT__Max_FITC_Object_Perimeter": 0.0,
                "OBJECT__Mean_FITC_Object_Perimeter": 0.0,
                "OBJECT__STD_FITC_Object_Perimeter": 0.0,
                "OBJECT__Min_FITC_Object_Perimeter": 0.0,
                "OBJECT__25th_Percentile_FITC_Object_Perimeter": 0.0,
                "OBJECT__Median_FITC_Object_Perimeter": 0.0,
                "OBJECT__75th_Percentile_FITC_Object_Perimeter": 0.0,
                "OBJECT__Max_FITC_Object_Convex_Perimeter": 0.0,
                "OBJECT__Mean_FITC_Object_Convex_Perimeter": 0.0,
                "OBJECT__STD_FITC_Object_Convex_Perimeter": 0.0,
                "OBJECT__Min_FITC_Object_Convex_Perimeter": 0.0,
                "OBJECT__25th_Percentile_FITC_Object_Convex_Perimeter": 0.0,
                "OBJECT__Median_FITC_Object_Convex_Perimeter": 0.0,
                "OBJECT__75th_Percentile_FITC_Object_Convex_Perimeter": 0.0,
                "OBJECT__Max_FITC_Object_Convex_Area": 0.0,
                "OBJECT__Mean_FITC_Object_Convex_Area": 0.0,
                "OBJECT__STD_FITC_Object_Convex_Area": 0.0,
                "OBJECT__Min_FITC_Object_Convex_Area": 0.0,
                "OBJECT__25th_Percentile_FITC_Object_Convex_Area": 0.0,
                "OBJECT__Median_FITC_Object_Convex_Area": 0.0,
                "OBJECT__75th_Percentile_FITC_Object_Convex_Area": 0.0,
                "OBJECT__Max_FITC_Object_Min_Enclosing_Radius": 0.0,
                "OBJECT__Mean_FITC_Object_Min_Enclosing_Radius": 0.0,
                "OBJECT__STD_FITC_Object_Min_Enclosing_Radius": 0.0,
                "OBJECT__Min_FITC_Object_Min_Enclosing_Radius": 0.0,
                "OBJECT__25th_Percentile_FITC_Object_Min_Enclosing_Radius": 0.0,
                "OBJECT__Median_FITC_Object_Min_Enclosing_Radius": 0.0,
                "OBJECT__75th_Percentile_FITC_Object_Min_Enclosing_Radius": 0.0,
                "OBJECT__Max_FITC_Object_Area": 0.0,
                "OBJECT__Mean_FITC_Object_Area": 0.0,
                "OBJECT__STD_FITC_Object_Area": 0.0,
                "OBJECT__Min_FITC_Object_Area": 0.0,
                "OBJECT__25th_Percentile_FITC_Object_Area": 0.0,
                "OBJECT__Median_FITC_Object_Area": 0.0,
                "OBJECT__75th_Percentile_FITC_Object_Area": 0.0,
                "OBJECT__Max_FITC_Object_Distance_From_Center_of_Mass": 0.0,
                "OBJECT__Mean_FITC_Object_Distance_From_Center_of_Mass": 0.0,
                "OBJECT__STD_FITC_Object_Distance_From_Center_of_Mass": 0.0,
                "OBJECT__Min_FITC_Object_Distance_From_Center_of_Mass": 0.0,
                "OBJECT__25th_Percentile_FITC_Object_Distance_From_Center_of_Mass": 0.0,
                "OBJECT__Median_FITC_Object_Distance_From_Center_of_Mass": 0.0,
                "OBJECT__75th_Percentile_FITC_Object_Distance_From_Center_of_Mass": 0.0,
            },
        )

    def test_two_objects_in_cell(self):
        """Test a cell and channel where two objects inside the cell mask."""
        masks = np.zeros((2048, 2048))
        masks[draw.disk((20, 20), radius=15)] = 1

        fov = FOV(prefix="A1--W00001--P00001--Z00002--T00000")
        fov.set_masks(masks)
        fov.set_outlines(empty_img())

        chan = empty_img()
        chan[draw.disk((13, 24), radius=5)] = 52613
        chan[draw.disk((25, 12), radius=3)] = 65535

        fov.channels["FITC"] = chan

        cell = create_cell(fov)

        ObjectAnalysis().analyze_cell(cell, fov)

        # Ensure that the two cells are noticed.
        assert_cell_has_stats(
            cell,
            {
                "OBJECT__FITC_Object_Count": 2,
                # This is a bit off from the pi*r^2 approximation
                # but opencv should be getting it right.
                "OBJECT__Largest_FITC_Object_Area": 56.0,
                "OBJECT__Mean_FITC_Object_Area": 36.0,
            },
        )

    def test_fully_filled_bbox_with_hole(self, fov_with_rect_cell_mask):
        """Test a rectangular cell which has a hole in it."""

        fov: FOV = fov_with_rect_cell_mask

        # the channel is the mask with a hole(and scaled to max intensity)
        chan = np.copy(fov.masks.astype(np.uint16))
        chan[3:8, 3:8] = 0
        chan *= 65535
        fov.channels["FITC"] = chan

        cell = create_cell(fov)

        ObjectAnalysis().analyze_cell(cell, fov)

        assert_cell_has_stats(
            cell, {"OBJECT__Largest_FITC_Object_Perimeter": 76.0, "OBJECT__FITC_Object_Count": 1}
        )

    def test_all_channels_added(self, fov_with_rect_cell_mask):
        """Test to make sure the data for all channels are added."""
        fov = fov_with_rect_cell_mask

        for chan in CHANNELS:
            fov.channels[chan] = np.zeros((2048, 2048)).astype(np.uint16)

        cell = create_cell(fov)

        ObjectAnalysis().analyze_cell(cell, fov)

        assert_cell_has_stats(
            cell, {f"OBJECT__Largest_{chan}_Object_Perimeter": 0.0 for chan in CHANNELS}
        )


class TestCompartmentAnalysis:
    """Test suite for the CompartmentAnalysis class."""

    def test_no_nucleus(self, fov_with_rect_cell_mask):
        """Test when there is nothing in the nuclear channel for the cell."""

        analysis = CompartmentAnalysis()

        fov: FOV = fov_with_rect_cell_mask
        fov.channels["DAPI"] = np.zeros((2048, 2048)).astype(np.uint16)
        cell = create_cell(fov)

        analysis.analyze_cell(cell, fov)

        assert_no_prefixed_stats_on_cell(cell, analysis.prefix)

    def test_cell_is_nucleus(self):
        """Test when the nucleus takes up the entire cell."""

        analysis = CompartmentAnalysis()

        fov, circ = create_fov_with_round_cell(x=90, y=45, radius=6)

        chan = empty_img()
        chan[circ] = 65535
        fov.channels["DAPI"] = chan

        cell = create_cell(fov)
        analysis.analyze_cell(cell, fov)

        assert_cell_has_stats(
            cell,
            {
                "COMPARTMENT__Total_Nuclear-localized_DAPI_Intensity": 1638375,
                "COMPARTMENT__Minimum_Nuclear-localized_DAPI_Intensity": 0,
                "COMPARTMENT__Average_Nuclear-localized_DAPI_Intensity": 13540.289256198346,
                "COMPARTMENT__Maximum_Nuclear-localized_DAPI_Intensity": 65535,
                "COMPARTMENT__25th_Percentile_Nuclear-localized_DAPI_Intensity": 0.0,
                "COMPARTMENT__Median_Nuclear-localized_DAPI_Intensity": 0.0,
                "COMPARTMENT__75th_Percentile_Nuclear-localized_DAPI_Intensity": 0.0,
                "COMPARTMENT__STD_Nuclear-localized_DAPI_Intensity": 26533.439717900095,
                "COMPARTMENT__Total_Cytoplasm-localized_DAPI_Intensity": 0,
                "COMPARTMENT__Minimum_Cytoplasm-localized_DAPI_Intensity": 0,
                "COMPARTMENT__Average_Cytoplasm-localized_DAPI_Intensity": 0.0,
                "COMPARTMENT__Maximum_Cytoplasm-localized_DAPI_Intensity": 0,
                "COMPARTMENT__25th_Percentile_Cytoplasm-localized_DAPI_Intensity": 0.0,
                "COMPARTMENT__Median_Cytoplasm-localized_DAPI_Intensity": 0.0,
                "COMPARTMENT__75th_Percentile_Cytoplasm-localized_DAPI_Intensity": 0.0,
                "COMPARTMENT__STD_Cytoplasm-localized_DAPI_Intensity": 0.0,
                "COMPARTMENT__Total_Periphery-localized_DAPI_Intensity": 5504940,
                "COMPARTMENT__Minimum_Periphery-localized_DAPI_Intensity": 0,
                "COMPARTMENT__Average_Periphery-localized_DAPI_Intensity": 45495.371900826445,
                "COMPARTMENT__Maximum_Periphery-localized_DAPI_Intensity": 65535,
                "COMPARTMENT__25th_Percentile_Periphery-localized_DAPI_Intensity": 0.0,
                "COMPARTMENT__Median_Periphery-localized_DAPI_Intensity": 65535.0,
                "COMPARTMENT__75th_Percentile_Periphery-localized_DAPI_Intensity": 65535.0,
                "COMPARTMENT__STD_Periphery-localized_DAPI_Intensity": 30194.541445866544,
                "COMPARTMENT__Nuclear-localized_Proportion_of_DAPI": 0.22935779816513763,
                "COMPARTMENT__Periphery-localized_Proportion_of_DAPI": 0.7706422018348624,
                "COMPARTMENT__Cytoplasm-localized_Proportion_of_DAPI": 0.0,
                "COMPARTMENT__Total_Compartmental_Localization_Proportion_of_DAPI": 1.0,
            },
        )

    def test_tiny_nucleus(self, fov_with_round_cell_mask):
        """Test on a cell where the nucleus is a single pixel,
        to ensure the proportion stats aren't calculated."""

        analysis = CompartmentAnalysis()
        fov = fov_with_round_cell_mask
        cell = create_cell(fov)

        nuclear_fill_channel = empty_img()
        nuclear_fill_channel[45, 101] = 65535
        fov.channels["DAPI"] = nuclear_fill_channel

        cell = create_cell(fov)
        analysis.analyze_cell(cell, fov)

        # Ensure proportion stat aren't calculated.
        assert_no_prefixed_stats_on_cell(cell, "COMPARTMENT__Nuclear-localized proportion of")

    def test_cell_general_case(self):
        """Test on a general round cell with a nucleus around half the size."""

        analysis = CompartmentAnalysis()

        cell_fill = draw.disk((51, 78), radius=10)
        nucleus_fill = draw.disk((54, 81), radius=6)

        masks = empty_img()
        masks[cell_fill] = 1

        fov = FOV(prefix="A1--W00001--P00001--Z00002--T00000")
        fov.set_masks(masks)
        fov.set_outlines(empty_img())

        nuclear_fill_channel = empty_img()
        nuclear_fill_channel[nucleus_fill] = 65535
        fov.channels["DAPI"] = nuclear_fill_channel

        cell_fill_chan = empty_img()
        cell_fill_chan[cell_fill] = 65535
        fov.channels["FITC"] = cell_fill_chan

        cell = create_cell(fov)

        analysis.analyze_cell(cell, fov)

        assert_cell_has_stats(
            cell,
            {
                "COMPARTMENT__Total_Nuclear-localized_DAPI_Intensity": 4980660,
                "COMPARTMENT__Minimum_Nuclear-localized_DAPI_Intensity": 0,
                "COMPARTMENT__Average_Nuclear-localized_DAPI_Intensity": 13796.842105263158,
                "COMPARTMENT__Maximum_Nuclear-localized_DAPI_Intensity": 65535,
                "COMPARTMENT__25th_Percentile_Nuclear-localized_DAPI_Intensity": 0.0,
                "COMPARTMENT__Median_Nuclear-localized_DAPI_Intensity": 0.0,
                "COMPARTMENT__75th_Percentile_Nuclear-localized_DAPI_Intensity": 0.0,
                "COMPARTMENT__STD_Nuclear-localized_DAPI_Intensity": 26717.469851968744,
                "COMPARTMENT__Total_Cytoplasm-localized_DAPI_Intensity": 0,
                "COMPARTMENT__Minimum_Cytoplasm-localized_DAPI_Intensity": 0,
                "COMPARTMENT__Average_Cytoplasm-localized_DAPI_Intensity": 0.0,
                "COMPARTMENT__Maximum_Cytoplasm-localized_DAPI_Intensity": 0,
                "COMPARTMENT__25th_Percentile_Cytoplasm-localized_DAPI_Intensity": 0.0,
                "COMPARTMENT__Median_Cytoplasm-localized_DAPI_Intensity": 0.0,
                "COMPARTMENT__75th_Percentile_Cytoplasm-localized_DAPI_Intensity": 0.0,
                "COMPARTMENT__STD_Cytoplasm-localized_DAPI_Intensity": 0.0,
                "COMPARTMENT__Total_Periphery-localized_DAPI_Intensity": 2031585,
                "COMPARTMENT__Minimum_Periphery-localized_DAPI_Intensity": 0,
                "COMPARTMENT__Average_Periphery-localized_DAPI_Intensity": 5627.659279778393,
                "COMPARTMENT__Maximum_Periphery-localized_DAPI_Intensity": 65535,
                "COMPARTMENT__25th_Percentile_Periphery-localized_DAPI_Intensity": 0.0,
                "COMPARTMENT__Median_Periphery-localized_DAPI_Intensity": 0.0,
                "COMPARTMENT__75th_Percentile_Periphery-localized_DAPI_Intensity": 0.0,
                "COMPARTMENT__STD_Periphery-localized_DAPI_Intensity": 18361.320811178077,
                "COMPARTMENT__Nuclear-localized_Proportion_of_DAPI": 0.7102803738317757,
                "COMPARTMENT__Periphery-localized_Proportion_of_DAPI": 0.2897196261682243,
                "COMPARTMENT__Cytoplasm-localized_Proportion_of_DAPI": 0.0,
                "COMPARTMENT__Total_Compartmental_Localization_Proportion_of_DAPI": 1.0,
                "COMPARTMENT__Total_Nuclear-localized_FITC_Intensity": 4980660,
                "COMPARTMENT__Minimum_Nuclear-localized_FITC_Intensity": 0,
                "COMPARTMENT__Average_Nuclear-localized_FITC_Intensity": 13796.842105263158,
                "COMPARTMENT__Maximum_Nuclear-localized_FITC_Intensity": 65535,
                "COMPARTMENT__25th_Percentile_Nuclear-localized_FITC_Intensity": 0.0,
                "COMPARTMENT__Median_Nuclear-localized_FITC_Intensity": 0.0,
                "COMPARTMENT__75th_Percentile_Nuclear-localized_FITC_Intensity": 0.0,
                "COMPARTMENT__STD_Nuclear-localized_FITC_Intensity": 26717.469851968744,
                "COMPARTMENT__Total_Cytoplasm-localized_FITC_Intensity": 4521915,
                "COMPARTMENT__Minimum_Cytoplasm-localized_FITC_Intensity": 0,
                "COMPARTMENT__Average_Cytoplasm-localized_FITC_Intensity": 12526.080332409972,
                "COMPARTMENT__Maximum_Cytoplasm-localized_FITC_Intensity": 65535,
                "COMPARTMENT__25th_Percentile_Cytoplasm-localized_FITC_Intensity": 0.0,
                "COMPARTMENT__Median_Cytoplasm-localized_FITC_Intensity": 0.0,
                "COMPARTMENT__75th_Percentile_Cytoplasm-localized_FITC_Intensity": 0.0,
                "COMPARTMENT__STD_Cytoplasm-localized_FITC_Intensity": 25768.08076071052,
                "COMPARTMENT__Total_Periphery-localized_FITC_Intensity": 10485600,
                "COMPARTMENT__Minimum_Periphery-localized_FITC_Intensity": 0,
                "COMPARTMENT__Average_Periphery-localized_FITC_Intensity": 29045.983379501384,
                "COMPARTMENT__Maximum_Periphery-localized_FITC_Intensity": 65535,
                "COMPARTMENT__25th_Percentile_Periphery-localized_FITC_Intensity": 0.0,
                "COMPARTMENT__Median_Periphery-localized_FITC_Intensity": 0.0,
                "COMPARTMENT__75th_Percentile_Periphery-localized_FITC_Intensity": 65535.0,
                "COMPARTMENT__STD_Periphery-localized_FITC_Intensity": 32555.481417011066,
                "COMPARTMENT__Nuclear-localized_Proportion_of_FITC": 0.24918032786885247,
                "COMPARTMENT__Periphery-localized_Proportion_of_FITC": 0.5245901639344263,
                "COMPARTMENT__Cytoplasm-localized_Proportion_of_FITC": 0.2262295081967213,
                "COMPARTMENT__Total_Compartmental_Localization_Proportion_of_FITC": 1.0,
            },
        )

    def test_cell_with_empty_non_nuclear_channel(self):
        """Test on a cell with a nucleus and but another channel is empty."""
        analysis = CompartmentAnalysis()

        masks = empty_img()
        masks[draw.disk((100, 50), radius=20)] = 1

        fov = FOV(prefix="A1--W00001--P00001--Z00002--T00000")
        fov.set_masks(masks)
        fov.set_outlines(empty_img())

        nuclear_fill_channel = empty_img()
        nuclear_fill_channel[draw.disk((100, 50), radius=15)] = 65535
        fov.channels["DAPI"] = nuclear_fill_channel

        fov.channels["FITC"] = empty_img()

        cell = create_cell(fov)

        analysis.analyze_cell(cell, fov)

        assert_cell_has_stats(
            cell,
            {
                "COMPARTMENT__Nuclear-localized_Proportion_of_DAPI": 1.0,
                "COMPARTMENT__Periphery-localized_Proportion_of_DAPI": 0.0,
                "COMPARTMENT__Cytoplasm-localized_Proportion_of_DAPI": 0.0,
                "COMPARTMENT__Total_Nuclear-localized_FITC_Intensity": 0,
                "COMPARTMENT__Minimum_Nuclear-localized_FITC_Intensity": 0,
                "COMPARTMENT__Average_Nuclear-localized_FITC_Intensity": 0.0,
                "COMPARTMENT__Maximum_Nuclear-localized_FITC_Intensity": 0,
                "COMPARTMENT__25th_Percentile_Nuclear-localized_FITC_Intensity": 0.0,
                "COMPARTMENT__Median_Nuclear-localized_FITC_Intensity": 0.0,
                "COMPARTMENT__75th_Percentile_Nuclear-localized_FITC_Intensity": 0.0,
                "COMPARTMENT__STD_Nuclear-localized_FITC_Intensity": 0.0,
                "COMPARTMENT__Total_Cytoplasm-localized_FITC_Intensity": 0,
                "COMPARTMENT__Minimum_Cytoplasm-localized_FITC_Intensity": 0,
                "COMPARTMENT__Average_Cytoplasm-localized_FITC_Intensity": 0.0,
                "COMPARTMENT__Maximum_Cytoplasm-localized_FITC_Intensity": 0,
                "COMPARTMENT__25th_Percentile_Cytoplasm-localized_FITC_Intensity": 0.0,
                "COMPARTMENT__Median_Cytoplasm-localized_FITC_Intensity": 0.0,
                "COMPARTMENT__75th_Percentile_Cytoplasm-localized_FITC_Intensity": 0.0,
                "COMPARTMENT__STD_Cytoplasm-localized_FITC_Intensity": 0.0,
                "COMPARTMENT__Total_Periphery-localized_FITC_Intensity": 0,
                "COMPARTMENT__Minimum_Periphery-localized_FITC_Intensity": 0,
                "COMPARTMENT__Average_Periphery-localized_FITC_Intensity": 0.0,
                "COMPARTMENT__Maximum_Periphery-localized_FITC_Intensity": 0,
                "COMPARTMENT__25th_Percentile_Periphery-localized_FITC_Intensity": 0.0,
                "COMPARTMENT__Median_Periphery-localized_FITC_Intensity": 0.0,
                "COMPARTMENT__75th_Percentile_Periphery-localized_FITC_Intensity": 0.0,
                "COMPARTMENT__STD_Periphery-localized_FITC_Intensity": 0.0,
            },
        )

    def test_double_nucleus(self):
        """Test on cell with two non-overlapping objects in the nuclear channel."""

        analysis = CompartmentAnalysis()

        cell_fill = draw.disk((100, 50), radius=20)

        masks = empty_img()
        masks[cell_fill] = 1

        fov = FOV(prefix="A1--W00001--P00001--Z00002--T00000")
        fov.set_masks(masks)
        fov.set_outlines(empty_img())

        nuclear_fill_channel = empty_img()
        nuclear_fill_channel[draw.disk((106, 60), radius=6)] = 65535
        nuclear_fill_channel[draw.disk((87, 40), radius=6)] = 65535
        fov.channels["DAPI"] = nuclear_fill_channel

        cell = create_cell(fov)

        analysis.analyze_cell(cell, fov)

        # Check the area to see all pieces are accounted for.
        assert_cell_has_stats(
            cell,
            {
                "COMPARTMENT__Total_Nuclear-localized_DAPI_Intensity": 6356895,
                "COMPARTMENT__Total_Cytoplasm-localized_DAPI_Intensity": 2752470,
                "COMPARTMENT__Total_Periphery-localized_DAPI_Intensity": 4128705,
            },
        )

    def test_calculate_intensity_features_normal_cell(self, fov_with_rect_cell_mask):
        """Test the intensity calculations on a normal round cell."""

        fov: FOV = fov_with_rect_cell_mask
        fov.channels["DAPI"] = fov.masks.astype(np.uint16) * 65535
        cell = create_cell(fov)

        intensity_image = cropped_img(fov.get_channel("DAPI"), cell.bbox)

        CompartmentAnalysis.calculate_intensity_features(cell, intensity_image, "Feature")

        assert_cell_has_stats(
            cell,
            {
                "COMPARTMENT__Total_Feature_Intensity": 26214000,
                "COMPARTMENT__Minimum_Feature_Intensity": 65535,
                "COMPARTMENT__Average_Feature_Intensity": 65535.0,
                "COMPARTMENT__Maximum_Feature_Intensity": 65535,
                "COMPARTMENT__25th_Percentile_Feature_Intensity": 65535.0,
                "COMPARTMENT__Median_Feature_Intensity": 65535.0,
                "COMPARTMENT__75th_Percentile_Feature_Intensity": 65535.0,
                "COMPARTMENT__STD_Feature_Intensity": 0.0,
            },
        )
