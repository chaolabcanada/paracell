"""Strict numerical parity tests for vectorized vision.py kernels against mahotas & skimage."""

import mahotas.features as mhf
import numpy as np
import pytest

from paracell.feature_extraction.vision import (
    TextureAnalysis,
    fast_haralick_mean,
    fast_zernike_moments,
)
from paracell.manager import FOVManager
from paracell.paradata import FOV


@pytest.mark.parametrize("seed", [0, 42, 99])
def test_fast_haralick_matches_mahotas_machine_epsilon(seed):
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 256, size=(96, 112), dtype=np.uint8)
    ref = mhf.haralick(img, return_mean=True)
    got = fast_haralick_mean(img)
    np.testing.assert_allclose(got, ref, rtol=1e-11, atol=1e-11)


def test_fast_haralick_edge_cases():
    # Constant non-zero and all-zero crops
    for val in [0, 128, 255]:
        img = np.full((32, 32), val, dtype=np.uint8)
        ref = mhf.haralick(img, return_mean=True)
        got = fast_haralick_mean(img)
        np.testing.assert_allclose(got, ref, rtol=1e-10, atol=1e-10)

    # Sparse gradient crop (realistic fluorescence cell)
    yy, xx = np.mgrid[:64, :64]
    blob = np.clip(255 * np.exp(-((yy - 30) ** 2 + (xx - 34) ** 2) / 140.0), 0, 255).astype(
        np.uint8
    )
    ref = mhf.haralick(blob, return_mean=True)
    got = fast_haralick_mean(blob)
    np.testing.assert_allclose(got, ref, rtol=1e-11, atol=1e-11)


@pytest.mark.parametrize("shape", [(40, 40), (75, 110), (130, 88)])
def test_fast_zernike_matches_mahotas_machine_epsilon(shape):
    rng = np.random.default_rng(shape[0] + shape[1])
    img = rng.integers(0, 256, size=shape, dtype=np.uint8)
    radius = shape[0] // 2
    ref = mhf.zernike_moments(img, radius=radius, degree=8)
    got = fast_zernike_moments(img, radius=radius, degree=8)
    np.testing.assert_allclose(got, ref, rtol=1e-11, atol=1e-11)


def test_fast_zernike_zero_image_and_tiny_radius():
    zeros = np.zeros((20, 20), dtype=np.uint8)
    got = fast_zernike_moments(zeros, radius=10, degree=8)
    assert got.shape == (25,)
    assert np.all(got == 0.0)

    tiny = np.ones((1, 5), dtype=np.uint8) * 100
    got_tiny = fast_zernike_moments(tiny, radius=0, degree=8)
    assert got_tiny.shape == (25,)
    assert np.all(got_tiny == 0.0)


def test_texture_analysis_populates_expected_feature_count():
    rng = np.random.default_rng(7)
    fov = FOV("A1--W00001--P00001--Z00002--T00000")
    masks = np.zeros((100, 100), dtype=np.int32)
    masks[20:70, 25:80] = 1
    fov.set_masks(masks)
    fov.set_outlines(masks.copy())
    for ch in ["DAPI", "Cyan", "Cy3", "Cy5", "FITC"]:
        fov.channels[ch] = rng.integers(0, 65535, size=(100, 100), dtype=np.uint16)
    FOVManager.construct_cells(fov)
    TextureAnalysis().analyze_cell(fov.cells[0], fov)
    # 5 channels * (13 Haralick + 54 PFTAS + 25 Zernike) = 460 features
    tex_keys = [k for k in fov.cells[0].to_dict().keys() if k.startswith("TEXTURE__")]
    assert len(tex_keys) == 5 * (13 + 54 + 25)
