import numpy as np
import pytest

from alcor_imaging import CalibrationSet, calibrate, make_master


def test_make_master_median_rejects_single_outlier() -> None:
    frames = [np.ones((4, 4)), np.ones((4, 4)), np.full((4, 4), 100.0)]
    np.testing.assert_allclose(make_master(frames), 1.0)


def test_calibrate_bias_dark_flat_and_exposure_scaling() -> None:
    shape = (3, 3)
    calibration = CalibrationSet(
        bias=np.full(shape, 10.0),
        dark=np.full(shape, 2.0),
        flat=np.full(shape, 0.5),
        dark_exposure=10.0,
        scale_dark=True,
    )
    result = calibrate(np.full(shape, 30.0), calibration, exposure=20.0)
    np.testing.assert_allclose(result, 16.0)


def test_calibrate_rejects_shape_mismatch() -> None:
    with pytest.raises(ValueError, match="does not match"):
        calibrate(np.ones((4, 4)), CalibrationSet(bias=np.ones((3, 3))))


def test_raw_dark_replaces_bias_without_double_subtraction() -> None:
    a = np.full((3, 3), 30.0)
    result = calibrate(a, CalibrationSet(bias=np.full_like(a, 10),
        dark=np.full_like(a, 12), dark_exposure=20, dark_includes_bias=True), exposure=20)
    np.testing.assert_allclose(result, 18)


def test_dark_scaling_is_explicit_and_raw_bias_cannot_be_scaled() -> None:
    a = np.full((3, 3), 30.0)
    with pytest.raises(ValueError, match="mismatch"):
        calibrate(a, CalibrationSet(dark=a, dark_exposure=10), exposure=20)
    with pytest.raises(ValueError, match="includes bias"):
        calibrate(a, CalibrationSet(dark=a, dark_exposure=10,
            dark_includes_bias=True, scale_dark=True), exposure=20)


def test_calibration_retains_negative_signal_and_masks_bad_flat() -> None:
    flat = np.ones((3, 3)); flat[0, 0] = 0
    result = calibrate(np.zeros((3, 3)), CalibrationSet(bias=np.ones((3, 3)), flat=flat))
    assert np.isnan(result[0, 0])
    np.testing.assert_allclose(result[1:], -1)
    with pytest.raises(ValueError, match="Flat median"):
        calibrate(flat, CalibrationSet(flat=-np.ones((3, 3))))

