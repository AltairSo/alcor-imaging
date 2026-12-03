from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike

from ._validation import FloatImage, as_float_image, as_image_sequence, finite_values
from .models import CalibrationSet


def make_master(
    frames: Sequence[ArrayLike],
    *,
    method: str = "median",
    normalize: bool = False,
) -> FloatImage:
    """Combine calibration frames into a master bias, dark, or flat."""
    images = as_image_sequence(frames)
    cube = np.stack(images)
    if normalize:
        medians = np.nanmedian(cube, axis=(1, 2))
        if np.any(~np.isfinite(medians) | (np.abs(medians) < 1e-12)):
            raise ValueError("Cannot normalize a calibration frame with zero/invalid median.")
        cube = cube / medians[:, None, None]
    if method == "median":
        result = np.nanmedian(cube, axis=0)
    elif method == "mean":
        result = np.nanmean(cube, axis=0)
    else:
        raise ValueError("method must be 'median' or 'mean'.")
    return result.astype(np.float32)


def calibrate(
    light: ArrayLike,
    calibration: CalibrationSet,
    *,
    exposure: float | None = None,
    clip_flat_floor: float = 1e-3,
) -> FloatImage:
    """Apply explicitly typed sensor masters before binning or registration.

    Dark exposure must match unless ``scale_dark`` is explicitly enabled for a
    bias-subtracted master. Negative calibrated values remain unclipped.
    """
    if not np.isfinite(clip_flat_floor) or clip_flat_floor <= 0:
        raise ValueError("clip_flat_floor must be positive and finite.")
    result = as_float_image(light, copy=True)
    bias = as_float_image(calibration.bias) if calibration.bias is not None else None
    dark = as_float_image(calibration.dark) if calibration.dark is not None else None
    flat = as_float_image(calibration.flat) if calibration.flat is not None else None

    for name, image in (("bias", bias), ("dark", dark), ("flat", flat)):
        if image is not None and image.shape != result.shape:
            raise ValueError(
                f"{name} shape {image.shape} does not match light shape {result.shape}."
            )

    if bias is not None and not (dark is not None and calibration.dark_includes_bias):
        result -= bias
    if dark is not None:
        scale = 1.0
        if calibration.dark_exposure is not None:
            if (exposure is None or not np.isfinite(exposure) or exposure <= 0
                    or not np.isfinite(calibration.dark_exposure) or calibration.dark_exposure <= 0):
                raise ValueError("Positive light and dark exposures are required for dark scaling.")
            scale = exposure / calibration.dark_exposure
            if not np.isclose(scale, 1.0, rtol=1e-6, atol=0):
                if calibration.dark_includes_bias:
                    raise ValueError("Cannot scale a dark that includes bias.")
                if not calibration.scale_dark:
                    raise ValueError("Dark exposure mismatch; validated dark scaling must be explicitly enabled.")
        result -= dark * scale
    if flat is not None:
        flat_median = float(np.median(finite_values(flat)))
        if not np.isfinite(flat_median) or flat_median <= 0:
            raise ValueError("Flat median must be positive and finite.")
        normalized_flat = flat / flat_median
        valid = np.isfinite(normalized_flat) & (normalized_flat > clip_flat_floor)
        result = np.divide(result, normalized_flat, out=np.full_like(result, np.nan), where=valid)
    return result.astype(np.float32, copy=False)


def calibrate_many(
    lights: Sequence[ArrayLike],
    calibration: CalibrationSet,
    *,
    exposures: Sequence[float] | None = None,
) -> list[FloatImage]:
    if exposures is not None and len(exposures) != len(lights):
        raise ValueError("exposures must contain one value per light frame.")
    return [
        calibrate(light, calibration, exposure=None if exposures is None else exposures[index])
        for index, light in enumerate(lights)
    ]
