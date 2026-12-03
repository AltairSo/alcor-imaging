# Alcor Imaging

Research-grade, array-first astronomical image processing for telescope data.
Alcor Imaging turns FITS/FIT/FTS frames into calibrated mono, broadband,
narrowband, or arbitrary multispectral products without owning your storage workflow.

The library contains no FTP client, Google Drive integration, downloader, directory
crawler, credential handling, or notebook state. You decide where files come from
and pass explicit paths or NumPy arrays.

## Install in Colab

```python
%pip install -q \
  "alcor-imaging[notebook] @ git+https://github.com/AltairSo/alcor-imaging.git@main"
```

For local development:

```bash
python -m pip install -e ".[dev,notebook]"
pytest
```

To update an existing Colab installation:

```python
%pip install -q --upgrade --no-cache-dir \
  "alcor-imaging[notebook] @ git+https://github.com/AltairSo/alcor-imaging.git@main"
```

Restart the Colab session after installation or upgrade.

## Optional NVIDIA GPU backend

The GPU extra installs CuPy for CUDA 12. In Colab, select an NVIDIA GPU runtime
(T4, L4, A100, H100, or G4) before installing, then restart the session:

```python
%pip install -q --upgrade --no-cache-dir \
  "alcor-imaging[notebook,gpu] @ git+https://github.com/AltairSo/alcor-imaging.git@main"
```

Confirm the actual device instead of assuming Colab granted the requested model:

```python
import alcor_imaging as ai

print(ai.__version__)
print(ai.backend_info("gpu"))
```

GPU execution is opt-in for existing APIs, preserving CPU behavior and results for
current notebooks:

```python
registration = ai.RegistrationConfig(downsample=4, backend="gpu")
stacking = ai.StackConfig(
    method="sigma_clip_median",
    tile_size=1024,
    backend="gpu",
)
rendering = ai.RenderConfig(backend="gpu", tile_size=1024)
```

Star detection and transform estimation remain on the CPU. Full-resolution affine
resampling, tiled stacking, Gaussian enhancement, mosaic composition, and RGB
rendering can run on CUDA. FITS decoding and exports remain on the host.

### Tiled GPU mosaic composition

`compose_mosaic` accepts arbitrary mono or channel-last panels. The caller supplies
source-to-canvas homogeneous transforms, output dimensions, weights, and any
photometric correction. Nothing is inferred from an object name or directory.

```python
def progress(done, total):
    print(f"Mosaic tiles: {done}/{total}", end="\r")

# Each matrix maps source (x, y) into the common output canvas. A skimage
# SimilarityTransform can be supplied as `transform.params`.
linear_mosaic = ai.compose_mosaic(
    panel_rgb,
    panel_to_canvas_matrices,
    output_shape=(6797, 8479),
    backend="gpu",
    tile_size=1536,       # lower to 1024 on T4/L4 if necessary
    feather_width=256,
    panel_weights=panel_integration_times,
    panel_gains=panel_photometric_gains,
    panel_offsets=panel_background_offsets,
    progress=progress,
)

preview = ai.render_rgb(
    linear_mosaic,
    ai.RenderConfig(
        backend="gpu",
        tile_size=1024,
        white_percentile=99.9,
        faint_strength=35,
        highlight_strength=6,
    ),
)
```

The compositor keeps source panels on the device for throughput but transfers the
output one tile at a time. This prevents the repeated full-canvas temporary arrays
that can exhaust standard Colab RAM. `backend="auto"` uses CUDA when available and
otherwise falls back to CPU; `backend="gpu"` fails clearly if CUDA is unavailable.
TPUs are not supported by the CuPy backend.

## Generic channel primitives

The core has no built-in concept of Ha, OIII, LRGB, an object name, a telescope,
or a directory layout. The caller supplies already-grouped sources and all metadata
required by the chosen integration method.

```python
ha = ai.integrate_mono_channel(
    ha_frames,
    mode="stack",
    registration=ai.RegistrationConfig(downsample=4),
    stacking=ai.StackConfig(method="sigma_clip_median"),
)

oiii = ai.integrate_mono_channel(
    oiii_frames,
    mode="stack",
    registration=ai.RegistrationConfig(downsample=4),
    stacking=ai.StackConfig(method="sigma_clip_median"),
)

aligned = ai.align_mono_masters(
    {"hydrogen": ha.master, "oxygen": oiii.master},
    reference="hydrogen",
)

rgb = ai.combine_channels(
    [aligned.masters["hydrogen"], aligned.masters["oxygen"]],
    matrix=((1.0, 0.0), (0.22, 0.78), (0.0, 1.0)),
)
```

For mixed-exposure inputs, select `mode="hdr"` and explicitly supply `exposures`,
`weights`, and `saturation_levels`. Convenience APIs such as `process_narrowband`,
`process_lrgb`, and `process_osc` compose these lower-level operations but do not
replace them.

## Mixed-exposure LRGB workflow

Mono-camera L/R/G/B masters are not Bayer data. Group them explicitly by filter and
use `process_lrgb`. Mixed 60s/120s/300s masters are converted to flux rate and merged
as HDR data: saturated long-exposure pixels are excluded, shorter exposures recover
bright structure, and integration-time weights preserve the depth of larger stacks.

```python
result = ai.process_lrgb(
    {"L": luminance_paths, "R": red_paths, "G": green_paths, "B": blue_paths},
    weights={
        "L": luminance_integration_seconds,
        "R": red_integration_seconds,
        "G": green_integration_seconds,
        "B": blue_integration_seconds,
    },
    config=ai.LRGBConfig(
        # These gains belong to this camera/filter/data set, not to "LRGB" itself.
        white_balance=(0.58, 1.0, 1.35),
        render=ai.RenderConfig(
            background_percentile=20,
            white_percentile=99.9,
            faint_strength=35,
            highlight_strength=6,
            core_start=0.08,
            core_end=0.65,
            gamma=0.88,
            saturation=0.9,
        ),
        luminance_weight=0.60,
        luminance_highlight_range=(0.5, 0.82),
    ),
)
```

The complete 653-minute M42 example, including its subframe-count weighting table,
is in `examples/colab_lrgb_m42.py`.

## Linear data and display rendering

Integration and rendering are separate operations. Preserve the linear FITS master
for measurement and future processing; use `render_rgb` only to produce a display
image. Its linked dual-asinh curve stretches faint signal strongly while changing to
a gentler curve around bright cores and stars.

```python
display = ai.render_rgb(
    linear_rgb,
    ai.RenderConfig(
        background_percentile=20,       # or supply background_offsets explicitly
        channel_gains=(0.8, 1.0, 1.2),  # caller-controlled color calibration
        white_percentile=99.9,
        faint_strength=35,
        highlight_strength=6,
        core_start=0.08,
        core_end=0.65,
        shadow_knee=0.0015,
        gamma=0.88,
        saturation=0.9,
        highlight_knee=0.82,
    ),
)
```

For complete control, call `estimate_background_offsets`, `neutralize_background`,
and `dual_asinh_stretch_rgb` separately. No object detection, target-specific preset,
or hidden color calibration is performed.

## One-shot-color / Bayer workflow

Do not send raw Bayer FITS frames through the mono workflow: that produces a
grayscale mosaic stack. `process_osc` calibrates raw CFA data before demosaicing,
registers all three channels with one transform, integrates them, and applies a
linked color-preserving stretch.

```python
import alcor_imaging as ai

sample = ai.read_fits(light_paths[0])
print("Bayer pattern:", ai.infer_bayer_pattern(sample.header))

result = ai.process_osc(
    light_paths,
    config=ai.OSCConfig(
        registration=ai.RegistrationConfig(downsample=2),
        stacking=ai.StackConfig(
            method="sigma_clip_median",
            normalization="multiplicative",
        ),
        stretch=ai.StretchConfig(
            black_percentile=0.2,
            white_percentile=99.995,
            asinh_strength=12.0,
            shadow_protection=0.006,
            gamma=0.95,
        ),
        background_box_size=None,  # Preserve large extended nebulosity such as M42.
        white_balance=(1.25, 1.0, 1.15),
        saturation=1.15,
        highlight_knee=0.78,
    ),
)

ai.write_fits("linear_RGB.fits", result.linear_rgb, overwrite=True, rgb_axis=-1)
ai.write_tiff("display_16bit.tif", result.rgb, bits=16)
ai.write_png("preview.png", result.rgb)
```

The Bayer pattern is read from `BAYERPAT`, `BAYERPATN`, `COLORTYP`, or `CFA`.
If none is present, confirm the camera pattern and set `bayer_pattern` explicitly.
Never guess it: a wrong pattern produces incorrect color and interpolation artifacts.
The complete Colab example is in `examples/colab_osc_m42.py`.

## Quick HOO workflow

```python
from pathlib import Path

import alcor_imaging as ai

# File discovery remains in your notebook, where it is visible and controllable.
ha_paths = sorted(Path("/content/data/Ha").glob("*.fits"))
oiii_paths = sorted(Path("/content/data/OIII").glob("*.fits"))

config = ai.NarrowbandConfig(
    registration=ai.RegistrationConfig(
        downsample=4,
        detection_sigma=3.0,
        max_control_points=150,
    ),
    stacking=ai.StackConfig(
        method="sigma_clip_median",
        sigma=3.0,
        max_iterations=5,
        normalization="multiplicative",
    ),
    stretch=ai.StretchConfig(
        black_percentile=0.8,
        white_percentile=99.93,
        asinh_strength=6.5,
        shadow_protection=0.014,
        gamma=0.9,
    ),
    palette="HOO",
    channel_boosts=(1.0, 1.2),
    background_box_size=128,
    denoise_strength=0.45,
    saturation=1.12,
)

result = ai.process_narrowband((ha_paths, oiii_paths), config=config)

# Explicit exports: scientific linear channels, 16-bit edit master, display preview.
ai.write_fits("Ha_master_linear.fits", result.linear_channels[0], overwrite=True)
ai.write_fits("OIII_master_linear.fits", result.linear_channels[1], overwrite=True)
ai.write_tiff("target_HOO_16bit.tif", result.rgb, bits=16)
ai.write_png("target_HOO_preview.png", result.rgb)

for channel_name, stack_result in zip(("Ha", "OIII"), result.stacks):
    print(channel_name, "accepted", stack_result.accepted_indices)
    print(channel_name, "rejected", stack_result.rejected_indices)
```

## Full-control API

Every pipeline stage is independently usable:

```python
import alcor_imaging as ai

frame = ai.read_fits("light_001.fts")
quality = ai.measure_frame(frame.data)

master_bias = ai.make_master(bias_arrays)
master_dark = ai.make_master(dark_arrays)  # raw darks already contain bias
# Bias-correct short flats; use matched flat-darks if their dark signal matters.
master_flat = ai.make_master([f - master_bias for f in flat_arrays], normalize=True)

calibration = ai.CalibrationSet(
    dark=master_dark,
    flat=master_flat,
    dark_exposure=300.0,
    dark_includes_bias=True,
)
calibrated = ai.calibrate(frame.data, calibration, exposure=300.0)

aligned, records = ai.register_many(calibrated_frames, reference_index=quality_reference)
master = ai.stack(aligned, ai.StackConfig(method="sigma_clip_mean"), weights=weights)
background = ai.estimate_background(master, box_size=128)
linear = ai.subtract_background(master, background)
display = ai.stretch(linear, ai.StretchConfig(asinh_strength=7.0))
```

Custom palettes are ordinary 3-by-N matrices, so any filter set can be mapped without
changing library code:

```python
matrix = [
    [1.00, 0.10, 0.00],  # red from SII, Ha, OIII
    [0.15, 0.85, 0.20],  # green
    [0.00, 0.10, 1.00],  # blue
]
rgb = ai.combine_channels((sii, ha, oiii), matrix)
```

## Scientific behavior

- Processing uses `float32`; no quantization occurs until an explicit export.
- FITS values are read with Astropy scaling and are otherwise unmodified.
- Invalid registration borders remain `NaN`, allowing NaN-aware stacking and safe
  common-overlap cropping.
- Integration is tiled by default, bounding the largest temporary data cube for
  high-resolution sensors; set `StackConfig(tile_size=None)` to integrate at once.
- Calibration supports bias subtraction, exposure-scaled dark subtraction, and
  normalized flat correction.
- Registration decisions and transform parameters are returned as data, never only
  printed to a notebook.
- Linear masters and stretched display images are separate outputs.
- PNG is intentionally 8-bit preview output. Use 16-bit/float TIFF or float FITS for
  downstream editing and measurement.

The automatic pipeline is a reproducible starting point, not a substitute for
instrument-specific calibration. Overscan correction, bad-pixel maps, mosaics,
deconvolution PSFs, photometric color calibration, WCS reprojection, and drizzle are
best added as explicit specialized modules once required by a dataset.

## Package layout

```text
src/alcor_imaging/
  fits.py          single-file FITS read/write
  calibration.py  bias, dark, flat calibration
  channels.py     generic mono integration and arbitrary master alignment
  demosaic.py     Bayer detection and Malvar/bilinear demosaicing
  quality.py      frame statistics and reference-selection metrics
  registration.py star-based similarity registration
  stacking.py     robust frame integration
  background.py   background modeling and subtraction
  geometry.py     common-overlap handling
  backend.py      optional NumPy/CuPy backend selection and diagnostics
  resample.py     CPU/GPU affine warping and tiled mosaic composition
  hdr.py          saturation-aware mixed-exposure integration
  stretch.py      normalization and nonlinear transfer functions
  color.py        palettes, channel mixing, luminance, saturation
  enhance.py      denoising, sharpening, local contrast
  export.py       explicit TIFF and PNG output
  pipeline.py     configurable HOO/SHO orchestration
```

## NINA mono LRGB in Colab

`examples/process_nina_lrgb.py` processes a directory of monochrome L/R/G/B FITS
files without telescope-specific frame counts, exposure times, or colour gains.
The workflow checks header/filename agreement, hashes inputs, measures star shapes,
estimates transforms from unsaturated stars, and resamples each frame once directly
into the best L frame's coordinate system. Arrays are cached on local disk and
integration/rendering is tiled for ordinary Colab RAM.

```bash
python examples/process_nina_lrgb.py --input "/data/target" \
  --output "/data/target/alcor_output" --work "/tmp/alcor-target" \
  --target M42 --stage preview
# Inspect previews and reports before running the full native-resolution export.
python examples/process_nina_lrgb.py --input "/data/target" \
  --output "/data/target/alcor_output" --work "/tmp/alcor-target" \
  --target M42 --stage full
```

Outputs include a raw contact sheet, input inventory, alignment residuals, four
linear ADU/s FITS masters, a separate linear RGB cube, three display profiles,
16-bit RGB TIFFs, and PNGs. `--stage render` repeats just the display exports from
cached full-resolution masters. Keep the work directory until rendering is complete.
Use a unique output/work directory for each target and rerun preview after changing
inputs. `--stack mean` or `--stack sigma_clip_mean` changes equal-exposure integration;
the default median is conservative for a small number of uncalibrated frames.
Mixed exposures use Alcor's flux-rate HDR combination with explicit global
backgrounds. Pixels saturated in every exposure cannot be recovered.

This is an **uncalibrated first-pass workflow**: it does not automatically match darks
or flats, and all generated masters are labelled accordingly. Colour balance is an
empirical ensemble-star approximation, not catalogue-based photometric calibration.
The display applies a scalar background offset, moderate (55%) luminance enhancement,
and a monotonic linked asinh curve with hue-preserving highlight compression.
No generative imaging, sharpening, spatial gradient fitting, or star removal is used.
`--gains R G B` overrides the empirical colour gains. For non-uint16 FITS, specify
`--saturation` from detector metadata rather than the image's brightest pixel.

The original equal-exposure `process_lrgb()` API remains unchanged. For callers
that tile mixed-exposure integration, `hdr_combine()` and `hdr_combine_with_mask()`
now accept `background_offsets` (one per input), so tiles use the same global sky
estimate. Include a halo at least as wide as `saturation_dilation` when tiling.

Open `examples/colab_nina_lrgb.ipynb` in Colab for the staged notebook version.
After a full run, create native-sampling core/star/corner crops and validate all
FITS/TIFF/PNG formats with:

```bash
python examples/inspect_nina_output.py --output "/data/target/alcor_output" \
  --work "/tmp/alcor-target" --target M42
```

The checker saves `reports/validation_summary.json` and `reports/processing_report.txt`.

### Reference-star colour calibration (recommended for colour fidelity)

The ensemble-star balance in the initial NINA preview is an empirical first pass.
It assumes the average measured star is neutral; an uneven stellar population or
contaminated apertures can give a misleading balance. The `natural` profile name
only describes stretch strength. It does not certify accurate colour.

After the native masters exist, run `examples/calibrate_nina_colour.py`. It matches
APASS stars to the actual image, measures isolated stars with a local sky plane,
and rejects close neighbours and poor aperture growth. It uses native master
cutouts without loading whole frames. The APASS mode fits instrumental colours
against catalogued B−V, using solar B−V = 0.653 as the white reference.

For a documented sensor and filter model, Gaia mode integrates each accepted
Gaia DR3 XP spectrum through the selected filter transmission and sensor QE,
including the energy-to-photon conversion. Robust colour fits derive channel
multipliers at a G2V white reference. Known Gaia variables and sources with high
RUWE are excluded. An APASS result remains in the report as a separate cross-check.
Spectra and catalogue responses are cached; only public coordinates/source IDs
are requested, and no science image is uploaded.

```bash
# Model curves are separate public reference data. Pin the database for reproducibility.
git clone https://gitlab.com/free-astro/siril-spcc-database.git /content/siril-spcc-database
git -C /content/siril-spcc-database checkout 87af70a92ec1d0ff780bd3ea833aaa7b3b169cc2

# These filter defaults are for the documented B20 setup ONLY.
# Override filter/sensor/white-reference names for other equipment.
python examples/calibrate_nina_colour.py \
  --output '/path/to/alcor_output' --work '/path/to/alcor_work' --target M42 \
  --method gaia --responses /content/siril-spcc-database --stage calibrate
python examples/calibrate_nina_colour.py \
  --output '/path/to/alcor_output' --work '/path/to/alcor_work' --target M42 \
  --stage render
```

With unknown response curves, omit `--method gaia` and `--responses` to use the
APASS approximation. Do not assume a filter brand from the camera or filter wheel.
The [official B20 specification](https://www.omiastro.com/telescopes/gemini-b20-ag-idk14-5-asi6200mm)
lists Astrodon Gen2 E-Series LRGB; the FITS headers only identify L/R/G/B.

New products have `_reference_` in their filenames and leave the earlier display
images and render parameters intact. `reports/colour_calibration/` preserves the
star measurements, fits, bootstrap intervals, downloaded spectra, response models
and their licence. Rendering is resumable from the saved calibration.

This is a model-based broadband colour calibration, not a reconstruction of the
complete nebular spectrum or human visual appearance. Sensor QE in the public
reference database is digitized from an OEM plot; individual filter curves,
atmospheric spectral effects, missing flats/darks and stellar variability can
still introduce systematic error. Bootstrap intervals quantify sample variation,
not those systematic effects. The G2V white reference and nonlinear display
stretch are explicit choices.

References: [Siril SPCC methodology](https://siril.readthedocs.io/en/stable/processing/color-calibration/spcc.html),
[ESA Gaia spectral data access](https://www.cosmos.esa.int/web/gaia-users/archive/programmatic-access),
[APASS DR9](https://cdsarc.cds.unistra.fr/viz-bin/cat/II/336),
[solar B−V reference](https://arxiv.org/abs/1204.0828).

### Observation-only baseline and the meaning of “reference”

`_reference_` means that catalogued star fluxes/spectra set global RGB multipliers.
It never means using an external astrophotograph. No external image pixels,
nebular structures, generated detail, sharpening, or deconvolution enter the NINA
workflow. `_enhanced_` selects a stronger linked asinh display stretch (55 versus
25 for `_natural_`); both use 55% luminance modulation from the observation's own
L master. The RGB inspection profile uses strength 15 and no L contribution.

For a conservative comparison after reference calibration, run:

```bash
python examples/render_observation_baseline.py \
  --output '/content/drive/MyDrive/Astro/B20/M42 Pre/alcor_output' \
  --work /content/alcor_work --target M42
```

`_observation_baseline_RGB_` products retain the catalogue-derived channel gains
but use RGB alone, a pointwise monotonic highlight shoulder, explicit sRGB display
encoding and a small neutral display pedestal. Negative background fluctuations
are retained until the final display mapping. This preserves more dark transitions
and reduces harsh saturation; it does not recover data lost to detector clipping.
The FITS masters remain linear and unmodified. Instrument RGB is still an
approximation to display RGB, especially for emission-line nebulae.

The report records raw-input inventory hashes, master/script hashes, exposure
counts, display parameters, clipping statistics and a core comparison. Orange in
the diagnostic panel marks raw samples at or above 98% of the detector ceiling;
no such overlay or replacement is applied to the exported image. This baseline
retains noise and gradients deliberately and is not a claim of production quality.

### Natural Enhanced LRGB

After producing the reference-calibrated and RGB-baseline versions, run:

```bash
python examples/render_natural_enhanced.py \
  --output '/content/drive/MyDrive/Astro/B20/M42 Pre/alcor_output' \
  --work /content/alcor_work --target M42
```

This third presentation retains the catalogue gains and combines restrained RGB
colour with stronger brightness contrast and the observation's L detail. Its
small global chroma reduction is an aesthetic setting, not another photometric
calibration. Both earlier versions remain available.
Enhancement fades at very low display luminance so signed background noise cannot
produce large colour ratios when its weighted luminance nearly cancels to zero.

Each raw input is checked against its inventory SHA-256. Saturation masks are
resampled with the same bilinear footprint as the data. A sample is conservatively
rejected if any contributing detector pixel reaches 98% of its ceiling. Usable
exposures are combined independently per filter. Pixels with no rejected samples
retain the original master exactly. Where a channel has no usable exposure, its
original measured value remains in the display but is explicitly flagged; other
channels remain usable. No channel is synthesized from another. L enhancement
fades at and around missing-channel/invalid-L pixels.

`reports/natural_enhanced/valid_exposure_counts.fits` contains compressed native
count maps for L, R, G and B; zero denotes no fully usable exposure. Counts
also exclude nonfinite registration-edge samples, so partial rejection does not
necessarily mean detector clipping. The core comparison is inside the common field.
The report separates partial rejection, missing individual channels, and missing all RGB
channels. Definite clipping throughout every interpolation footprint at the
actual detector ceiling is counted separately from the conservative 98% mask.
The overlay is diagnostic only and never appears in the final image.

This pass expects equal exposure durations within each filter, matching the
current dataset. Mixed-duration observations require the HDR integration path.
Adding 1s, 2s and 5s brackets is useful only when inspecting the raw frames confirms
that the shortest exposures are unsaturated in every required channel. A display
stretch cannot substitute for those measurements.
