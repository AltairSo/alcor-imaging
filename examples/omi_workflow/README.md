# OMI Dropbox → Colab → Drive

Open [`../OMI_Dropbox_Pipeline.ipynb`](../OMI_Dropbox_Pipeline.ipynb) in Colab with a CUDA GPU runtime. It contains its workflow sources and pins the Alcor core commit. Raw image work runs in Colab, not on the laptop.

For a new observing night, set **New night folder**, paste that folder's Dropbox shared link, enter a date label, choose the FITS `OBJECT` and observing night, and run all cells. A Dropbox account, app secret or personal copy of OMI's archive is unnecessary when the shared link permits downloads. Existing private per-file manifests can also be resumed. The notebook is on demand; it is not a permanent watcher or scheduler.

## What it saves

- Original folder structure and bytes under `raw/`, including unusable or damaged source files.
- SHA-256 receipts, retryable transfer results and private source manifests.
- Per-frame noise, sky, gradients, saturation, banding and stellar morphology; native-pixel review sheets and small linear caches.
- Candidate/review/reject decisions. Review and rejected frames are excluded by default and never deleted.
- GPU-registered, sigma-clipped linear FITS masters, colour PNG and 16-bit TIFF quicklooks, coverage masks, transforms, weights and processing provenance.
- Exact scripts and an environment snapshot in Drive.

The default review products use 4×4 binning. Select binning 1 for native-resolution masters. Objects are selected from FITS headers, and incompatible camera/gain/offset/binning/geometry groups are refused. Registration validates matched-star count, residual and scale, including across filters or nights. At least three registered exposures are needed for a channel master.

## Quality decisions

Five native sensor samples measure PSF shape without filtering elongated stars out first. A separate full-field detector catches long arcs and trails that sparse samples can miss. Hot pixels are excluded from stellar measurements using source footprint and integrated-flux criteria. Synthetic tests check both round stars mixed with hot pixels and severe tracking trails.

Thresholds are conservative screening heuristics, not universal scientific quality guarantees. Read the report and inspect diagnostic sheets before calling a result production quality. Moon illumination is computed from FITS timestamps for context and never rejects a frame by itself. Bright sky, focus, tracking, clouds, saturation and detector problems must be distinguished.

Manual decisions live in `quality/overrides.json`, keyed by relative raw path:

```json
{"2026-01-01/Target/LIGHT/Ha/frame.fits": {"status": "accepted", "reason": "Reviewed native star profiles and pattern test"}}
```

Use `reject` to exclude a frame explicitly. Preserve the explanation.

## Limits

The workflow does not invent calibration frames. `sensor_calibration.py` builds a separate reusable library from supplied bias, dark and flat FITS. Exact-exposure darks include bias and replace the separate bias subtraction; missing dark exposures fail closed unless explicitly configured for bias/flat-only correction. Calibration happens at native sensor resolution before binning or registration. It subtracts only scalar sky offsets afterward, avoiding an automatic fit that might erase extended nebulae.

SHO/HOO are explicitly mapped colour palettes. RGB is an approximate preview until reference-star calibration is performed. Display gains are global and recorded. There is no external-image blending, generative detail, star replacement, or local hue patch mapping.

The folder route stages a ZIP on temporary Colab disk. Use individual night folders rather than a huge root archive. Repeated imports refresh the shared folder snapshot so newly arrived exposures are included. Completed ZIP staging files are removed after the originals and receipts are safely archived. An interrupted extraction can explicitly reuse its existing ZIP with `refresh=False`; normal runs always refresh. Per-file imports retry incomplete files and verify receipts on resume. Existing originals with different bytes are never overwritten. Shared-link manifests contain access-bearing URLs and must stay private.

The modules are deliberately examples/orchestration, so the Alcor core remains independent of Dropbox, Drive and credential management.

## Finished presentations

The notebook now defaults to 2×2 integration and runs `finish.py` after stacking.
The original `colour_quicklook.png` is a screening product; use the files in
`finished/` for presentation. Native resolution remains available with binning=1.

Tone and saturation defaults are selected per output palette. Adding RGB lights
to an SHO/HOO session does not change its narrowband presentation settings;
explicit settings still override every palette. The effective settings for each
export are recorded under `palette_settings` in `render_report.json`.

If a bright nebula loses colour during stretching, `finish.render(...,
settings={'preserve_hue': True, 'saturation': 1.1, 'chroma_floor': 0.04})`
applies one luminance curve while retaining positive linear channel ratios
before saturation and gamut compression. `chroma_floor` gently reduces uncertain
colour near the display background; it is not a signal-to-noise measurement.
These options affect presentation only. The existing per-channel stretch remains
the default; inspect both the full field and native-scale crops when selecting a
finish. Narrowband palettes remain mapped colour, not natural RGB.

For an optional softer presentation, run `soft_presentation.soften(finished_folder)`
in Colab with these example modules on the Python path. It creates separate
`SHO_Soft_Clouds` PNG/TIFF files, comparisons and a method report. It protects
measured star profiles while smoothing diffuse luminance/chroma, applies a small
cloud-contrast lift, then attenuates positive stellar excess by 23% (the default).
This does not replace stars or alter the linear masters. Use `palette` and
`star_reduction` arguments to select another existing presentation or strength.

Finishing uses common low-emission sky anchors, star-excluded global diffuse
scales, wavelet denoising, a fixed narrowband matrix, soft monotonic highlight
compression, bounded saturation and modest luminance contrast. RGB balance uses
unsaturated stellar apertures and is empirical, not catalogue photometric
calibration. HOO amber/blue is explicitly a two-filter alternative; it does not
claim missing SII data. Single-filter data stay monochrome. All parameters and
export checks are saved in `render_report.json`; scientific masters are unchanged.

No external photograph, generated structure or replacement star is used. The
optional constrained background-plane fit is off by default because broad real
nebulosity can resemble a sky gradient. The report distinguishes sensor-calibrated
results from explicitly requested lights-only processing.

An explicitly supplied `halo_models` setting can subtract a measured smooth
stellar halo for a reviewed target. It is never inferred or enabled by default;
the model, strength and minimum fitted radius must be recorded. Inner radii
below that minimum are capped rather than extrapolated into the stellar core.

Rebuild the embedded notebook after changing sources:

```bash
python examples/omi_workflow/build_notebook.py
```

If sharp exposures contain the wrong star field, inspect the pointing and pass
`reference_path` to `process_target` (or set `REFERENCE_PATH` in the notebook).
The path must belong to a selected, compatible light frame; every other frame
still has to pass stellar registration. The reference is part of the run hash.
Using `night=None` combines compatible archived nights, with frame counts and
exposure seconds per night retained under each channel's `by_night` report.
Pass `nights=[...]` to limit a combination to explicitly chosen sessions.

Round stars do not establish clear conditions. For variable transparency, run
`photometry.audit_target(root, target, nights, reference_path)` after inspecting
the reference. It compares the same unsaturated stars within each filter, using
local sky apertures, a robust clear-frame reference, and actual registered field
overlap. Its default conservative screen excludes frames below 65% relative
transmission or 80% overlap. These are recorded quality choices, not universal
physical cutoffs. Inspect the report and merge its `decisions` into
`quality/overrides.json` while preserving existing decisions. Pass the returned
`scale_factors` as `photometric_scales` to `process_target`.

Every selected exposure must have a valid factor. Integration scales the signal
and propagates the factor into inverse-variance weights, so a cloudy frame is
not given clear-frame weight after brightening. Factors, selection, per-night
contributions and the reference are retained in the run hash and reports. This
is relative same-filter normalization, not catalogue colour calibration or a
substitute for darks/flats. The audit never edits the originals.

For inspected residual correlated grain, `clean_presentation.clean_grain`
can follow the optional soft-cloud pass. It applies joint RGB non-local means
only outside measured stellar cores and writes separate `*_Clean_Clouds`
PNG/TIFF exports, a detail comparison, and a parameter report. It is not enabled
by default: compare a real crop first, because stronger smoothing also suppresses
faint small-scale signal. Original presentations and linear masters are retained.

`smooth_hd.smooth_hd` provides a stronger optional presentation for users who
prefer smoother clouds: compact measured stellar cores are protected, while
surrounding grain receives stronger non-local means filtering. It saves a
separate native-size PNG/TIFF and a full-field, aspect-preserving HD downsample,
plus a same-scale comparison and parameters. It does not create extra resolution
or claim complete noise removal; faint small-scale detail is also softened.

For an H-alpha-dominated target with weak OIII/SII, inspect
`ha_presentation.support_with_ha(folder, palette='HOO')` after the soft-cloud
pass. It blends measured H-alpha into the presentation luminance outside
stellar profiles, with fixed chroma smoothing. This can prevent weaker-channel
noise from dominating cloud texture. It is a synthetic luminance choice, not
broadband L; weak OIII/SII morphology receives less weight. Compare native crops
before choosing it over the base or non-local-means alternatives.

With same-session RGB masters, `stellar_colour.apply_rgb_star_colour` can use
their aperture fluxes to adjust compact stellar chroma. Set
`input_suffix='_Ha_Detail'` after the H-alpha-supported pass or use the default
`'_Clean_Clouds'`. Empirical ensemble balance is not catalogue calibration.
Saturated/uncertain stellar measurements use neutral chroma. The function
checks that luminance is retained, verifies the saved 16-bit TIFF, and exports
full-size PNG/TIFF plus a 1920-pixel-wide downsample. It adds no stars or detail.

Validation (run in Colab):

```bash
python -m pytest -q tests/test_calibration.py examples/omi_workflow/test_workflow.py examples/omi_workflow/test_sensor_calibration.py
```

## Matched sensor library

Archive calibration sources under a separate `B20_Calibration_Library/raw` tree.
`build_library` verifies camera/gain/offset/binning/geometry, temperature range,
flat level and saturation, then builds native-resolution masters using tiled
GPU sigma-clipped means. Each master retains source SHA-256 checksums and its
combination method. Verified buffered copies stage originals and masters on Colab disk before memory-mapped tiled processing, avoiding random access through the Drive mount. This bounds RAM use on a standard Colab GPU.
The raw originals, master FITS, normalized NPY arrays and detector-defect map all
remain on Drive; temporary staging copies live only in Colab.

`SensorLibrary.plan` checks every light against the actual master metadata.
No raw dark is exposure-scaled. Set `allow_bias_only_exposures=(90,)` only after
reviewing the absence of matching 90-second darks; the per-frame report then
explicitly records `BIAS_FLAT_NO_MATCHED_DARK`. Flats currently use master bias
correction. The unscaled shortest-dark residual must be below 0.2% of the flat
signal outside persistent hot pixels, otherwise the build stops for flat-dark
review. This bound does not establish the camera's response at every exposure.
Optical/dust compatibility cannot be proved from headers alone: inspect new
flats on historical light frames before accepting those reprocessings.

Header agreement is necessary, not sufficient. Application rejects a matched
dark whose median exceeds the measured light background by more than five
robust noise estimates. Inspect acquisition stability and spatial structure as
well. `exclude_darks_reason` can quarantine a bad dark set during construction;
it requires an independent `flat_dark_bound` containing `upper_adu`,
`exposure_seconds`, and recorded `evidence`. That limited branch builds bias and
flats only, records every excluded dark, and derives no hot-pixel map from them.
Its conservative bulk bound must remain below 0.2% of the flat signal. It is not
a pixel-level proof for defects. Explicit bias-only light exposures are still
required. Never rescale or remove the mean of contaminated darks to make them
look compatible.

Pass the library to both `audit_target(..., calibration=library)` and
`process_target(..., calibration=library)`. Calibrated caches are separate from
old raw caches. Photometric factors and integration noise weights are recomputed
after correction. The library identity and explicit missing-dark policy enter
the processing hash, keeping the preceding results available for comparison.

In the array-level core API, `CalibrationSet.dark` means bias-subtracted dark
current unless `dark_includes_bias=True`. Exposure scaling requires explicit
`scale_dark=True` and a bias-subtracted master. Existing callers that relied on
implicit scaling must opt in after validating that assumption for their camera.

References: [Dropbox direct downloads](https://help.dropbox.com/share/force-download), [folder-download limits](https://help.dropbox.com/sync/download-entire-folders), [Colab limits](https://research.google.com/colaboratory/faq.html), [Astropy ephemerides](https://docs.astropy.org/en/stable/coordinates/solarsystem.html).
