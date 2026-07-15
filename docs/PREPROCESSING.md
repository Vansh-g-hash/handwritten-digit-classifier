# Preprocessing Pipeline

Implemented once, in `src/data/preprocessing.py::preprocess_digit()`, and
shared by every entry point (Draw, Upload, Batch, API, CLI). The original
project's entire preprocessing step was a single blind
`image.convert("L").resize((28, 28))` with no inversion handling, no
cropping, and no centering (see docs/PROJECT_AUDIT.md, section 4) -- this
pipeline exists to fix each of those gaps explicitly, in one place that
every consumer shares.

## Stages

Every stage's intermediate array is kept in `PreprocessResult.stages` so
the UI (Draw and Upload pages) can render the pipeline step by step.

1. **Grayscale.** `src/utils/image_utils.py::to_grayscale_flat()` composites
   any RGBA transparency onto a **white** background before converting to
   8-bit grayscale. (The original project's `.convert("L")` composited
   transparency onto black by default, silently corrupting transparent-background
   digit exports -- see docs/PROJECT_AUDIT.md.)

2. **Inversion detection and correction.** `detect_and_fix_inversion()`
   compares the mean intensity of a thin border strip (assumed background)
   against the overall image mean. If the border is brighter than the
   interior, the image is treated as dark-digit-on-light-background and
   inverted to MNIST's bright-on-dark convention. This is a heuristic based
   on the common case (a digit roughly centered, with background visible
   at the edges) -- it can misfire on unusual framings; the Upload and
   Draw pages expose a manual invert override for exactly this reason.

3. **Binarization.** Otsu's method by default (automatic global threshold),
   with an optional manual threshold override, used only to *locate* the
   foreground for cropping -- the actual model input remains grayscale,
   not binary.

4. **Bounding-box crop.** The foreground's bounding box (from the binary
   mask) is padded by 20% and cropped, discarding empty margin. Images with
   fewer than 12 foreground pixels are flagged as blank and skipped rather
   than fed to the model with a fabricated-looking prediction.

5. **Aspect-ratio-preserving resize.** The crop is resized so its longer
   side becomes 20 pixels, preserving aspect ratio -- never a blind
   stretch to a square (the original project's bug). This matches MNIST's
   own construction convention, where digits are normalized into a 20x20
   box.

6. **Centering.** The resized digit is pasted into a 28x28 canvas, then
   re-centered using its intensity centre of mass (`cv2.moments`), not just
   the geometric bounding-box centre -- again matching how MNIST itself was
   built, so the trained model sees input in a familiar spatial
   distribution.

7. **Deskew (optional, on by default).** A moment-based shear correction
   (`mu11/mu02`), the classic MNIST-style deskew heuristic. Can be toggled
   off in the UI for educational side-by-side comparison.

8. **Normalization.** Final `float32` array in `[0, 1]`, shape `(28, 28, 1)`.

## Warnings surfaced to the user

`preprocess_digit()` returns human-readable warnings (not just silent
best-effort behavior) when:

- the image appears blank or has almost no visible strokes
- the drawing touches every edge of the canvas (ambiguous framing)
- the foreground is very faint
- the detected digit is extremely small

## What this pipeline does not do

- It does not detect or correct perspective distortion (a photo taken at
  an angle).
- It does not handle multiple digits in one image -- that is a separate,
  explicitly experimental feature (`src/data/segmentation.py`, classical
  connected-components segmentation, documented as unreliable for
  touching/overlapping digits on the Batch Recognition page).
- The inversion heuristic can be wrong for unusual backgrounds (e.g. a
  digit drawn with a thick border matching the digit's own color); the
  manual override exists for this reason.
- None of this preprocessing can compensate for genuinely out-of-distribution
  input (multi-stroke cursive, non-Latin numerals, etc.) -- see
  docs/LIMITATIONS.md.
