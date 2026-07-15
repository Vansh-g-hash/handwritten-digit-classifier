# Explainability

Implemented in `src/models/explainability.py`, exposed on the
Explainability page and the FastAPI `/api/v1/explain` endpoint. Every
method returns a heatmap the same size as the input digit, plus raises a
clear `ExplainabilityError` (shown to the user, not a raw traceback) if it
cannot run for the current model or input.

## Methods

### Grad-CAM (Selvaraju et al., 2017)

Uses the gradient of the target class score with respect to the last
convolutional layer's feature maps, globally average-pools those
gradients into per-channel importance weights, and produces a
coarse (feature-map-resolution) heatmap upsampled to input size. Requires
at least one `Conv2D` layer; raises `ExplainabilityError` for models
without one (e.g. `baseline_dense`, which is dense-only).

### Vanilla saliency

`|d(class score)/d(pixel)|`, the simplest gradient-based attribution
method. Fast, but known to produce visually noisy maps that can
overemphasize high-frequency, not necessarily semantically meaningful,
pixels.

### Integrated Gradients (Sundararajan et al., 2017)

Integrates the gradient along a straight-line path from a black baseline
image to the actual input (30 interpolation steps by default), addressing
some of vanilla saliency's known issues (gradient saturation). Still
sensitive to the baseline choice -- a black baseline is standard for MNIST
since the background is black by convention, but this is a modeling choice
worth being aware of, not a universal default.

### Occlusion sensitivity

Slides a small occluding patch (default 4x4, stride 2) across the image
and measures how much the target class's score drops when each region is
blacked out. Directly interpretable ("the model's confidence fell by X
when this region was hidden") but coarser and much slower (one forward
pass per patch position) than the gradient-based methods.

## Important caveats

- **Attribution is not causation.** These maps show which input regions
  influenced the model's *numerical* output. They do not prove the model
  is reasoning about "digit shape" the way a human would, and a
  highlighted region is not proof that the model used it for a sound
  reason.
- **Saliency maps can be misleading.** Published research (e.g. Adebayo
  et al., 2018, "Sanity Checks for Saliency Maps") has shown some
  attribution methods can produce visually plausible-looking heatmaps even
  when disconnected from the model's actual learned parameters, under
  certain randomization tests. This project has not run those sanity
  checks against its own model; the explainability page's caveats should
  be read as a general caution, not a specific certification.
- **Grad-CAM's resolution is limited by the last conv layer's feature map
  size** (for `small_cnn`, quite coarse given the model's few conv/pool
  stages on a 28x28 input) -- the heatmap is bilinearly upsampled, which
  can visually oversmooth the true region of influence.
- These methods are shown for education, not as a debugging or safety
  certification tool for any deployment decision.

## Side-by-side comparison

The Explainability page runs all four methods on the same input and shows
the top-2 predicted classes' attributions side by side specifically so
users can see how much attribution maps can differ between methods for
the *same* prediction -- reinforcing that no single method is "the" ground
truth explanation.
