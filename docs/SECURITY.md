# Security

This is a local/educational demo, not a hardened production service. This
document describes the defensive measures actually implemented, and is
honest about what is and isn't covered.

## Threats considered

### ZIP-slip / path traversal (Batch Recognition -> ZIP upload)

`src/utils/security.py::safe_extract_zip()`:

- Every extracted member's target path is resolved and checked to be
  strictly inside the destination directory before writing (`_is_within_directory()`).
  Member paths are also flattened (only the basename is used), so a
  crafted entry like `../../etc/passwd` or an absolute path cannot escape
  the extraction directory.
- Nested archives (`.zip` inside `.zip`) are rejected outright, not
  recursively extracted.
- Only image extensions (`.png`, `.jpg`, `.jpeg`, `.bmp`, `.webp`) are
  extracted; anything else is skipped.

### Archive / decompression bombs

- Total extracted size is capped (`MAX_ZIP_UNCOMPRESSED_BYTES`, 200 MB) and
  checked incrementally during extraction, not just at the end.
- Each member's extracted size is capped individually
  (`MAX_ZIP_MEMBER_BYTES`, 20 MB) and a suspicious compression ratio
  (`MAX_ZIP_COMPRESSION_RATIO`, 100x) is rejected as a likely "zip bomb"
  member.
- Archives with more than 5,000 entries are rejected before extraction
  begins.
- Pillow's own `Image.MAX_IMAGE_PIXELS` decompression-bomb guard is
  tightened to 40 million pixels (`src/utils/security.py`), well above any
  legitimate digit photo but far below Pillow's ~89-million-pixel default,
  reducing the memory-exhaustion attack surface from a single crafted
  image file.

### CSV formula injection

`src/utils/security.py::sanitize_csv_cell()` prefixes any cell value
starting with `=`, `+`, `-`, `@`, tab, or carriage return with a leading
single quote before writing CSV exports (batch results, low-confidence
filename lists) -- the standard mitigation against formula-injection
attacks that trigger when a victim opens the CSV in Excel/Sheets and a
cell is interpreted as a formula rather than plain text.

### Untrusted model/pickle deserialization

- The application never loads a user-supplied model file, checkpoint, or
  pickle of any kind at runtime. The only model ever loaded is the
  first-party artifact at `models/digitvision.keras`, whose SHA-256
  checksum is verified against `models/metadata.json` before use
  (`src/models/registry.py`).
- The original project used `joblib`/pickle for `labels.pkl` (an
  unnecessary artifact, given it only ever held `list(range(10))`) --
  pickle deserialization of untrusted data can execute arbitrary code;
  this project uses plain JSON for all metadata/labels instead, and the
  legacy `.h5`/`.pkl` files are documented for removal in
  docs/PROJECT_AUDIT.md and the repository's `.gitignore`.

### Malformed / hostile image uploads

- `src/utils/image_utils.py::load_image_safely()` wraps Pillow's decode in
  a `try/except` covering `UnidentifiedImageError`, `DecompressionBombError`,
  and generic `OSError`, converting every failure into a clean,
  user-facing `UnsupportedImageError` rather than an unhandled traceback
  (the original project's behavior for any corrupt upload).
- Uploads are capped at 8 MB per file (`MAX_UPLOAD_BYTES`, configurable via
  `DV_MAX_UPLOAD_BYTES`) before decoding is even attempted.
- Only a fixed allow-list of formats (PNG, JPEG, WEBP, BMP) is accepted;
  the declared format is cross-checked against Pillow's own detected
  format.
- Animated images are rejected to frame 0 only, not processed as a
  sequence.

### API-specific defenses (`api/main.py`)

- A global exception handler converts any unhandled exception into a
  generic 500 response with a request ID, never a raw Python traceback
  (`tests/test_api.py::test_api_predict_no_raw_traceback_on_error` verifies
  this).
- CORS is restricted to an explicit allow-list (`ApiConfig.cors_allow_origins`,
  defaulting to `http://localhost:8501`), not a wildcard.
- Batch prediction requests are capped at `ApiConfig.max_batch_size` (32)
  images per request.

## What is explicitly out of scope

- **No authentication/authorization.** This is a local/demo app with no
  user accounts; the FastAPI service has no auth layer. Do not expose it
  directly to the public internet without adding one.
- **No rate limiting.** Nothing in this project throttles request volume;
  a self-hosted deployment behind a reverse proxy should add this.
- **No secrets are used anywhere** in the application, the CI workflow, or
  the Docker setup -- there is nothing to leak, and none of the
  configuration in `.env.example` is sensitive.
- **No penetration testing or formal security audit** has been performed
  on this codebase. The measures above address the specific, concrete
  risks this application's own features introduce (file upload, ZIP
  extraction, CSV export); they are not a certification of general
  security hardness.
- **Adversarial-robustness is out of scope** -- see docs/LIMITATIONS.md.
  Nothing in this project defends the model itself against adversarially
  crafted input designed to fool the classifier.

## Reporting

This is an educational project with no dedicated security contact or
disclosure program. If you find an issue, please open a GitHub issue
describing it.
