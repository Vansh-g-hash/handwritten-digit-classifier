# Deployment

## Option 1: Streamlit Community Cloud (recommended, no Docker needed)

This is the simplest path and the one the project was specifically built
to support.

1. Push this repository to GitHub (see the top-level README for exactly
   what to `git add`/`git rm` first).
2. Go to [share.streamlit.io](https://share.streamlit.io), sign in, and
   click "New app."
3. Point it at your repository, branch `main`, and main file `app.py`.
4. Under "Advanced settings," set the Python version to 3.11 or 3.12.
5. Streamlit Cloud installs from `requirements.txt` automatically -- no
   extra configuration needed. `.streamlit/config.toml` (dark theme,
   50 MB upload limit) is already committed and will be picked up
   automatically.
6. Deploy. The app reads its trained model from `models/digitvision.keras`
   (already committed in this repository) via `@st.cache_resource`, so it
   loads once per instance, not on every rerun.

No environment variables are required for a basic deployment --
`.env.example` documents optional tuning knobs (`src/config.py`), all with
sensible defaults.

**The FastAPI service (`api/main.py`) is not deployed by Streamlit
Community Cloud** -- that platform only serves the Streamlit app. If you
want the API publicly reachable too, deploy it separately (see Option 3,
or any standard ASGI host).

## Option 2: Local development

```bash
pip install -r requirements.txt -r requirements-dev.txt
streamlit run app.py            # UI at http://localhost:8501
python -m uvicorn api.main:app --reload --port 8000   # API at http://localhost:8000
```

The Makefile wraps these: `make install-dev`, `make run`, `make api`.

## Option 3: Docker / self-hosted

```bash
docker build -t digitvision-lab .
docker run --rm -p 8501:8501 digitvision-lab      # Streamlit UI
# or, for the API instead:
docker run --rm -p 8000:8000 digitvision-lab \
  python -m uvicorn api.main:app --host 0.0.0.0 --port 8000
```

Or via Compose (runs both services):

```bash
docker compose up
```

The Dockerfile installs from `requirements.txt` (runtime deps only, no
dev/test tooling) and expects `models/` to already contain trained
artifacts at build time -- it does not train a model during the image
build. If you need to retrain first, do that on the host (or in a
separate build stage) before building the image.

## Retraining before deploying (optional)

The repository already includes a trained, evaluated, and calibrated
model (`models/digitvision.keras` and friends). You only need to retrain
if you want to reproduce the pipeline yourself or change something:

```bash
python scripts/train.py --architecture small_cnn --run-name small_cnn
# re-run the line above repeatedly; it resumes from models/_checkpoints/small_cnn/state.json
# until it converges or hits --max-epochs

python scripts/evaluate.py --run-names small_cnn
python scripts/calibrate.py --run-name small_cnn
python scripts/export_model.py --run-name small_cnn
python scripts/robustness_battery.py --run-names small_cnn
```

See docs/ARCHITECTURE.md, "Reproducible training pipeline," for why
`train.py` is resumable rather than a single blocking call.

## Platform notes

- **Python:** 3.11 or 3.12 preferred; this project was built and tested
  against Python 3.10.12 with TensorFlow 2.17.0, and TensorFlow 2.17
  supports 3.9 through 3.12.
- **CPU vs GPU:** everything in this project (training, inference,
  benchmarks in docs/MODEL_CARD.md) was run and measured CPU-only. GPU
  acceleration will change training and inference latency but is not
  required for either.
- **`opencv-python-headless`** is used deliberately instead of
  `opencv-python`, since Streamlit Cloud and most container base images
  have no X11/GUI libraries; the Dockerfile still installs `libglib2.0-0`
  and `libgomp1`, which `opencv-python-headless` needs even without any
  GUI dependency.
