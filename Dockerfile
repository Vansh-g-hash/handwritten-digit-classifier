# DigitVision Lab -- container image for the Streamlit app.
#
# This is provided for local/self-hosted use. Streamlit Community Cloud
# deployment does NOT need Docker at all -- see docs/DEPLOYMENT.md for the
# simpler, recommended path (point Streamlit Cloud at app.py directly).
#
# Build:  docker build -t digitvision-lab .
# Run:    docker run --rm -p 8501:8501 digitvision-lab
# Or:     docker compose up

FROM python:3.11-slim AS base

# opencv-python-headless still dynamically links a few shared libraries
# (libglib, libgomp) even without any GUI/X11 dependency.
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Trained model artifacts (models/digitvision.keras etc.) must already
# exist in the build context -- this image serves a pre-trained model, it
# does not train one during the build. Run `make train evaluate calibrate
# export` (or the equivalent scripts) beforehand if models/ is empty.

ENV PYTHONUNBUFFERED=1 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD curl -f http://localhost:8501/_stcore/health || exit 1

CMD ["python", "-m", "streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
