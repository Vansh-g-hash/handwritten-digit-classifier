.PHONY: install install-dev train evaluate calibrate export test coverage lint format format-check \
        type-check run api cli-demo smoke-test validate-artifacts docker-build docker-run clean \
        install-win test-win run-win api-win clean-win

PYTHON ?= python3
RUN_NAME ?= small_cnn
ARCHITECTURE ?= small_cnn

# --- Setup -------------------------------------------------------------

install:
	$(PYTHON) -m pip install -r requirements.txt

install-dev:
	$(PYTHON) -m pip install -r requirements.txt -r requirements-dev.txt

# --- Training pipeline (see docs/ARCHITECTURE.md) -----------------------
# Each target is a single, resumable step. Re-run `train` repeatedly (it
# picks up from models/_checkpoints/<run-name>/state.json) until training
# converges or hits --max-epochs.

train:
	$(PYTHON) scripts/train.py --architecture $(ARCHITECTURE) --run-name $(RUN_NAME)

evaluate:
	$(PYTHON) scripts/evaluate.py --run-names $(RUN_NAME)

calibrate:
	$(PYTHON) scripts/calibrate.py --run-name $(RUN_NAME)

export:
	$(PYTHON) scripts/export_model.py --run-name $(RUN_NAME)

# --- Quality gates -------------------------------------------------------

test:
	COVERAGE_FILE=/tmp/.coverage $(PYTHON) -m pytest tests/ -v

coverage:
	COVERAGE_FILE=/tmp/.coverage $(PYTHON) -m pytest tests/ --cov=src --cov=api --cov=cli --cov-report=term-missing

lint:
	$(PYTHON) -m ruff check .

format:
	$(PYTHON) -m black .

format-check:
	$(PYTHON) -m black --check .

type-check:
	$(PYTHON) -m mypy src api cli scripts

# --- Running the app / API / CLI ----------------------------------------

run:
	$(PYTHON) -m streamlit run app.py

api:
	$(PYTHON) -m uvicorn api.main:app --reload --port 8000

cli-demo:
	$(PYTHON) -m cli.predict --help

smoke-test:
	$(PYTHON) -c "from api.main import app" && echo "api/main.py imports cleanly"
	@echo "Starting a headless Streamlit server for 8s to verify app.py serves pages..."
	$(PYTHON) -m streamlit run app.py --server.headless true --server.port 8501 & \
	APP_PID=$$!; sleep 8; \
	curl -sf http://localhost:8501/_stcore/health && echo "Streamlit app is healthy"; \
	kill $$APP_PID

validate-artifacts:
	$(PYTHON) -c "from src.models.registry import load_active_model; load_active_model(); print('Model artifacts load and validate successfully.')"

# --- Docker ---------------------------------------------------------------

docker-build:
	docker build -t digitvision-lab:latest .

docker-run:
	docker run --rm -p 8501:8501 digitvision-lab:latest

# --- Cleanup ----------------------------------------------------------

clean:
	find . -type d -name "__pycache__" -not -path "./.git/*" -exec rm -rf {} + 2>/dev/null || true
	rm -rf .pytest_cache .ruff_cache .mypy_cache htmlcov .coverage .coverage.*

# --- Windows (cmd.exe) equivalents ---------------------------------------
# Invoke explicitly, e.g. `make install-win`, since `make` on Windows may
# not default to these without a compatible shell.

install-win:
	$(PYTHON) -m pip install -r requirements.txt -r requirements-dev.txt

test-win:
	set COVERAGE_FILE=%TEMP%\.coverage && $(PYTHON) -m pytest tests/ -v

run-win:
	$(PYTHON) -m streamlit run app.py

api-win:
	$(PYTHON) -m uvicorn api.main:app --reload --port 8000

clean-win:
	del /s /q *.pyc
	rmdir /s /q .pytest_cache .ruff_cache .mypy_cache htmlcov 2>nul
