.PHONY: install train evaluate inference test lint clean docker-build docker-run

# ============================================================================
# GeoMix Makefile
# ============================================================================

# Configuration
CONFIG ?= src/config/base.yaml
CHECKPOINT ?= checkpoints/final.pt
PYTHON ?= python
GPU ?= 0

# ---- Setup -----------------------------------------------------------------

install:
	pip install -r requirements.txt

install-dev:
	pip install -r requirements.txt
	pip install pytest black isort flake8

# ---- Training --------------------------------------------------------------

train:
	CUDA_VISIBLE_DEVICES=$(GPU) $(PYTHON) train.py --config $(CONFIG)

train-large:
	CUDA_VISIBLE_DEVICES=$(GPU) $(PYTHON) train.py --config src/config/large.yaml

train-resume:
	CUDA_VISIBLE_DEVICES=$(GPU) $(PYTHON) train.py --config $(CONFIG) --resume $(CHECKPOINT)

# ---- Evaluation ------------------------------------------------------------

evaluate:
	CUDA_VISIBLE_DEVICES=$(GPU) $(PYTHON) evaluate.py --config $(CONFIG) --checkpoint $(CHECKPOINT)

evaluate-noise:
	CUDA_VISIBLE_DEVICES=$(GPU) $(PYTHON) evaluate.py --config $(CONFIG) --checkpoint $(CHECKPOINT) --noise-eval

# ---- Inference -------------------------------------------------------------

inference:
	CUDA_VISIBLE_DEVICES=$(GPU) $(PYTHON) inference.py --config $(CONFIG) --checkpoint $(CHECKPOINT) \
		--audio $(AUDIO) --video $(VIDEO)

# ---- Testing & Linting -----------------------------------------------------

test:
	$(PYTHON) -m pytest tests/ -v --tb=short

lint:
	black --check src/ data/ tests/ train.py evaluate.py inference.py
	isort --check src/ data/ tests/ train.py evaluate.py inference.py
	flake8 src/ --max-line-length 100

format:
	black src/ data/ tests/ train.py evaluate.py inference.py
	isort src/ data/ tests/ train.py evaluate.py inference.py

# ---- Docker ----------------------------------------------------------------

docker-build:
	docker build -t geomix:latest .

docker-run:
	docker run --gpus all -v $(PWD)/data:/workspace/geomix/data \
		-v $(PWD)/checkpoints:/workspace/geomix/checkpoints \
		geomix:latest

# ---- Utilities -------------------------------------------------------------

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true
	rm -rf .pytest_cache build dist *.egg-info

clean-checkpoints:
	rm -rf checkpoints/

clean-all: clean clean-checkpoints
	rm -rf results/ logs/ wandb/ runs/
