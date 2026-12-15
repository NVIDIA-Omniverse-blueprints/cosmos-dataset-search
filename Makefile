# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Makefile for Cosmos Video Dataset Search

.PHONY: help install build test lint format clean docker run
.DEFAULT_GOAL := help

PYTHON := python3.12
UV := uv
DOCKER_BUILDKIT := 1
# Local intermediate; keep in sync with visual-search.Dockerfile's default.
DATA_DIR ?= $(HOME)/data
K400_JSON := $(DATA_DIR)/kinetics400_test.jsonl
LIMIT ?=

RED := \033[0;31m
GREEN := \033[0;32m
YELLOW := \033[0;33m
BLUE := \033[0;34m
NC := \033[0m 

help:
	@echo "$(BLUE)Cosmos Video Dataset Search - Build System$(NC)"
	@echo "$(BLUE)==========================================$(NC)"
	@grep -E '^[a-zA-Z0-9_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "$(YELLOW)%-20s$(NC) %s\n", $$1, $$2}'

# ==============================================================================
# Environment Setup
# ==============================================================================

install: 
	@echo "$(GREEN)Installing dependencies...$(NC)"
	$(MAKE) install-python
	@echo "$(BLUE)Installing CDS client CLI...$(NC)"
	$(MAKE) install-cds-cli
	@echo ""
	@echo "$(BLUE)----------------------------------------------------------$(NC)"
	@echo "Activate the environment with: source .venv/bin/activate"
	@echo "$(BLUE)----------------------------------------------------------$(NC)"

# Install only the optional benchmark extras (datasets, etc.)
.PHONY: install-benchmark
install-benchmark: install-python ## Install benchmarking/accuracy dependencies
	@echo "$(BLUE)Installing benchmark extras (datasets, pandas …)…$(NC)"
	UV_GIT_LFS=1 $(UV) sync --extra benchmark --index-strategy unsafe-best-match

install-python: 
	@echo "$(BLUE)Installing Python dependencies...$(NC)"
	$(UV) venv .venv --python $(PYTHON)
	@echo "$(BLUE)Installing all dependencies from pyproject.toml...$(NC)"
	UV_GIT_LFS=1 $(UV) sync --all-extras --index-strategy unsafe-best-match

install-cds-cli: ## Install CDS client CLI as 'cds' command - Run make install-python first
	@echo "$(BLUE)Installing CDS client CLI ...$(NC)"
	$(UV) pip install --python .venv/bin/python -e ".[client]" --index-strategy unsafe-best-match
	@echo ""
	@echo "$(BLUE)Verifying installation...$(NC)"
	@. .venv/bin/activate && which cds > /dev/null 2>&1 && echo "$(GREEN)✓ CDS CLI installed successfully!$(NC)" || echo "$(RED)✗ Installation verification failed$(NC)"
	@echo ""
	@echo "$(YELLOW)━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━$(NC)"
	@echo "$(YELLOW)To use the CLI:$(NC)"
	@echo "$(YELLOW)━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━$(NC)"
	@echo "1. Activate the virtual environment:"
	@echo "   $(GREEN)source .venv/bin/activate$(NC)"
	@echo ""
	@echo "2. Verify installation:"
	@echo "   $(GREEN)cds --help$(NC)"
	@echo ""
	@echo "3. Configure your API endpoint:"
	@echo "   $(GREEN)cds config set --profile <profile_name>$(NC) "
	@echo "   $(GREEN)'local' for docker-compose based local deployment$(NC)"
	@echo "   $(GREEN)'default' as the default profile$(NC)"
	@echo ""
	@echo "   $(GREEN)or create ~/.config/cds/config with the following contents:$(NC)"
	@echo "   $(GREEN)[default]$(NC)"
	@echo "   $(GREEN)api_endpoint = http://<host_ip>:<port>$(NC)"
	@echo ""
	@echo "   $(GREEN)[local]$(NC)"
	@echo "   $(GREEN)api_endpoint = http://localhost:8888 (for docker-compose based local deployment)$(NC)"
	@echo ""
	@echo "4. Start using CDS:"
	@echo "   $(GREEN)cds pipelines list --profile <profile_name>$(NC)"
	@echo "   $(GREEN)cds collections list --profile <profile_name>$(NC)"
	@echo ""
	@echo "5. To start the CDS services locally, run:$(NC)"
	@echo "  $(GREEN) make build-docker$(NC)"
	@echo ""
	@echo "$(YELLOW)━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━$(NC)"

# ==============================================================================
# Docker 
# ==============================================================================

IMAGE_TAG ?= 2.0.0
PYTHON_BASE_IMAGE ?= cds-python-base:$(IMAGE_TAG)
CDS_IMAGE ?= cosmos-dataset-search:$(IMAGE_TAG)
COSMOS_EMBED_IMAGE ?= cosmos-embed1-oss:$(IMAGE_TAG)
METADATA_POSTGRES_IMAGE ?= cds-postgres:$(IMAGE_TAG)
CRADIO_V4_IMAGE ?= cvds-cradio-v4:$(IMAGE_TAG)
HOST_SETUP_IMAGE ?= host-setup:$(IMAGE_TAG)
DOCKER_PLATFORM ?= linux/amd64

.PHONY: build-docker build-python-base build-visual-search build-cosmos-embed-oss-pytorch build-postgres build-host-setup build-cradio-v4 download-ce1-model

build-docker: build-visual-search build-cosmos-embed-oss-pytorch build-postgres build-cradio-v4

build-python-base:
	docker build --platform "$(DOCKER_PLATFORM)" -f docker/base/python-base.Dockerfile -t "$(PYTHON_BASE_IMAGE)" .

build-visual-search: build-python-base
	docker build --platform "$(DOCKER_PLATFORM)" --build-arg PYTHON_BASE_IMAGE="$(PYTHON_BASE_IMAGE)" -f docker/services/visual-search.Dockerfile -t "$(CDS_IMAGE)" .

build-cosmos-embed-oss-pytorch:
	docker build --platform "$(DOCKER_PLATFORM)" -f docker/services/cosmos-embed-oss-pytorch.Dockerfile -t "$(COSMOS_EMBED_IMAGE)" .

build-postgres:
	docker build --platform "$(DOCKER_PLATFORM)" -t "$(METADATA_POSTGRES_IMAGE)" docker/services/postgres

build-cradio-v4:
	docker build --platform "$(DOCKER_PLATFORM)" --build-arg BUILD_COMMIT="$(shell git rev-parse HEAD)" -f src/models/cradio_v4/Dockerfile.oss -t "$(CRADIO_V4_IMAGE)" src/models/cradio_v4

# Use an interpreter with the service and test dependencies installed.
.PHONY: test-cradio-v4 test-adaptive-packaging-local
test-cradio-v4: ## Run v4 model and shared build-helper tests
	cd src/models/cradio_v4 && "$(PYTHON)" -m pytest --rootdir=. --confcutdir=. -o addopts='' tests -q

test-adaptive-packaging-local: ## Validate Compose, Helm and deployment tools
	REQUIRE_DEPLOY_TOOLS=1 "$(PYTHON)" -m pytest -o addopts='' deploy/standalone/tests -q

build-host-setup:
	docker build --platform "$(DOCKER_PLATFORM)" -f infra/blueprint/host-setup-docker/Dockerfile -t "$(HOST_SETUP_IMAGE)" .

download-ce1-model:
	bash deploy/standalone/scripts/download_ce1_model.sh

prepare-dataset: check-install
	@if [ -z "$(CONFIG)" ]; then \
	  echo "$(RED)ERROR: CONFIG=<path_to_yaml> is required$(NC)"; exit 2; \
	fi
	@echo "$(BLUE)Preparing dataset using $(CONFIG)...$(NC)"
	. .venv/bin/activate && python scripts/prepare_dataset.py $(CONFIG)

# ================================================
# Collection Ingestion Targets
# ================================================

ingest: check-install ## Ingest dataset into collection (use INGEST_FLAGS for options)
	@echo "$(BLUE)Ingesting dataset into collection with flags: $(INGEST_FLAGS)$(NC)"
	. .venv/bin/activate && python scripts/evals/accuracy/ingest_only.py $(INGEST_FLAGS)

ingest-msrvtt: ## Ingest full MSRVTT dataset into collection
	@echo "$(BLUE)Ingesting MSRVTT dataset into collection...$(NC)"
	$(MAKE) ingest INGEST_FLAGS="--dataset friedrichor/MSR-VTT --collection-name 'MSR-VTT Collection'"

ingest-msrvtt-small: ## Ingest 100 MSRVTT videos into collection (for quick testing)
	@echo "$(BLUE)Ingesting MSRVTT dataset (100 videos) into collection...$(NC)"
	$(MAKE) ingest INGEST_FLAGS="--dataset friedrichor/MSR-VTT --collection-name 'MSR-VTT Small Collection' --limit 100"

# ==============================================================================
# Accuracy / Benchmarking
# ==============================================================================

# make accuracy ACC_FLAGS="--dataset-file=/data/my.jsonl --video-dir=/data/videos --top-k=5"
ACC_FLAGS ?=
INGEST_FLAGS ?=
ACCURACY_FLAGS ?=

accuracy: check-install
	@echo "$(BLUE)Running accuracy evaluation with flags: $(ACC_FLAGS)$(NC)"
	. .venv/bin/activate && python scripts/evals/accuracy/evaluate.py $(ACC_FLAGS)

accuracy-msrvtt:
	@echo "$(BLUE)Running MSRVTT accuracy evaluation on full test split...$(NC)"
	$(MAKE) accuracy ACC_FLAGS="--dataset friedrichor/MSR-VTT --top-k=10 --relevance-level=instance"

accuracy-only: check-install ## Run accuracy evaluation on existing collection (use ACCURACY_FLAGS for options)
	@echo "$(BLUE)Running accuracy evaluation on existing collection with flags: $(ACCURACY_FLAGS)$(NC)"
	. .venv/bin/activate && python scripts/evals/accuracy/accuracy_only.py $(ACCURACY_FLAGS)

accuracy-only-msrvtt: check-install ## Run accuracy evaluation on existing MSR-VTT collection
	@echo "$(BLUE)Running accuracy evaluation on MSR-VTT collection...$(NC)"
	$(MAKE) accuracy-only ACCURACY_FLAGS="--collection-name 'MSR-VTT Accuracy Test' --dataset friedrichor/MSR-VTT --top-k=10 --relevance-level=instance"

accuracy-only-msrvtt-small: check-install ## Run accuracy evaluation on existing MSR-VTT collection (100 queries)
	@echo "$(BLUE)Running accuracy evaluation on MSR-VTT collection (100 queries)...$(NC)"
	$(MAKE) accuracy-only ACCURACY_FLAGS="--collection-name 'MSR-VTT Accuracy Test' --dataset friedrichor/MSR-VTT --top-k=10 --relevance-level=instance --limit=100"

# ==============================================================================
# C-Radio Accuracy Evaluation
# ==============================================================================

check-install:
	@echo "$(BLUE)Checking for required dependencies...$(NC)"
	@if [ ! -f "uv.lock" ]; then \
		echo "$(RED)ERROR: uv.lock file not found.$(NC)"; \
		echo "$(YELLOW)Please run 'make install' to generate the lock file.$(NC)"; \
		exit 1; \
	fi
	@if [ ! -f "pyproject.toml" ]; then \
		echo "$(RED)ERROR: pyproject.toml file not found.$(NC)"; \
		echo "$(YELLOW)Please ensure you're in the project root directory.$(NC)"; \
		exit 1; \
	fi
	@if [ ! -f ".venv/bin/activate" ]; then \
		echo "$(RED)ERROR: .venv/bin/activate file not found.$(NC)"; \
		echo "$(YELLOW)Please run 'make install' to generate the activate file.$(NC)"; \
		exit 1; \
	fi
	@echo "$(GREEN)Project files ready for Docker builds$(NC)"
