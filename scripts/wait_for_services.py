#!/usr/bin/env python3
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

"""
Service waiting utility for integration tests.

This script waits for services from docker-compose.build.yml to be ready before running tests.
Configured to work with the actual service ports and endpoints from the compose file.
"""

import logging
import os
import sys
import time
from importlib import import_module
from pathlib import Path
from typing import List, Optional, Sequence, Union

import requests

if __package__:
    from .health_checks import MODEL_READINESS_ENDPOINTS, get_health_response
else:
    from health_checks import MODEL_READINESS_ENDPOINTS, get_health_response

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Service configuration
SERVICES = {
    "milvus": {
        "url": "http://localhost:9091",
        "health_endpoint": "/healthz",
        "timeout": 120,
    },
    "cosmos-embed": {
        "url": "http://localhost:9000",
        "health_endpoint": "/v1/health/ready",
        "timeout": 180,
    },
    "cradio-v4-nim": {
        "url": "http://localhost:8001",
        "health_endpoint": "/v1/health/ready",
        "timeout": 600,
    },
    "cosmos-reason": {
        "url": "http://localhost:8002",
        "health_endpoint": MODEL_READINESS_ENDPOINTS,
        "timeout": 900,
    },
    "metadata-db": {
        "timeout": 120,
    },
    "visual-search": {
        "url": "http://localhost:8888",
        "health_endpoint": "/v1/ready",
        "timeout": 120,
    },
}


def check_http_service(
    service_name: str,
    url: str,
    endpoint: Union[str, Sequence[str]],
    timeout: int = 60,
) -> bool:
    """Check if an HTTP service is ready."""
    start_time = time.time()

    logger.info("Checking %s at %s using %s", service_name, url, endpoint)

    while time.time() - start_time < timeout:
        try:
            response = (
                requests.get(f"{url}{endpoint}", timeout=5)
                if isinstance(endpoint, str)
                else get_health_response(url, endpoint, timeout=5)
            )
            if response.status_code == 200:
                logger.info(f"{service_name} is ready")
                return True
            else:
                logger.debug(f"  {service_name} returned status {response.status_code}")
        except requests.exceptions.RequestException as e:
            logger.debug(f"  {service_name} connection failed: {e}")

        time.sleep(2)

    logger.error(f"✗ {service_name} failed to become ready within {timeout}s")
    return False


def check_database_service(service_name: str, timeout: int = 60) -> bool:
    """Check if database service is ready."""
    import subprocess

    user = os.environ.get("METADATA_POSTGRES_USER", "cvds")
    database = os.environ.get("METADATA_POSTGRES_DB", "cvds")
    password = os.environ.get("METADATA_POSTGRES_PASSWORD", "cvds")
    start_time = time.time()
    logger.info(f"Checking {service_name} database")

    def check_with_psycopg2() -> bool:
        try:
            psycopg2 = import_module("psycopg2")

            conn = psycopg2.connect(
                host="localhost",
                port=5432,
                dbname=database,
                user=user,
                password=password,
                connect_timeout=5,
            )
            conn.close()
            return True
        except Exception as e:
            logger.debug(f"  {service_name} psycopg2 check failed: {e}")
            return False

    while time.time() - start_time < timeout:
        try:
            result = subprocess.run(
                [
                    "pg_isready",
                    "-h",
                    "localhost",
                    "-p",
                    "5432",
                    "-U",
                    user,
                    "-d",
                    database,
                ],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if result.returncode == 0:
                logger.info(f" {service_name} is ready")
                return True
            else:
                logger.debug(f"  {service_name} not ready: {result.stdout}")
                if check_with_psycopg2():
                    logger.info(f" {service_name} is ready")
                    return True
        except FileNotFoundError:
            if check_with_psycopg2():
                logger.info(f" {service_name} is ready")
                return True
        except subprocess.TimeoutExpired:
            logger.debug(f"  {service_name} check timed out")
        except Exception as e:
            logger.debug(f"  {service_name} check failed: {e}")

        time.sleep(2)

    logger.error(f"✗ {service_name} failed to become ready within {timeout}s")
    return False


def configured_backend() -> str:
    """Resolve the same shell/.env backend selection as the Compose launcher."""
    from dotenv import dotenv_values

    env_file = Path(__file__).resolve().parents[1] / "deploy/standalone/.env"
    backend = os.getenv("VECTOR_DB_BACKEND") or dotenv_values(env_file).get(
        "VECTOR_DB_BACKEND", "milvus"
    )
    if backend not in {"milvus", "lancedb"}:
        raise ValueError("VECTOR_DB_BACKEND must be milvus or lancedb")
    return backend


def wait_for_services(services: Optional[List[str]] = None) -> bool:
    """Wait for all specified services to be ready."""
    if services is None:
        services = list(SERVICES.keys())
        if configured_backend() == "lancedb":
            services.remove("milvus")
        if os.getenv("CVDS_REMOTE_CR2", "false") == "true":
            services.remove("cosmos-reason")

    logger.info(f"Waiting for services: {', '.join(services)}")

    failed_services = []

    for service_name in services:
        if service_name not in SERVICES:
            logger.error(f"Unknown service: {service_name}")
            failed_services.append(service_name)
            continue

        config = SERVICES[service_name]

        if service_name == "metadata-db":
            success = check_database_service(service_name, config["timeout"])
        else:
            success = check_http_service(
                service_name,
                config["url"],
                config["health_endpoint"],
                config["timeout"],
            )

        if not success:
            failed_services.append(service_name)

    if failed_services:
        logger.error(f"Failed to start services: {', '.join(failed_services)}")
        return False

    logger.info("All services are ready!")
    return True


def main():
    """Main function."""
    # Parse command line arguments
    import argparse

    parser = argparse.ArgumentParser(description="Wait for services to be ready")
    parser.add_argument(
        "--services",
        nargs="+",
        default=None,
        help="Services to wait for (default: all services)",
    )
    parser.add_argument(
        "--timeout", type=int, default=300, help="Global timeout in seconds"
    )
    parser.add_argument("--verbose", action="store_true", help="Enable verbose logging")
    parser.add_argument(
        "--novs", action="store_true", help="Skip visual-search service"
    )

    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    # Wait for services
    start_time = time.time()
    success = wait_for_services(args.services)

    elapsed = time.time() - start_time
    logger.info(f"Service check completed in {elapsed:.2f}s")

    if not success:
        logger.error("Some services failed to start")
        sys.exit(1)

    logger.info("All services are ready for testing!")
    sys.exit(0)


if __name__ == "__main__":
    main()
