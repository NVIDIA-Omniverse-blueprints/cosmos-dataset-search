# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
C-RADIO v4 Main Entry Point

Starts the FastAPI server for the C-RADIO embedding service.
"""

import os

import uvicorn

from .inference import app


def main():
    """Start the standalone C-RADIO v4 service."""
    port = int(os.environ.get("NIM_HTTP_API_PORT", "8000"))
    host = os.environ.get("NIM_HTTP_HOST", "0.0.0.0")

    print("=" * 60)
    print("C-RADIO v4 Starting")
    print(f"Host: {host}:{port}")
    print("=" * 60)

    uvicorn.run(
        app,
        host=host,
        port=port,
        log_level="info",
    )


if __name__ == "__main__":
    main()
