# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from contextlib import contextmanager

try:
    import nvtx
except ImportError:
    nvtx = None


@contextmanager
def nvtx_range(name: str):
    """NVTX Profiling context manager, does nothing if nvtx is not available"""
    if nvtx is not None:
        with nvtx.annotate(name, color="green"):
            yield
    else:
        yield
