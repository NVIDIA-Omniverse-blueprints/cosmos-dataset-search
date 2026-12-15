# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reject host-architecture binaries in a cross-installed runtime environment."""

import argparse
from pathlib import Path


def verify(root, arch):
    expected = {"amd64": 62, "arm64": 183}[arch]
    checked = 0
    debugger_helpers = 0
    helper_arches = {
        "attach_linux_x86.so": 3,
        "attach_linux_amd64.so": 62,
        "attach_linux_x86_64.so": 62,
        "attach_linux_arm64.so": 183,
        "attach_linux_aarch64.so": 183,
    }
    for path in root.rglob("*"):
        if path.is_symlink() or not path.is_file():
            continue
        if ".so" not in path.name and "/bin/" not in str(path):
            continue
        with path.open("rb") as stream:
            header = stream.read(20)
        if not header.startswith(bytes([127]) + b"ELF"):
            continue
        endian = "little" if header[5] == 1 else "big"
        machine = int.from_bytes(header[18:20], endian)
        # debugpy intentionally bundles attach helpers for multiple processes.
        # Check these named helper binaries against their advertised architecture;
        # imported extension modules must still match the runtime TARGETARCH.
        if (
            "debugpy/_vendored/pydevd/pydevd_attach_to_process/" in str(path)
            and path.name in helper_arches
        ):
            if machine != helper_arches[path.name]:
                raise RuntimeError(f"{path}: debugger helper architecture mismatch")
            debugger_helpers += 1
            continue
        if machine != expected:
            raise RuntimeError(f"{path}: ELF machine {machine}, expected {expected}")
        checked += 1
    if not checked:
        raise RuntimeError("No runtime ELF libraries were checked")
    print(
        f"PASS: {checked} runtime ELF binaries match {arch}; {debugger_helpers} debugger helpers checked by name"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("arch", choices=("amd64", "arm64"))
    args = parser.parse_args()
    verify(args.root, args.arch)
