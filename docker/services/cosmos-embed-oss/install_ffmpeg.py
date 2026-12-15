# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Replace wheel-owned FFmpeg with the patched, local-input-only release build."""

import ctypes
import sysconfig
from pathlib import Path

codec = Path(sysconfig.get_path("purelib")) / "PyNvVideoCodec"
if not codec.is_dir():
    raise RuntimeError("PyNvVideoCodec installation is missing")
for name in ("libavformat", "libavutil"):
    libraries = list(codec.glob(f"{name}.so*"))
    if not libraries:
        raise RuntimeError(f"Expected bundled {name} was not found")
    for library in libraries:
        library.unlink()
    for library in Path("/opt/cosmos-ffmpeg/lib").glob(f"{name}.so*"):
        (codec / library.name).symlink_to(library)

util = ctypes.CDLL(str(codec / "libavutil.so.61"))
util.av_version_info.restype = ctypes.c_char_p
assert util.av_version_info() == b"9.1", util.av_version_info()
fmt = ctypes.CDLL(str(codec / "libavformat.so.63"))
fmt.av_find_input_format.argtypes = [ctypes.c_char_p]
fmt.av_find_input_format.restype = ctypes.c_void_p
assert fmt.av_find_input_format(b"mov"), "MP4 demuxer is missing"
assert fmt.av_find_input_format(b"rtsp") is None, "RTSP must not be compiled in"
fmt.avio_enum_protocols.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int]
fmt.avio_enum_protocols.restype = ctypes.c_char_p
for output in (0, 1):
    state = ctypes.c_void_p()
    protocols = set()
    while protocol := fmt.avio_enum_protocols(ctypes.byref(state), output):
        protocols.add(protocol.decode())
    assert protocols <= {"file", "pipe"}, protocols
print("Verified FFmpeg 9.1 ABI, MP4 support, and local-only protocols")
