# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Response headers for downloadable exports."""

import unicodedata
from urllib.parse import quote


def attachment_content_disposition(filename: str) -> str:
    """Encode a safe download name using RFC 6266/8187 filename parameters.

    Keep normal ASCII names unchanged. Replace path separators, reserved filename
    characters, controls and line separators in both representations, retaining Unicode in
    filename*. The ASCII fallback also avoids ambiguous percent escapes.
    """
    filename = "".join(
        (
            "_"
            if char in '<>:"/\\|?*'
            or unicodedata.category(char) in {"Cc", "Cf", "Cs", "Zl", "Zp"}
            else char
        )
        for char in filename
    )
    fallback = "".join(
        char if char.isascii() and char != "%" else "_" for char in filename
    )
    value = f'attachment; filename="{fallback}"'
    if fallback != filename:
        value += f"; filename*=UTF-8''{quote(filename, safe='')}"
    return value
