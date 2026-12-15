#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Keep model artifacts immutable and direct all writable caches outside /opt.
set -eu

CRADIO_INSTALL_ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
case ${MODEL_VERSION:-c-radio_v4-h} in
    c-radio_v4-h-av) checkpoint=c-radio_v4-h_half_av.pth.tar ;;
    *) checkpoint=c-radio_v4-h_half.pth.tar ;;
esac
MODEL_PATH=${MODEL_PATH:-"$CRADIO_INSTALL_ROOT/models/$checkpoint"}
RADIO_REPO=${RADIO_REPO:-"$CRADIO_INSTALL_ROOT/radio"}
HF_HUB_CACHE=${HF_HUB_CACHE:-"$CRADIO_INSTALL_ROOT/models/huggingface/hub"}

[ -r "$MODEL_PATH" ] || { echo 'C-RADIO v4 checkpoint is missing' >&2; exit 1; }
[ -r "$RADIO_REPO/hubconf.py" ] || { echo 'C-RADIO v4 source is missing' >&2; exit 1; }

# The Python loader checks weights, every source file and the complete text
# snapshot against the same build manifest before executing RADIO code.
export MODEL_PATH RADIO_REPO HF_HUB_CACHE
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
exec "$@"
