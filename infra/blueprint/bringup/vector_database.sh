#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Source this before provisioning. Read Helm's effective backend selection so
# an environment override and a values.yaml edit take the same runtime path.
VECTOR_DATABASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CDS_IMAGE_ARGS=(--set-string "visualSearch.image.repository=${VISUAL_SEARCH_IMAGE_REPOSITORY:?Set the CDS repository}"
                --set-string "visualSearch.image.tag=${VISUAL_SEARCH_IMAGE_TAG:?Set the CDS tag}")
VECTOR_DATABASE_HELM_ARGS=()
if [[ -n "${VECTOR_DB_BACKEND:-}" ]]; then
  case "$VECTOR_DB_BACKEND" in
    milvus|lancedb) ;;
    *) echo "VECTOR_DB_BACKEND must be milvus or lancedb." >&2; return 2 ;;
  esac
  VECTOR_DATABASE_HELM_ARGS+=(--set-string "vectorDatabase.backend=$VECTOR_DB_BACKEND")
fi
VECTOR_DATABASE_MANIFEST="$(helm template visual-search "$VECTOR_DATABASE_DIR/visual-search" \
  --values "$VECTOR_DATABASE_DIR/values.yaml" "${CDS_IMAGE_ARGS[@]}" \
  "${VECTOR_DATABASE_HELM_ARGS[@]}" --set refinement.enabled=false \
  --show-only templates/deployment.yaml)" || return
VECTOR_DB_BACKEND="$(awk '/name: VECTOR_DB_BACKEND/ {getline; gsub(/["[:space:]]/, ""); sub(/^value:/, ""); print}' <<< "$VECTOR_DATABASE_MANIFEST")"
case "$VECTOR_DB_BACKEND" in
  milvus|lancedb) export VECTOR_DB_BACKEND ;;
  *) echo "Unable to resolve the vector database backend from Helm values." >&2; return 2 ;;
esac
