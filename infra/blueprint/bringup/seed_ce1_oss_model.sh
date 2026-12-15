#!/bin/bash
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

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL_HF_ID="${COSMOS_EMBED_OSS_MODEL_HF_ID:-nvidia/Cosmos-Embed1-224p}"
MODEL_HF_REVISION="${COSMOS_EMBED_OSS_MODEL_HF_REVISION:?COSMOS_EMBED_OSS_MODEL_HF_REVISION must pin an exact Hugging Face commit}"
MODEL_INTEGRITY_DIR="${SCRIPT_DIR}/../../../src/cosmos_embed_oss"
MODEL_INTEGRITY_CHECKER="${MODEL_INTEGRITY_DIR}/model_integrity.py"
MODEL_MANIFEST="${MODEL_INTEGRITY_DIR}/model_manifest.json"
MODEL_PVC="${COSMOS_EMBED_OSS_MODEL_PVC:-ce1-oss-model}"
MODEL_PVC_SIZE="${COSMOS_EMBED_OSS_MODEL_PVC_SIZE:-10Gi}"
MODEL_STORAGE_CLASS="${COSMOS_EMBED_OSS_MODEL_STORAGE_CLASS:-high-perf-gp3}"
MODEL_NAMESPACE="${COSMOS_EMBED_OSS_MODEL_NAMESPACE:-default}"
SEEDER_IMAGE="${COSMOS_EMBED_OSS_MODEL_SEEDER_IMAGE:-python@sha256:8c97ebedc32fd60935cdf5992e935753e2a0f98231830028050e1e04bd3c13c2}"
ARTIFACTS_DIR="${ARTIFACTS_DIR:-model-seeding}"

if [[ ! "${MODEL_HF_ID}" =~ ^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$ ]]; then
  echo "Error: COSMOS_EMBED_OSS_MODEL_HF_ID must be an owner/model Hugging Face ID" >&2
  exit 1
fi

if [[ ! "${MODEL_HF_REVISION}" =~ ^[[:xdigit:]]{40}$ ]]; then
  echo "Error: COSMOS_EMBED_OSS_MODEL_HF_REVISION must be a 40-character commit SHA" >&2
  exit 1
fi

DNS_LABEL_PATTERN='[a-z0-9]([-a-z0-9]*[a-z0-9])?'
DNS_SUBDOMAIN_PATTERN="${DNS_LABEL_PATTERN}(\.${DNS_LABEL_PATTERN})*"

for name in MODEL_PVC MODEL_STORAGE_CLASS; do
  value="${!name}"
  if [[ ${#value} -gt 253 || ! "${value}" =~ ^${DNS_SUBDOMAIN_PATTERN}$ ]]; then
    echo "Error: ${name} must be a lower-case DNS subdomain of at most 253 characters; got '${value}'" >&2
    exit 1
  fi
done

if [[ ${#MODEL_NAMESPACE} -gt 63 || ! "${MODEL_NAMESPACE}" =~ ^${DNS_LABEL_PATTERN}$ ]]; then
  echo "Error: MODEL_NAMESPACE must be a lower-case DNS label of at most 63 characters; got '${MODEL_NAMESPACE}'" >&2
  exit 1
fi

if [[ ! "${MODEL_PVC_SIZE}" =~ ^[1-9][0-9]*(Gi|Ti)$ ]]; then
  echo "Error: COSMOS_EMBED_OSS_MODEL_PVC_SIZE must use Gi or Ti units" >&2
  exit 1
fi

for command in kubectl python3 sha256sum tar; do
  if ! command -v "${command}" >/dev/null 2>&1; then
    echo "Error: required command '${command}' is unavailable" >&2
    exit 1
  fi
done

# The same application-owned manifest gates service startup and deployment.
python3 "${MODEL_INTEGRITY_CHECKER}" --source-only \
  --model-id "${MODEL_HF_ID}" --revision "${MODEL_HF_REVISION}"

WORK_DIR="$(mktemp -d)"
MODEL_DIR="${WORK_DIR}/cosmos-embed1"
POD_SUFFIX="${POD_SUFFIX:-manual}"
POD_SUFFIX="$(printf '%s' "${POD_SUFFIX}" | tr '[:upper:]_' '[:lower:]-' | tr -cd 'a-z0-9-')"
SEEDER_POD="ce1-oss-model-seeder-${POD_SUFFIX:-manual}"

SEEDER_CREATED=false
cleanup() {
  if [[ "$SEEDER_CREATED" == true ]]; then
    kubectl delete pod "${SEEDER_POD}" --namespace "${MODEL_NAMESPACE}" \
      --ignore-not-found --wait=false >/dev/null 2>&1 || true
  fi
  rm -rf "${WORK_DIR}"
}
trap cleanup EXIT

mkdir -p "${ARTIFACTS_DIR}" "${MODEL_DIR}"

# Applying a fixed PVC/pod manifest is idempotent. Preserve stdin so a transient
# API transport failure can retry the same desired state on a fresh EKS cluster.
# Do not retry authentication, validation, or later model-copy/check commands.
apply_seed_manifest() {
  local attempt status
  local manifest="${WORK_DIR}/seed-manifest.yaml"
  local errors="${WORK_DIR}/seed-apply.stderr"
  cat > "${manifest}"
  for attempt in 1 2 3; do
    if kubectl apply --namespace "${MODEL_NAMESPACE}" -f - --request-timeout=30s \
      < "${manifest}" 2> "${errors}"; then
      cat "${errors}" >&2
      return 0
    else
      status=$?
    fi
    cat "${errors}" >&2
    if [[ "${attempt}" -eq 3 ]] || ! grep -Eqi \
      'context deadline exceeded|TLS handshake timeout|i/o timeout|connection reset by peer|connection refused|unexpected EOF|Unable to connect to the server: EOF' \
      "${errors}"; then
      return "${status}"
    fi
    echo "Retrying CE1 seed manifest after an API transport failure (${attempt}/3)..." >&2
    sleep "$((attempt * 2))"
  done
}

echo "Downloading CE1 OSS model ${MODEL_HF_ID}@${MODEL_HF_REVISION}"
python3 - "${MODEL_HF_ID}" "${MODEL_HF_REVISION}" "${MODEL_DIR}" <<'PY'
import os
import shutil
import sys

from huggingface_hub import HfApi, snapshot_download

model_id, revision, model_dir = sys.argv[1:]
token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
resolved_revision = HfApi(token=token).model_info(
    repo_id=model_id,
    revision=revision,
).sha
if resolved_revision != revision:
    raise SystemExit(
        f"Hugging Face resolved {model_id}@{revision} to {resolved_revision}"
    )

snapshot_download(
    repo_id=model_id,
    revision=revision,
    local_dir=model_dir,
    token=token,
)
shutil.rmtree(os.path.join(model_dir, ".cache"), ignore_errors=True)
PY

echo "Verifying the complete CE1 OSS snapshot"
python3 "${MODEL_INTEGRITY_CHECKER}" "${MODEL_DIR}" \
  --model-id "${MODEL_HF_ID}" --revision "${MODEL_HF_REVISION}"

apply_seed_manifest <<EOF
apiVersion: v1
kind: PersistentVolumeClaim
metadata:
  name: "${MODEL_PVC}"
spec:
  accessModes:
    - ReadWriteOnce
  storageClassName: "${MODEL_STORAGE_CLASS}"
  resources:
    requests:
      storage: ${MODEL_PVC_SIZE}
EOF

kubectl delete pod "${SEEDER_POD}" --namespace "${MODEL_NAMESPACE}" \
  --ignore-not-found --wait=true
SEEDER_CREATED=true
apply_seed_manifest <<EOF
apiVersion: v1
kind: Pod
metadata:
  name: "${SEEDER_POD}"
  labels:
    app.kubernetes.io/name: ce1-oss-model-seeder
spec:
  restartPolicy: Never
  imagePullSecrets:
    - name: cds-registry
  nodeSelector:
    role: cosmos-embed-gpu
  tolerations:
    - key: exclusive
      operator: Equal
      value: cosmos-embed-gpu
      effect: NoSchedule
  containers:
    - name: seeder
      image: "${SEEDER_IMAGE}"
      imagePullPolicy: IfNotPresent
      command: ["sh", "-c", "trap : TERM INT; sleep 3600 & wait"]
      securityContext:
        runAsUser: 0
        runAsGroup: 0
      resources:
        requests:
          cpu: 100m
          memory: 128Mi
        limits:
          cpu: "1"
          memory: 1Gi
      volumeMounts:
        - name: model
          mountPath: /models/cosmos-embed1
  volumes:
    - name: model
      persistentVolumeClaim:
        claimName: "${MODEL_PVC}"
EOF

kubectl wait pod "${SEEDER_POD}" --namespace "${MODEL_NAMESPACE}" \
  --for=condition=Ready --timeout=10m

echo "Hydrating PVC ${MODEL_NAMESPACE}/${MODEL_PVC} with verified CE1 weights"
tar -C "${MODEL_DIR}" -cf - . | \
  kubectl exec --stdin "${SEEDER_POD}" --namespace "${MODEL_NAMESPACE}" -- \
    sh -ceu 'find /models/cosmos-embed1 -mindepth 1 -delete; tar -xf - -C /models/cosmos-embed1; sync'

# Transfer the trusted checker separately from the model volume, then verify
# the bytes actually copied to the PVC before reporting it ready.
tar -C "${MODEL_INTEGRITY_DIR}" -cf - model_integrity.py model_manifest.json | \
  kubectl exec --stdin "${SEEDER_POD}" --namespace "${MODEL_NAMESPACE}" -- \
    sh -ceu 'mkdir -p /tmp/ce1-integrity; tar -xf - -C /tmp/ce1-integrity'
kubectl exec "${SEEDER_POD}" --namespace "${MODEL_NAMESPACE}" -- \
  python3 /tmp/ce1-integrity/model_integrity.py /models/cosmos-embed1 \
    --model-id "${MODEL_HF_ID}" --revision "${MODEL_HF_REVISION}"

read -r MODEL_MANIFEST_DIGEST _ < <(sha256sum "${MODEL_MANIFEST}")

cat > "${ARTIFACTS_DIR}/ce1-oss-model-provenance.txt" <<EOF
model_hf_id=${MODEL_HF_ID}
model_hf_revision=${MODEL_HF_REVISION}
model_sha256_manifest=${MODEL_MANIFEST_DIGEST}
model_pvc=${MODEL_PVC}
model_namespace=${MODEL_NAMESPACE}
model_storage_class=${MODEL_STORAGE_CLASS}
model_pvc_size=${MODEL_PVC_SIZE}
EOF

kubectl get pvc "${MODEL_PVC}" --namespace "${MODEL_NAMESPACE}" -o wide
echo "CE1 OSS model PVC is ready"
