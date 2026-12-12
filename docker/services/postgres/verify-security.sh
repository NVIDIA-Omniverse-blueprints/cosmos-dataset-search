#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Build, scan all findings, exercise PostgreSQL, and enforce zero critical CVEs.
set -euo pipefail
context=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
image=${1:-ga2-postgres:same-base-security}
reports=${2:-"$PWD/security-reports/postgres-$(date -u +%Y%m%dT%H%M%SZ)"}
trivy=${TRIVY_BIN:-trivy}
command -v docker >/dev/null
command -v "$trivy" >/dev/null
command -v python3 >/dev/null
mkdir -p -- "$reports"
reports=$(cd -- "$reports" && pwd)
if [[ -n "$(find "$reports" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
    echo "Report directory must be empty: $reports" >&2
    exit 1
fi

docker build --platform linux/amd64 --pull --no-cache --progress=plain \
    -t "$image" "$context" 2>&1 | tee "$reports/build.log"
docker image inspect "$image" > "$reports/image-inspect.json"
"$trivy" --version > "$reports/scanner-version.txt"
# Scan the local image we just built. Include unfixed CVEs and use no ignore file.
"$trivy" image --image-src docker --scanners vuln --ignorefile /dev/null \
    --severity UNKNOWN,LOW,MEDIUM,HIGH,CRITICAL --ignore-unfixed=false \
    --format json --output "$reports/trivy.json" "$image" \
    2> "$reports/trivy.log"
docker run --rm --platform linux/amd64 --network none \
    --tmpfs /var/lib/postgresql/data \
    --mount "type=bind,src=$context/smoke-test.sh,dst=/tmp/postgres-smoke.sh,readonly" \
    --entrypoint bash "$image" /tmp/postgres-smoke.sh \
    2>&1 | tee "$reports/smoke.log"

python3 - "$reports/trivy.json" <<'PY'
import collections
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
report = json.loads(path.read_text())
results = report.get("Results", [])
if not any(result.get("Class") == "os-pkgs" for result in results):
    raise SystemExit("FAIL: scan did not include operating system packages")
if not any(result.get("Target", "").endswith("/gosu") for result in results):
    raise SystemExit("FAIL: scan did not include the embedded Go runtime in gosu")
counts = collections.Counter()
critical = []
for result in results:
    for finding in result.get("Vulnerabilities", []):
        counts[finding["Severity"]] += 1
        if finding["Severity"] == "CRITICAL":
            critical.append({"target": result["Target"], **{
                key: finding.get(key) for key in (
                    "VulnerabilityID", "PkgName", "InstalledVersion", "FixedVersion"
                )
            }})
summary = {"package_vulnerability_occurrences": dict(counts), "critical": critical}
text = json.dumps(summary, indent=2) + "\n"
path.with_name("summary.json").write_text(text)
print(text, end="")
raise SystemExit(1 if critical else 0)
PY
