# Same-base security verification

The Dockerfile pins the PostgreSQL 17 runtime and Go builder by digest. It installs package security updates and rebuilds gosu.

Run from the repository root with Docker and Trivy available:

```bash
bash docker/services/postgres/verify-security.sh
```

Optionally set `TRIVY_BIN` to the scanner executable, and pass an image tag
and report directory as the first and second arguments. The script rebuilds
only when the report directory is empty, so a failed run cannot retain an older
successful summary. Use a new directory for each run. It builds
for linux/amd64, saves a full vulnerability report and image metadata, runs
the startup/pg_textsearch/BM25/dump/restore smoke check, then fails if any
critical finding remains. It includes unfixed findings and does not use a
vulnerability ignore file. The existing extension checksum supports amd64;
arm64 is not validated by this workflow.
