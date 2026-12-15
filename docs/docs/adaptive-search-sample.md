# Reproducible adaptive-search installation sample

This fixture contains twelve generated five-second videos of colored backgrounds
and white squares. It requires no downloaded or private dataset. It verifies
installation, indexing and media access; it is not a retrieval-quality benchmark.
Run from the full repository or unpacked deployment-bundle root with Python 3.10+
and ffmpeg/ffprobe available. Local fixture generation and acceptance use only
the Python standard library. Upload/indexing additionally needs `boto3` and
`requests` (included in the application Python environment). Keep artifacts
outside Git.

```sh
python -m scripts.evals.adaptive_retrieval.sample_data --output /data/adaptive-sample
```

To upload and index, provision your own S3 bucket (or compatible store) and pass
the existing CDS API root. `AWS_PROFILE`/AWS environment variables supply the seed
tool's upload credentials; `AWS_ENDPOINT_URL` optionally selects an S3-compatible
endpoint. The tool creates a new collection and preserves its ID and completed
uploads in `collection.json`. Reuse the output directory after interruption.
Only one bootstrapper should use an output directory at a time. Clips are decoded
and validated before reuse, and new clips/state files are published atomically.
If collection creation has an ambiguous outcome, the tool stops rather than
creating another collection: reconcile the saved intent with CDS, then record
the confirmed `collection_id` and an empty `indexed` list in `collection.json`.

```sh
python -m scripts.evals.adaptive_retrieval.sample_data \
  --output /data/adaptive-sample --api-url "$CDS_API_ROOT" \
  --bucket "$SAMPLE_BUCKET" --prefix adaptive-sample-v1 \
  --storage-secret local-env
```

Configure the adaptive worker's media allowlist to
`s3://YOUR_BUCKET/adaptive-sample-v1/` and its credential allowlist to `local-env`.
Provide explicit AWS access/secret/session credentials to that worker. In Helm,
use a named media Secret instead: pass its name to `--storage-secret`, add it to
`storageSecretNames`, and permit that name in the credential allowlist. The seed
script's AWS profile is not automatically inherited by the worker.

Run two concurrent searches using the saved collection ID:

```sh
python -m scripts.evals.adaptive_retrieval.acceptance \
  --api-url "$ADAPTIVE_API_ROOT" --collection "$SAMPLE_COLLECTION_ID" \
  --output /data/adaptive-sample-acceptance \
  --query 'A white square on a red background.' \
  --query 'A white square on a green background.'
```

Two or three queries are the fast validation workload; they do not set the
worker's concurrency limit. The command checks 10/10/10 results, overlapping
jobs, changing heartbeats, one generation per job and stable same-key replay.
Retain receipts before deliberately deleting only the sample collection and its
S3 prefix through the ordinary CDS/storage administration tools.


Document uploads use `existence_check_mode=must`. If an upload succeeded but the
local progress write was interrupted, resuming replaces the same document IDs
through EA's checked reindex path instead of appending duplicate records. This
may repeat embedding work for that document; it is not a no-op skip. EA currently
does not implement a separate skip-existing branch for `ignore_existing`, so the
sample tool does not rely on that enum's advertised semantics. Run one bootstrap
process per output directory/collection; this is not concurrent-writer protection.
