# CE1 OSS dependency snapshot

This service keeps an independent dependency project and CUDA 12.6 PyTorch
2.14.0 wheels. The security refresh uses Ubuntu 24.04 / Python 3.12 so Pillow
13.0.0 can replace the affected Python 3.10 dependency. The frozen lock also
updates AnyIO, aiohttp, urllib3 and filelock to patched versions. The builder
installs exact target-platform wheels natively, verifies ELF architectures, and
checks dependencies again in the final target image.

Transformers 5.24.1 meets the December source scan upgrade guidance. `src/cosmos_embed_oss/transformers_compat.py` adapts only the checksum-pinned
CE1 model classes to v5 initialization, weight tying and attention-mask APIs.
The initialization adapter restores CE1's non-persistent image normalization
buffers after v5 materializes them from meta tensors during checkpoint loading.
Model source files, revisions and checksums remain unchanged. The image runs a
checkpoint save/load compatibility test during the build; real GPU model and
text/image/video embedding validation remains required before release.

The builder and runtime both apply distribution security updates and require
OpenSSL/libssl3t64 >= 3.0.13-0ubuntu3.16. The final image contains no uv, git-lfs
or inherited API environment. This removes the old Go-bearing tools with the
old base. Confirm the final scanner paths and immutable digest before closing
the Go findings. CE1 retains gcc, g++ and Python headers because Torch Inductor
and Triton compile the visual encoder at startup. NVDEC is still required.

Setuptools is updated to 84.2.1. CE1 does not use an embedded vector database,
so its dependency project no longer requests the Milvus Lite extra; the remote
Milvus client remains available. The API dependency project is updated in the
separate dataset-search security MR.

```sh
uv lock --check --project docker/services/cosmos-embed-oss
DOCKER_DEFAULT_PLATFORM=linux/amd64 make build-cosmos-embed-oss-pytorch IMAGE_TAG=security
```

Use the GA vulnerability workbook as the finding list. Passing dependency-floor
tests does not replace a fresh scan of the built image.

## November 29 scan follow-up

The CE1 dependency constraints require `certifi>=2026.10.19` and
`dnspython>=2.9.0`; the frozen lock resolves 2026.11.20 and 2.9.2 respectively.
These address [GHSA-6q48-6c7w-9gw2](https://github.com/advisories/GHSA-6q48-6c7w-9gw2)
and [GHSA-45c3-73f7-pv4m](https://github.com/advisories/GHSA-45c3-73f7-pv4m).
The certifi advisory recommends 2026.10.19 or later, which restores unaffected
emSign roots after the initial 2026.10.18 removal. Rebuild and rescan the image
to verify the installed packages; the previously scanned `c8902226` image is
unchanged.

## FFmpeg RTSP remediation

PyNvVideoCodec 2.2.3 and 2.2.4 bundle FFmpeg 9.0.1, affected by
[CVE-2026-107696](https://nvd.nist.gov/vuln/detail/CVE-2026-107696).
The image replaces the wheel-owned `libavformat` and `libavutil` files with
ABI-compatible shared libraries from the checksum-pinned upstream FFmpeg 9.1
source archive, plus its matching `libavcodec`. The upstream source contains
`MAX_RTSP_REDIRECTS`; the build fails if that fix is absent.

The replacement enables file/pipe protocols and disables network input, including
RTSP. CE1 downloads and validates media before local demuxing. GPU decoding still
uses PyNvVideoCodec/NVDEC; this change does not switch to CPU decode. The install
gate checks library loading, version, MP4 demux support, and the protocol allowlist.
FFmpeg's LGPL license and source URL are retained in the image/documentation:
https://ffmpeg.org/releases/ffmpeg-9.1.tar.xz

Validate the native AMD64 container, CE1 GPU decode smoke tests, and a fresh
nSpect scan before replacing the registered release image. Ubuntu's separate
`ffprobe` package remains installed for local media probing.

Default builds end at the `validated` stage and require the runtime import and
checkpoint tests to pass. On ARM hosts, AMD64 PyArrow can crash under QEMU even
when native checkpoint tests pass. `docker build --platform linux/amd64 --target
runtime -f docker/services/cosmos-embed-oss-pytorch.Dockerfile .` exports an
inspection image with dependency and architecture checks, but without the
checkpoint gate. Run the default build on native AMD64 before release; the
inspection target does not establish model compatibility.

## Service health and logs

`GET /openapi.json` and `GET /v1/openapi.json` return the service's OpenAPI
contract, including `GET /health`, `/v1/health/live`, and `/v1/health/ready`.
The legacy `/health` path uses the same model-readiness check as
`/v1/health/ready`: 200 when ready, 503 when the model cannot serve requests.
Liveness and OpenAPI retrieval do not load the model.

The service writes an `http_response` JSON record to stderr as each response
starts, visible immediately in container logs. Records contain only the
HTTP method, a recognized route (or `<unmatched>`), and response status;
request bodies, authorization headers, and arbitrary URLs are excluded.
