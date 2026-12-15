# CVDS C-RADIO v4 runtime source

`src/models/cradio_v4` owns the C-RADIOv4-H HTTP embedding service within CVDS. Building,
changing, testing and delivering it requires only the CVDS repository. It runs
as its own process and container; the CVDS Search API calls `/v1/embeddings`.

The initial implementation was adapted from NVIDIA's C-RADIO embedding service:

- Historical source: `c-radio-v3-h-nim`, baseline
  `83c35e9be187dc9c691753b074d4c2733370c737`.
- V4 behavior first validated in source tree
  `90e3aefbc158a5433749f445fb8e43e55a2b942e`.
- These revisions document provenance only. No build step fetches that repository,
  and no service-repository merge or release is a prerequisite.

The copied preprocessing, image decoder, pyramid layout and API behavior retain
that origin. The default public v4 profile verifies the pinned source and model
files before loading and returns normalized 1536-dimensional SigLIP2-g vectors.
Every embedding response includes model/adaptor revisions.

The `c-radio_v4-h-av` profile uses the checkpoint and matching PCA from
`nvidia/C-RADIOv4-H-AV` at revision
`2d825817ef75b12d7f20e44fa21b555cca94d63c`. Both files are downloaded and verified
during the image build. It serves 512-dimensional embeddings using the existing
CVDS PCA/minimum-short-edge recipe described below. The upstream model card's
example instead resizes to a 384x384 square; this acquisition change retains
CVDS preprocessing and makes no new retrieval-quality claim.

The optional `c-radio_v4-h-cds-av-ft-local` profile loads an authorized checkpoint
and its matching `eigenvectors.npy` from a read-only local bundle. Its recipe
folds the PCA transpose into both image and text head weights and biases in
FP32, retains 512 output dimensions, and L2-normalizes them. Its preprocessing
enforces an aspect-preserving, 16-aligned minimum short edge of 384 pixels.
The local receipt binds both asset hashes and the recipe into a distinct model
revision; it does not authenticate the publisher or establish that the supplied
pair matches. Local binary assets are not included in the image or repository.
Checkpoint-only bundles cannot serve this profile. Actual fine-tuned inference
requires validation with the intended checkpoint and matching PCA file.

The v4 build context is this directory. It includes the framework check, dependency pins,
model downloader and per-file Docker allowlist. An optional `HF_TOKEN` is passed
as a BuildKit secret when downloading model files. The
`src` package remains at `/opt/cradio/src`. The v4 manifest records SHA256, byte count
and revision-pinned public URL for each input. Runtime startup is offline, the
process runs as UID/GID 10001, and writable caches live under `/var/cache/cradio`.

The NVIDIA-owned service source and its Apache License 2.0 are packaged together.
The image includes the [service license](LICENSE) at `/opt/cradio/LICENSE` and the service source archive at
`/opt/cradio/provenance/cvds-cradio-v4-service.tar.gz`, the pinned RADIO source
archive, retained dependency sources and component notices. Source origin is
not a license grant or evidence of a completed public-release review.
