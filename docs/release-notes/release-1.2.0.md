# CVDS 1.2.0 release notes

## Highlights

- Added query-conditioned VLM refinement for retrieval: the service can submit a
  search result set to a refinement job, use a query-specific rubric to assess
  candidates, and return the reranked results.
- Added deployment support for the refinement worker, Qwen refinement NIM, and
  Cosmos Reason 2 (CR2) services in both standalone and Kubernetes workflows.
- Added refinement job lifecycle, storage/media-access handling, API coverage,
  and integration tests.
- See the [refinement guide](../guides/refinement-guide.md), the
  [AWS EKS refinement deployment](../docs/aws-eks-deployment.md), and the
  [Docker Compose refinement deployment](../docs/docker-compose-deployment.md#enable-hosted-nims-for-query-conditioned-refinement)
  for deployment and operational guidance.
- Updated EA deployment image defaults, including Cosmos Reason 2 from 1.7.0
  to 1.8.0.

## Security

This release includes dependency and image constraint updates intended to
address security scan findings:

- `cryptography` is constrained to `>=46.0.6`.
- `aiohttp`, `gdown`, `uvicorn`, `ray`, `pytest`, and test dependencies were
  updated or constrained to newer supported versions.
- The standalone CR2 image was updated to `cosmos-reason2-8b:1.8.0`.

### Known security vulnerabilities and exceptions

The release images contain the following known vulnerabilities. Every finding
below is assessed as **not reachable** in the supported CDS configuration, but
remains a security exception and will be remediated in a future release through
the applicable service, NVIDIA base-image, or vendor-image refresh. The
exception records remain the authoritative source for approval status, severity,
and compensating controls.

#### Model and inference containers

| Component | Known vulnerabilities |
| --- | --- |
| ONNX 1.18.0 | GHSA-3r9x-f23j-gc73 (CVE-2026-27489), GHSA-q56x-g2fj-4rj6, GHSA-538c-55jv-c5g9 (CVE-2026-34445), GHSA-hqmj-h5c6-369m (CVE-2026-28500) |
| Transformers 4.57.6 | GHSA-fgcw-684q-jj6r (CVE-2026-5241), GHSA-29pf-2h5f-8g72 (CVE-2026-4372) |
| Starlette 0.52.1 | GHSA-wqp7-x3pw-xc5r (CVE-2026-48818), GHSA-82w8-qh3p-5jfq (CVE-2026-54283) |
| FlashAttention 2.7.4.post1+nv26.2.44259020 | GHSA-7g5w-pq96-8c5w |
| vLLM 0.22.1+7b9cb5b7.nv26.6.55915567 | GHSA-8wr5-jm2h-8r4f, GHSA-rwxx-mrjm-wc2m, GHSA-33cg-gxv8-3p8g |
| quinn-proto 0.11.14 | GHSA-4w2j-m93h-cj5j |
| FFmpeg 5.1.6 / 8.1.1 | CVE-2026-40962, CVE-2023-50008, CVE-2025-9951, CVE-2023-50010, CVE-2025-1594, CVE-2024-31582, CVE-2026-8461, CVE-2023-49502, CVE-2023-6605 |

#### Qwen3 caption-embedding NIM container

| Component | Known vulnerabilities |
| --- | --- |
| FFmpeg 5.1.6 / 8.1.1 | CVE-2026-30998, CVE-2026-65705, CVE-2026-65706, CVE-2026-30999, CVE-2026-64831, CVE-2026-64832, CVE-2026-64833, CVE-2026-64834, CVE-2026-64835 |

## Known quality issues and deployment considerations

- **CR2 stability:** CR2/VLM processing can fail or crash intermittently during
  refinement. Increasing request retries or response-validation attempts can
  improve completion reliability; see the
  [Docker Compose refinement deployment](../docs/docker-compose-deployment.md#enable-hosted-nims-for-query-conditioned-refinement)
  or [AWS EKS refinement deployment](../docs/aws-eks-deployment.md).
  This does not remove the underlying stability risk.
- **Milvus index state:** Milvus can occasionally enter a degraded state; an
  index reload is the current recovery action.
- **Local deployment capacity:** The additional compute required by the CR2 and
  Qwen3.5 containers may require a separate local-deployment configuration.

## Usage recommendation

Use refinement for complex, compositional, or ambiguous queries where a
query-specific ranking pass is likely to add value. For simple, well-specified
queries, use standard retrieval without refinement to reduce latency and avoid
the additional CR2/refinement-service operational dependency.

## Upgrade notes

- Validate the deployment's CR2 image and Python dependency lockfile before
  rollout.
- Confirm the relevant NSPECT exception status and any required compensating
  controls before production promotion.
