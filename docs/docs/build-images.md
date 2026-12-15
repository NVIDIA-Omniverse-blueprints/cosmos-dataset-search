# Build the CDS images

Build the CDS 2.0.0 service images on a Linux x86-64 machine with Docker Engine, BuildKit, GNU Make and Git LFS. CDS and CE1 use AMD64 CUDA packages. Run the services on a host with a compatible NVIDIA driver and NVIDIA Container Toolkit. The build downloads packages, public framework images and model assets.

## Prepare the source and build locally

From the repository root, fetch the release's third-party notices and corresponding source archive. Both the API and CE1 Dockerfiles verify them during the build.

```sh
git lfs install --local
git lfs pull
git lfs fsck
make build-docker
```

| Service | Local image | Build target |
| --- | --- | --- |
| CDS API, refinement worker and adaptive search | `cosmos-dataset-search:2.0.0` | `make build-visual-search` |
| CE1 OSS embeddings and cache initializer | `cosmos-embed1-oss:2.0.0` | `make build-cosmos-embed-oss-pytorch` |
| PostgreSQL with the pg_textsearch extension | `cds-postgres:2.0.0` | `make build-postgres` |
| C-Radio v4 embeddings | `cvds-cradio-v4:2.0.0` | `make build-cradio-v4` |
| Optional EKS provisioning shell | `host-setup:2.0.0` | `make build-host-setup` |

The v4 server, downloader, framework check and dependency pins are in `src/models/cradio_v4/`. Its manifest pins the model assets and source downloads. The same image supports the default base profile and the optional AV profiles. See [C-Radio v4 deployment](cradio-v4.md).

Run `make download-ce1-model` for a local Compose deployment after installing the Hugging Face CLI as described in [CE1 setup](ce1-oss-deployment.md). On EKS the model seeder prepares the cluster volume instead.

The CDS build first builds `cds-python-base:2.0.0` and passes its reference to the service Dockerfile as `PYTHON_BASE_IMAGE`. The Kubernetes workloads use the final service image. CE1 model weights are prepared separately. See [CE1 model setup](ce1-oss-deployment.md) and [C-Radio v4 profiles](cradio-v4.md).

## Use local images with Compose

Copy the example once and configure storage, passwords, GPU placement and model paths as described in the [Compose guide](docker-compose-deployment.md).

```sh
cp -n deploy/standalone/.env.example deploy/standalone/.env
```

Set these values in the file. Each accepts a local tag or a fully qualified registry reference.

```dotenv
CDS_IMAGE=cosmos-dataset-search:2.0.0
ADAPTIVE_IMAGE=cosmos-dataset-search:2.0.0
COSMOS_EMBED_IMAGE=cosmos-embed1-oss:2.0.0
METADATA_POSTGRES_IMAGE=cds-postgres:2.0.0
CRADIO_V4_NIM_IMAGE=cvds-cradio-v4:2.0.0
```

Check the selected images before starting the services.

```sh
deploy/standalone/compose.sh config --images
deploy/standalone/compose.sh up -d
```

## Push to your registry

Replace both example values with your registry host and namespace. Log in with push access. Tag and push the four service images you built. The local Python base is a build stage. The optional EKS host-setup container runs on your deployment machine.

```sh
export REGISTRY_HOST=registry.example.com
export IMAGE_NAMESPACE=team/cds
export IMAGE_PREFIX="$REGISTRY_HOST/$IMAGE_NAMESPACE"
docker login "$REGISTRY_HOST" || exit 1
for service in cosmos-dataset-search cosmos-embed1-oss cds-postgres cvds-cradio-v4; do
    docker tag "$service:2.0.0" "$IMAGE_PREFIX/$service:2.0.0" || exit 1
    docker push "$IMAGE_PREFIX/$service:2.0.0" || exit 1
    docker buildx imagetools inspect "$IMAGE_PREFIX/$service:2.0.0" || exit 1
done
```

For Compose on a second host, replace the five local references in its `.env` with the corresponding fully qualified references and log in with pull access.

## Use your registry with Helm

Run the commands below from the repository root. Use the same registry prefix and immutable release tag you pushed above. The standard [EKS installation](aws-eks-deployment.md#deployment-steps) reads these variables from your deployment environment file and passes them to Helm.

```sh
export VISUAL_SEARCH_IMAGE_REPOSITORY="$IMAGE_PREFIX/cosmos-dataset-search"
export VISUAL_SEARCH_IMAGE_TAG=2.0.0
export COSMOS_EMBED_OSS_IMAGE_REPOSITORY="$IMAGE_PREFIX/cosmos-embed1-oss"
export COSMOS_EMBED_OSS_IMAGE_TAG=2.0.0
export METADATA_POSTGRES_IMAGE="$IMAGE_PREFIX/cds-postgres:2.0.0"
export CRADIO_V4_NIM_IMAGE="$IMAGE_PREFIX/cvds-cradio-v4:2.0.0"
export ADAPTIVE_IMAGE="$VISUAL_SEARCH_IMAGE_REPOSITORY:$VISUAL_SEARCH_IMAGE_TAG"
```

### Chart paths and image values

Each chart directory below is relative to the repository root. The links open the values files. Supply overrides with `--set-string` or a private Helm values file passed with `-f`. For the standard EKS install, put the resolved image references in your private copy of the [environment template](../../infra/blueprint/host-setup-docker/env_vars_template.sh). Its entries use literal values such as `CRADIO_V4_NIM_IMAGE=registry.example.com/team/cds/cvds-cradio-v4:2.0.0` because Docker reads them with `--env-file`.

| Kubernetes workload | Chart directory | Image values used by that chart |
| --- | --- | --- |
| CDS API and refinement worker | `infra/blueprint/bringup/visual-search` | Pass the [shared values file](../../infra/blueprint/bringup/values.yaml). Set `visualSearch.image.repository` and `visualSearch.image.tag`. Both workloads use the same CDS image. |
| CE1 OSS | `infra/blueprint/bringup/cosmos-embed` | Set [`image.repository` and `image.tag`](../../infra/blueprint/bringup/cosmos-embed/values.yaml). Set `extraVolumes.ce1-oss-model.persistentVolumeClaim.claimName` to the [populated model PVC](ce1-oss-deployment.md#helm). |
| PostgreSQL with pg_textsearch | `infra/blueprint/bringup/metadata-db` | Set the top-level [`image`](../../infra/blueprint/bringup/metadata-db/values.yaml) to the full PostgreSQL reference. The standalone chart also requires the top-level `password`. |
| C-Radio v4 | `infra/blueprint/bringup/cradio-v4-nim` | Set the top-level [`image`](../../infra/blueprint/bringup/cradio-v4-nim/values.yaml) to the full v4 reference. `imagePullSecret` defaults to `cds-registry`. |
| Optional adaptive API and worker | `infra/blueprint/bringup/adaptive-search` | Set the top-level [`image`](../../infra/blueprint/bringup/adaptive-search/values.yaml) to the full CDS API reference. Follow [adaptive deployment](adaptive-search-deployment.md) for `existingSecret`, pull credentials and storage. |

### Render the image selections

`helm template` works before cluster creation. These examples render one workload per chart. The sample password is for this offline render. Use your deployment password and populated model PVC for installation.

```sh
CHARTS=infra/blueprint/bringup
helm template visual-search "$CHARTS/visual-search" -f "$CHARTS/values.yaml" \
    --set-string refinement.media.s3Allowlist=s3://example-media/ \
    --set-string visualSearch.image.repository="$VISUAL_SEARCH_IMAGE_REPOSITORY" \
    --set-string visualSearch.image.tag="$VISUAL_SEARCH_IMAGE_TAG" \
    --show-only templates/deployment.yaml
helm template cosmos-embed "$CHARTS/cosmos-embed" \
    --set-string image.repository="$COSMOS_EMBED_OSS_IMAGE_REPOSITORY" \
    --set-string image.tag="$COSMOS_EMBED_OSS_IMAGE_TAG" \
    --set-string extraVolumes.ce1-oss-model.persistentVolumeClaim.claimName=ce1-oss-model \
    --show-only templates/deployment.yaml
helm template metadata-db "$CHARTS/metadata-db" -f "$CHARTS/values.yaml" \
    --set-string image="$METADATA_POSTGRES_IMAGE" --set-string password=render-only \
    --show-only templates/deployment.yaml
helm template cradio-v4-nim "$CHARTS/cradio-v4-nim" \
    --set-string image="$CRADIO_V4_NIM_IMAGE" --show-only templates/deployment.yaml
```

### Install and verify

For the **complete CDS stack on EKS**, follow the [EKS deployment steps](aws-eks-deployment.md#deployment-steps). They provision the cluster and storage, configure registry access, seed CE1, and run [`k8s_up.sh`](../../infra/blueprint/bringup/k8s_up.sh) to install the dependent services, charts and ingress. The standard Blueprint uses the `default` namespace.

For a private registry, provide a Docker configuration containing pull-only credentials for the registry in the target namespace. Run this after selecting the intended cluster and before installing the workload. Set `PULL_CONFIG` to your pull-only Docker config file. Kubernetes needs the registry entries in the file itself.

```sh
kubectl -n default create secret generic cds-registry \
    --type=kubernetes.io/dockerconfigjson \
    --from-file=".dockerconfigjson=${PULL_CONFIG:?Set PULL_CONFIG to the pull-only Docker config file}" \
    --dry-run=client -o yaml | kubectl apply -f -
```

To configure C-Radio through a file, save the following as `cradio-values.yaml` in your working directory. Substitute the full image reference you pushed.

```yaml
image: registry.example.com/team/cds/cvds-cradio-v4:2.0.0
imagePullSecret: cds-registry
```

For example, to **install or upgrade just C-Radio v4** on a prepared cluster, use the chart directory and the full reference you pushed. The chart schedules on a GPU node labeled `role=cradio-gpu` and tolerates the matching `exclusive=cradio-gpu:NoSchedule` taint. Include your deployment's values overrides on upgrades.

```sh
helm upgrade --install cradio-v4-nim ./infra/blueprint/bringup/cradio-v4-nim \
    --namespace default --set-string image="$CRADIO_V4_NIM_IMAGE" \
    --set-string imagePullSecret=cds-registry --wait --timeout 45m
kubectl -n default rollout status deployment/cradio-v4-nim --timeout=45m
kubectl -n default get deployment cradio-v4-nim \
    -o jsonpath='{.spec.template.spec.containers[0].image}{"\n"}'
```

To use the values file with the same install command, replace both `--set-string` arguments with `-f ./cradio-values.yaml`. The last command should print your registry's v4 image reference. For the full stack, verify the API, CE1 and metadata database the same way using the workload names in the [EKS guide](aws-eks-deployment.md).

## Upstream images

Compose and Helm use upstream Milvus, etcd, LocalStack, Python and BusyBox for infrastructure or initialization. Optional inference services use the vLLM or vLLM-Omni image specified in their profile. The build stages use Ubuntu, uv, PostgreSQL, Go and PyTorch images. The EKS provisioning shell uses the NVIDIA AI Workbench base. The Dockerfiles, chart values and Compose files record the versions or digests. Nemotron and the optional Qwen3 caption profile use the pinned public vLLM image. Qwen3 fetches public weights at the release revision. Select it by setting `CAPTION_EMBED_PROVIDER=qwen3` in [Compose](docker-compose-deployment.md#caption-embedding-provider-and-existing-collections) or [EKS](aws-eks-deployment.md#select-qwen3-caption-embeddings).
