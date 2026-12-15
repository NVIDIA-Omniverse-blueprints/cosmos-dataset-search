# Troubleshooting

Here are some commonly occurring issues and ways to resolve them.

## General Issues

1. **Problem**:

   a. **Error signatures**: "The maximum number of addresses has been
      reached"

   b. **Cause**: The quota for Elastic IP Addresses has been
      reached.

   c. **Resolution**: Either delete old Elastic IP Addresses or increase the quota.
      increase the quota.

2. **Problem**:

   a. **Error signatures**:

      - "The maximum number of internet gateways has been reached"

      - "The maximum number of VPCs has been reached"

   b. **Cause**: The quota for Virtual Private Clusters has been
      reached.

   c. **Resolution**: Either delete old Elastic IP Addresses or
      increase the quota.

3. **Problem**:

   a. **Error signatures**:

      - "An error occurred (ExpiredTokenException) when calling the DescribeNodegroup operation:
        The security token included in the request is expired"

      - "WARN: failed to get session token, falling back to IMDSv1:
        404 Not Found: Not Found"

      - "ERROR session: fetching region failed:
        NoCredentialProviders: no valid providers in chain.
        Deprecated."

   b. **Cause**: The AWS access key has expired.

   c. **Resolution**: Set the new keys using the ENV variables:
      `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_SESSION_TOKEN`.

4. **Problem**:

   a. **Error signatures**: "socket.gaierror: \[Errno -2\] Name or service
      not known" from command - "cds pipelines list".

   b. **Cause**: Pods are still initializing or failing.

   c. **Resolution**: Wait until the pods are initialized and try the
      command again. Contact the NVIDIA team if the issue
      persists. Use `kubectl get pods` to check the health of
      the pods.

5. **Problem**:

   a. **Error signatures**: "Max retries exceeded with url: /v1/pipelines"
      from command - "cds pipelines list"

   b. **Cause**: Pods are still initializing or failing.

   c. **Resolution**: Wait until the pods are initialized and try the
      command again. Contact the NVIDIA team if the issue
      persists. Use `kubectl get pods` to check the health of
      the pods.

6. **Problem**:

   a. **Error signatures**: "Got exception 502 Server Error: Bad Gateway
      for url: http://\<\>/api/v1/pipelines" from command - "cds
      pipelines list"

   b. **Cause**: The CDS API endpoint is not ready.

   c. **Resolution**: Wait for some time and try the command again.
      Contact the NVIDIA team if the issue persists.

7. **Problem**:

   a. **Error signature**: S3 bucket creation fails with the
      "IllegalLocationConstraintException" message.

   b. **Cause**: The region is not one of the valid regions,
      as mentioned in the [AWS S3 API guide](https://docs.aws.amazon.com/AmazonS3/latest/API/API_CreateBucketConfiguration.html).

   c. **Resolution**: Use one of the valid regions to create the S3 bucket
      or modify the script to comply with the AWS S3 API requirements.

8. **Problem**:

   a. **Error signature**: The `cds` command is unavailable.

   b. **Resolution**: Activate the environment used to install CDS and follow
      the [CLI setup instructions](cli-user-guide.md).

## CE1 Embedding Service Issues

9. **Missing or invalid model snapshot**:

    CE1 loads a pinned, checksum-verified model snapshot. Missing, modified or
    unreadable files prevent startup.

    - For Compose, configure `COSMOS_EMBED_MODEL_HOST_PATH` in
      `deploy/standalone/.env` and run `make download-ce1-model`. The downloader
      verifies the snapshot and repairs invalid files before replacing it.
    - For Kubernetes, populate the configured model PVC before starting CE1.
      Confirm the files are readable at `COSMOS_EMBED_MODEL_PATH` in the pod.
    - Inspect validation and service logs. For Compose repair and safe service
      recreation, see [model snapshot troubleshooting](troubleshooting-docker-compose.md).
    - Registry authentication applies to the selected container images;
      it does not repair a missing local model snapshot.

10. **GPU or host memory exhaustion**:

    Check `nvidia-smi`, pod events and container logs to distinguish GPU VRAM
    exhaustion from host-memory limits. Review other workloads on the GPU and
    the service's request concurrency. Provision sufficient capacity or reduce
    supported concurrency; increasing a Kubernetes memory limit does not
    increase GPU VRAM. Use the selected model's
    [hardware and runtime requirements](docker-compose-prerequisites.md).

11. **Model volume or runtime cache errors**:

    - Inspect PVC binding and storage-class events with `kubectl get pvc` and
      `kubectl describe pvc` in the deployment namespace. The Blueprint's
      default model PVC is `ce1-oss-model`; use the name selected for deployment.
    - Keep the model mount readable and the Hugging Face cache writable. The
      model volume and runtime cache serve different purposes.
    - An empty cache can require a BERT metadata download even with mounted
      weights and `COSMOS_EMBED_LOCAL_FILES_ONLY=true`. Validate a prepopulated
      cache for offline deployment. The default Helm cache uses `emptyDir`
      and is reset when the pod is replaced; Compose uses a named volume.

    See [CE1 deployment](ce1-oss-deployment.md) for model and cache configuration.

12. **CE1 endpoint unavailable or not ready**:

    The default Blueprint deployment and service are named `cosmos-embed`.
    In the deployment namespace, inspect the current pod selector and logs:

    ```bash
    kubectl get pods -l app.kubernetes.io/name=cosmos-embed
    kubectl logs deployment/cosmos-embed --tail=100
    kubectl describe deployment cosmos-embed
    ```

    Check GPU scheduling, model-volume mounts and startup errors before changing
    probe timings. Readiness is `/v1/health/ready`; liveness is `/v1/health/live`.
    The default internal service endpoint is `http://cosmos-embed:8000`.
    `COSMOS_EMBED_URI` selects the CDS client endpoint, with
    `COSMOS_EMBED_NIM_URI` retained as a compatibility fallback.

(rest-api-troubleshooting)=
## REST API Troubleshooting

### API Not Responding

Check if the CDS API is accessible:

```bash
curl http://localhost:8888/health
```

If this fails, verify services are running:

```bash
deploy/standalone/compose.sh ps
deploy/standalone/compose.sh logs -f
```

### Invalid Request Errors (400)

**Problem**: API returns 400 Bad Request

**Resolution**:
- Verify JSON syntax is correct
- Check the request matches the expected schema in the interactive API docs
- Use the interactive API documentation at `http://localhost:8888/v1/docs` to see required fields and test requests
- Ensure all required fields are provided

### Collection Not Found (404)

**Problem**: API returns 404 for collection operations

**Resolution**:
- Verify the collection ID is correct (check for typos)
- List all collections to see available IDs: `curl http://localhost:8888/v1/collections`
- Ensure the collection wasn't deleted

### Video Ingestion Fails

**Problem**: Video ingestion returns errors or fails silently

**Resolution**:
- For LocalStack: Verify videos exist in bucket:
  ```bash
  # Using boto3
  python -c "import boto3; s3=boto3.client('s3',endpoint_url='http://localhost:4566',aws_access_key_id='test',aws_secret_access_key='test'); print(s3.list_objects_v2(Bucket='cosmos-test-bucket',Prefix='videos/'))"
  ```
- Check CDS service logs:
  ```bash
  deploy/standalone/compose.sh logs --tail=50 visual-search
  ```
- Verify CE1 is running and ready:
  ```bash
  curl http://localhost:9000/v1/health/ready
  ```
- Check presigned URLs are accessible (should return 200):
  ```bash
  # Generate a test presigned URL and verify
  python -c "import boto3,requests; s3=boto3.client('s3',endpoint_url='http://localhost:4566',aws_access_key_id='test',aws_secret_access_key='test'); url=s3.generate_presigned_url('get_object',Params={'Bucket':'cosmos-test-bucket','Key':'videos/video70.mp4'},ExpiresIn=3600); print(f'URL: {url}'); r=requests.head(url); print(f'Status: {r.status_code}')"
  ```
