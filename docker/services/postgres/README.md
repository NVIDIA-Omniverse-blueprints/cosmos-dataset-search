# CDS PostgreSQL image

Build the PostgreSQL 17 image with pg_textsearch from the repository root.

```sh
make build-postgres
docker run --rm --network none --tmpfs /var/lib/postgresql/data \
    --mount "type=bind,src=$PWD/docker/services/postgres/smoke-test.sh,dst=/tmp/smoke.sh,readonly" \
    --entrypoint bash cds-postgres:2.0.0 /tmp/smoke.sh
```

The smoke check covers startup, BM25 search, and database dump and restore. Set `METADATA_POSTGRES_IMAGE` to this local image for Compose or to the image in your registry for Kubernetes. See [Build the CDS images](../../../docs/docs/build-images.md).
