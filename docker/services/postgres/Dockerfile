# syntax=docker/dockerfile:1
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Rebuild gosu: upgrading Debian cannot patch Go embedded in this executable.
FROM --platform=$BUILDPLATFORM golang:1.27.4-bookworm@sha256:ce59b41415e2524ae99926fe1f37ce48ba8c194dcbd2a56a65436cdcefa2bd34 AS gosu-builder
ARG TARGETOS=linux
ARG TARGETARCH
ADD --checksum=sha256:207a2045e890d3ca3326027c5f585733085960b401a49dbc00e3bb628c054cf8 https://codeload.github.com/tianon/gosu/tar.gz/refs/tags/1.20 /tmp/gosu.tar.gz
RUN mkdir /src && tar -xzf /tmp/gosu.tar.gz -C /src --strip-components=1
WORKDIR /src
RUN go mod download && go mod verify \
    && CGO_ENABLED=0 GOOS=${TARGETOS} GOARCH=${TARGETARCH} \
       go build -trimpath -buildvcs=false -o /out/gosu . \
    && go version -m /out/gosu | tee /out/gosu-build.txt \
    && grep -q 'go1.27.4' /out/gosu-build.txt

# Keep the original runtime base; apply security fixes in the derived image.
FROM postgres:17@sha256:97fb53376be3e4fb1a8a61421daa69dcc3bf2fa39bda3259f5245f9a455af1a9
COPY --from=gosu-builder /out/gosu /usr/local/bin/gosu
COPY --from=gosu-builder /out/gosu-build.txt /usr/local/share/gosu-build.txt
RUN gosu nobody true

ARG PG_TEXTSEARCH_VERSION=0.6.1
ARG TARGETARCH=amd64
# sha256 pins for the Timescale pg_textsearch release zips. Computed from the
# v0.6.1 release on 2026-04-29. Bump alongside PG_TEXTSEARCH_VERSION.
ARG PG_TEXTSEARCH_SHA256_AMD64=39d9d62d3dd7d7943a2a4fd7b33b6b8853fc8689588d168cab327db3827a1638
ARG PG_TEXTSEARCH_SHA256_ARM64=

# Apply Debian/PGDG backports together and reject the vulnerable scan versions.
# These floors correspond to the patched package builds verified in the rebuild.
RUN apt-get update && apt-get upgrade -y \
    && dpkg --compare-versions "$(dpkg-query -W -f='${Version}' postgresql-17)" ge 17.12 \
    && dpkg --compare-versions "$(dpkg-query -W -f='${Version}' postgresql-client-17)" ge 17.12 \
    && dpkg --compare-versions "$(dpkg-query -W -f='${Version}' openssl)" ge '3.5.9-1~deb13u1' \
    && dpkg --compare-versions "$(dpkg-query -W -f='${Version}' libssl3t64)" ge '3.5.9-1~deb13u1' \
    && dpkg --compare-versions "$(dpkg-query -W -f='${Version}' perl-base)" ge '5.40.1-6+deb13u1' \
    && dpkg --compare-versions "$(dpkg-query -W -f='${Version}' libc6)" ge '2.41-12+deb13u5' \
    && dpkg --compare-versions "$(dpkg-query -W -f='${Version}' util-linux)" ge '2.41.5-0+deb13u1' \
    && dpkg --compare-versions "$(dpkg-query -W -f='${Version}' libpcre2-8-0)" ge '10.46-1~deb13u3' \
    && dpkg --compare-versions "$(dpkg-query -W -f='${Version}' libsqlite3-0)" ge '3.46.1-7+deb13u2' \
    && dpkg --compare-versions "$(dpkg-query -W -f='${Version}' gzip)" ge '1.13-1+deb13u1' \
    && rm -rf /var/lib/apt/lists/*

RUN apt-get update \
    && apt-get install -y --no-install-recommends curl ca-certificates unzip \
    && case "${TARGETARCH}" in \
         amd64) PG_TEXTSEARCH_SHA256="${PG_TEXTSEARCH_SHA256_AMD64}" ;; \
         arm64) PG_TEXTSEARCH_SHA256="${PG_TEXTSEARCH_SHA256_ARM64}" ;; \
         *) echo "Unsupported TARGETARCH: ${TARGETARCH}" && exit 1 ;; \
       esac \
    && if [ -z "${PG_TEXTSEARCH_SHA256}" ]; then \
         echo "ERROR: PG_TEXTSEARCH_SHA256 not configured for ${TARGETARCH}." >&2; exit 1; \
       fi \
    && curl -fsSL "https://github.com/timescale/pg_textsearch/releases/download/v${PG_TEXTSEARCH_VERSION}/pg-textsearch-v${PG_TEXTSEARCH_VERSION}-pg17-${TARGETARCH}.zip" \
       -o /tmp/pg_textsearch.zip \
    && echo "${PG_TEXTSEARCH_SHA256}  /tmp/pg_textsearch.zip" | sha256sum -c - \
    && unzip /tmp/pg_textsearch.zip -d /tmp/pg_textsearch \
    && dpkg -i /tmp/pg_textsearch/*.deb \
    && rm -rf /tmp/pg_textsearch /tmp/pg_textsearch.zip \
    && apt-get purge -y curl unzip && apt-get autoremove -y \
    && rm -rf /var/lib/apt/lists/*

RUN echo "shared_preload_libraries = 'pg_textsearch'" >> /usr/share/postgresql/postgresql.conf.sample

COPY init-pg-textsearch.sql /docker-entrypoint-initdb.d/
